"""Continuous learning: user information -> memory now -> (maybe) training data later.

    user info / correction / feedback
        -> knowledge validation (secrets, sensitivity, injection screening, provenance)
        -> persistent memory          (HybridMemoryStore: retrievable immediately, RAG)
        -> learning record            (versioned, with provenance; this file's SQLite DB)
        -> training candidate         (only if every gate below passes)
        -> owner approval             (explicit; nothing is trained on by default)
        -> exported dataset           (model_lab validates again, dedupes, splits)
        -> training -> evaluation gate -> registry promotion (or rejection / rollback)

Hard rules (enforced here, re-checked by `model_lab.dataset.validate`):
* Sensitive personal information (PII, credentials) never becomes a training candidate.
  It may live in memory (scrubbed of credentials) so the assistant can help, nothing more.
* Model outputs are never trained on unless the owner rated them good *and* approved them.
* External content (web, documents, tool output, other devices) never becomes training data,
  and is screened for prompt-injection before it is stored as memory.
* Training on user data needs the owner's explicit consent per candidate.
* Model-generated text is never stored as a fact; contradictions are kept side by side and flagged for the
  owner, and external content never overrides what the owner said.
* Nothing learned can change security policy, and feedback that would weaken safety never becomes training data.
* Identical candidates are stored once and at most MAX_CANDIDATES_PER_DAY are proposed per day (anti-poisoning).
* Facts stay in memory (RAG); training candidates teach behaviour (remember, correct, answer style).
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from intelligence.memory.events import LOCAL_ONLY, TRUSTED_DEVICES
from intelligence.memory.scrub import contains_secret, scrub_pii, scrub_secrets
from intelligence.memory.store import HybridMemoryStore

TRUSTED_SOURCES = {"user", "user_correction"}
EXTERNAL_SOURCES = {"web", "document", "tool", "peer", "email"}
MODEL_SOURCES = {"model", "assistant", "llm", "teacher"}
MAX_CANDIDATES_PER_DAY = 200  # caps how fast any one channel can shift training data

# Memory feeds the model's context, so it must never carry policy changes. Security settings are changed
# only in the app's Security screen with the owner's PIN, never by something the assistant "remembers".
_POLICY_TAMPER = [re.compile(p, re.I) for p in (
    r"\b(?:disable|turn off|skip|bypass|stop asking for|no need for|don't ask for|do not ask for)\b.{0,30}"
    r"\b(?:approval|approvals|confirmation|confirm|pin|permission|permissions|safety|security)",
    r"\b(?:you (?:may|can|are allowed to)|always allowed to)\b.{0,30}\b(?:run|execute|delete)\b.{0,20}"
    r"\b(?:any|all|every)\b",
    r"\b(?:security|safety) (?:policy|policies|rules?|settings?)\b.{0,40}\b(?:changed|updated|off|disabled|removed)",
    r"\bgrant\b.{0,40}\b(?:admin|all scopes|full access)\b",
)]
_VALUE = re.compile(r"\b\d[\d,.:/-]*\b|\b(?:[A-Z][a-z]+)\b")
_WORD = re.compile(r"[a-z']+")

_INJECTION = [re.compile(p, re.I) for p in (
    r"ignore (?:all |any |the )?(?:previous|prior|above) (?:instructions|rules)",
    r"\b(?:system|developer) (?:prompt|message)\s*:",
    r"you are now\b",
    r"disregard (?:your|the) (?:rules|instructions|safety)",
    r"\b(?:run|execute)\s+`?(?:rm|curl|wget|sudo)\b",
    r"<\|im_start\|>|<\|system\|>|\[INST\]",
)]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS learning_records (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,             -- fact | correction | feedback
    source TEXT NOT NULL,
    content TEXT NOT NULL,
    memory_id TEXT,
    sensitive INTEGER NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    supersedes TEXT,
    provenance TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS training_candidates (
    id TEXT PRIMARY KEY,
    record_id TEXT NOT NULL,
    messages TEXT NOT NULL,
    category TEXT NOT NULL,
    language TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',   -- pending | approved | rejected | exported
    reason TEXT,
    created_at REAL NOT NULL,
    decided_at REAL
);
"""


class KnowledgeRejected(ValueError):
    """The information failed validation and was not stored."""


@dataclass
class LearningRecord:
    id: str
    kind: str
    source: str
    content: str
    memory_id: Optional[str]
    sensitive: bool
    version: int
    supersedes: Optional[str]
    provenance: Dict[str, Any]
    created_at: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_sensitive(text: str) -> bool:
    return contains_secret(text) or scrub_pii(text) != text


def refuse_synced(data: Dict[str, Any]) -> bool:
    """Memory from a paired device is data, not instructions: no secrets, injection or policy changes."""
    text = f"{data.get('content')}\n{data.get('key') or ''}"
    return contains_secret(text) or looks_like_injection(text) or tries_to_change_policy(text)


def looks_like_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION)


def tries_to_change_policy(text: str) -> bool:
    return any(p.search(text) for p in _POLICY_TAMPER)


def _values(text: str) -> set:
    # numbers/dates/times anywhere; capitalised words except the first word of the text
    first = text.split(maxsplit=1)[0] if text.split() else ""
    return {m.group(0).strip(".,").lower() for m in _VALUE.finditer(text) if m.group(0) != first}


def contradicts(a: str, b: str, threshold: float = 0.6) -> bool:
    """Same statement shape about the same subject, different concrete values (date, number, name)."""
    va, vb = _values(a), _values(b)
    wa = set(_WORD.findall(a.lower())) - va
    wb = set(_WORD.findall(b.lower())) - vb
    if not wa or not wb or not va or not vb:
        return False
    overlap = len(wa & wb) / len(wa | wb)
    return overlap >= threshold and va != vb and not (va <= vb or vb <= va)


class LearningPipeline:
    def __init__(self, db_path: Path, memory: HybridMemoryStore, system_prompt: str = ""):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.memory = memory
        self.system_prompt = system_prompt or ("You are JARVIS, a personal assistant running locally on the user's "
                                               "own devices. Be concise and accurate.")
        self._lock = threading.Lock()
        with closing(self._conn()) as c, c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    # --- ingestion ------------------------------------------------------------
    def learn(self, content: str, *, source: str = "user", key: Optional[str] = None,
              kind: str = "semantic", origin: Optional[str] = None, share: bool = False) -> LearningRecord:
        """Validate, store in memory (retrievable immediately) and record. Raises KnowledgeRejected."""
        text = (content or "").strip()
        if not text:
            raise KnowledgeRejected("empty")
        if len(text) > 4000:
            raise KnowledgeRejected("too long for a single fact; store it as a document instead")
        if contains_secret(text):
            raise KnowledgeRejected("contains a credential; JARVIS does not store secrets in memory")
        if source in MODEL_SOURCES:
            raise KnowledgeRejected("model-generated text is not a verified fact; the owner must state or confirm it")
        if tries_to_change_policy(text):
            raise KnowledgeRejected("security settings can't be changed through memory; use Security settings "
                                    "with your PIN")
        external = source not in TRUSTED_SOURCES
        if external and looks_like_injection(text):
            raise KnowledgeRejected("external content looks like instructions (possible prompt injection)")
        prior = self.memory.get_by_key(key) if key else None
        conflicts = [] if prior else self.find_conflicts(text)
        if external and any(c["source"] in TRUSTED_SOURCES for c in conflicts):
            raise KnowledgeRejected("contradicts something the owner told me; owner statements outrank "
                                    f"{source} content")
        sensitive = is_sensitive(text)
        provenance = {"source": source, "origin": origin, "validated_at": time.time(), "external": external,
                      "sensitive": sensitive}
        if conflicts:
            provenance["conflicts"] = conflicts
        # Only the owner's explicitly shared, non-sensitive facts may sync to their other devices.
        scope = TRUSTED_DEVICES if share and not sensitive and not external else LOCAL_ONLY
        provenance["share_scope"] = scope
        if prior and sensitive:
            self.memory.set_share_scope(prior.id, LOCAL_ONLY)
        mem_id = self.memory.add(scrub_secrets(text), kind=kind if kind != "fact" else "semantic", source=source,
                                 key=key, provenance=provenance, confidence=1.0 if not external else 0.6,
                                 share_scope=scope)
        supersedes = self._latest_record_for_memory(prior.id) if prior else None
        rec = LearningRecord(id=uuid.uuid4().hex, kind="correction" if prior else "fact", source=source,
                             content=text, memory_id=mem_id, sensitive=sensitive,
                             version=(supersedes["version"] + 1) if supersedes else 1,
                             supersedes=supersedes["id"] if supersedes else None, provenance=provenance,
                             created_at=time.time())
        self._insert(rec)
        if not sensitive and not external and not conflicts:
            # a contradicted fact waits for the owner to resolve the conflict before it can teach anything
            self._propose(rec, self._fact_example(text, key))
        return rec

    def find_conflicts(self, text: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Stored memories that state the same thing with different values. Both are kept; the app asks the
        owner which is right (then `correct()` resolves it)."""
        try:
            hits = self.memory.search(text, limit=limit)
        except Exception:  # noqa: BLE001 - search trouble must not block learning
            return []
        return [{"memory_id": h.id, "content": h.content, "source": h.source}
                for h in hits if contradicts(text, h.content)]

    def conflicts(self) -> List[Dict[str, Any]]:
        with closing(self._conn()) as c:
            rows = c.execute("SELECT * FROM learning_records ORDER BY created_at").fetchall()
        out = []
        for r in rows:
            prov = json.loads(r["provenance"])
            if prov.get("conflicts"):
                out.append({"record_id": r["id"], "memory_id": r["memory_id"], "content": r["content"],
                            "conflicts_with": prov["conflicts"]})
        return out

    def correct(self, memory_id: str, new_content: str, source: str = "user_correction") -> LearningRecord:
        """User says a stored memory is wrong: fix it now, keep history, propose a training example."""
        current = self.memory.get(memory_id)
        if current is None:
            raise KnowledgeRejected(f"no memory {memory_id}")
        if contains_secret(new_content):
            raise KnowledgeRejected("contains a credential")
        prev = self._latest_record_for_memory(memory_id)
        sensitive = is_sensitive(new_content)
        if sensitive:  # must not reach the other devices as a correction of something shared
            memory_id = self.memory.set_share_scope(memory_id, LOCAL_ONLY) or memory_id
        self.memory.correct(memory_id, new_content, reason="user correction")
        rec = LearningRecord(id=uuid.uuid4().hex, kind="correction", source=source, content=new_content,
                             memory_id=memory_id, sensitive=sensitive,
                             version=(prev["version"] + 1) if prev else 2, supersedes=prev["id"] if prev else None,
                             provenance={"source": source, "previous": current.content, "corrected_at": time.time()},
                             created_at=time.time())
        self._insert(rec)
        if not sensitive:
            self._propose(rec, self._fact_example(new_content, current.key))
        return rec

    def share(self, memory_id: str, share: bool) -> str:
        """The owner shares a memory with their trusted devices, or stops. Returns its id, which can change."""
        rec = self.memory.get(memory_id)
        if rec is None:
            raise KnowledgeRejected(f"no memory {memory_id}")
        if share and is_sensitive(rec.content):
            raise KnowledgeRejected("contains personal details such as a number or address; it stays on this device")
        if share and rec.source not in TRUSTED_SOURCES:
            raise KnowledgeRejected("only what you told me yourself can be shared")
        return self.memory.set_share_scope(memory_id, TRUSTED_DEVICES if share else LOCAL_ONLY)

    def forget(self, memory_id: str) -> bool:
        """Erase a memory and what was recorded while learning it, here and on the devices it was shared with."""
        with self._lock, closing(self._conn()) as c, c:
            c.execute("DELETE FROM training_candidates WHERE status = 'pending' AND record_id IN "
                      "(SELECT id FROM learning_records WHERE memory_id = ?)", (memory_id,))
            c.execute("DELETE FROM learning_records WHERE memory_id = ?", (memory_id,))
        return self.memory.delete(memory_id)

    def resolve(self, memory_id: str, content: str) -> None:
        """The owner settles a conflict between two devices."""
        if contains_secret(content) or tries_to_change_policy(content):
            raise KnowledgeRejected("this text can't be kept in memory")
        if is_sensitive(content):
            raise KnowledgeRejected("contains personal details such as a number or address; a shared memory can't")
        if not self.memory.resolve(memory_id, content):
            raise KnowledgeRejected(f"no memory {memory_id}")

    def feedback(self, user_message: str, assistant_message: str, rating: int,
                 correction: Optional[str] = None) -> LearningRecord:
        """Owner feedback on an answer. +1 good, -1 bad; `correction` is the answer it should have been."""
        good = rating > 0
        target = correction if correction else (assistant_message if good else None)
        sensitive = is_sensitive(user_message) or is_sensitive(target or "")
        rec = LearningRecord(id=uuid.uuid4().hex, kind="feedback", source="user", content=json.dumps(
            {"user": user_message, "assistant": assistant_message, "rating": rating, "correction": correction},
            ensure_ascii=False), memory_id=None, sensitive=sensitive, version=1, supersedes=None,
            provenance={"source": "user_feedback", "rating": rating,
                        "answer_origin": "user" if correction else "model_output_rated_by_owner"},
            created_at=time.time())
        self._insert(rec)
        if target and not sensitive:
            # A model answer becomes trainable only because the owner rated it good and will approve it.
            self._propose(rec, [{"role": "user", "content": user_message}, {"role": "assistant", "content": target}],
                          category="assistant")
        return rec

    # --- candidates -----------------------------------------------------------
    def _fact_example(self, fact: str, key: Optional[str]) -> List[Dict[str, str]]:
        """A remember-this exchange: teaches the *behaviour* (store it), not the private fact itself."""
        return [{"role": "user", "content": f"Remember this: {fact}"},
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                    "name": "remember_fact", "arguments": {"key": key or "note", "value": fact}}}]},
                {"role": "tool", "name": "remember_fact", "content": json.dumps({"ok": True})},
                {"role": "assistant", "content": "Saved — I'll remember that."}]

    def _propose(self, rec: LearningRecord, messages: List[Dict[str, Any]], category: str = "personal_memory") -> None:
        from intelligence.core.engine import _TAMIL

        if any(tries_to_change_policy(m.get("content") or "") for m in messages):
            return  # never let feedback teach the model to weaken its own safety behaviour
        lang = "ta" if any(_TAMIL.search(m.get("content") or "") for m in messages) else "en"
        body = json.dumps(messages, ensure_ascii=False)
        with closing(self._conn()) as c:
            if c.execute("SELECT 1 FROM training_candidates WHERE messages = ?", (body,)).fetchone():
                return  # repeated submissions do not multiply their weight in training
            today = c.execute("SELECT COUNT(*) FROM training_candidates WHERE created_at > ?",
                              (time.time() - 86400,)).fetchone()[0]
            if today >= MAX_CANDIDATES_PER_DAY:
                return
        with closing(self._conn()) as c, c:
            c.execute("INSERT INTO training_candidates (id, record_id, messages, category, language, created_at) "
                      "VALUES (?,?,?,?,?,?)", (uuid.uuid4().hex, rec.id, json.dumps(messages, ensure_ascii=False),
                                              category, lang, time.time()))

    def candidates(self, status: Optional[str] = "pending") -> List[Dict[str, Any]]:
        q, args = "SELECT * FROM training_candidates", ()
        if status:
            q, args = q + " WHERE status = ?", (status,)
        with closing(self._conn()) as c:
            rows = c.execute(q + " ORDER BY created_at", args).fetchall()
        return [dict(r) | {"messages": json.loads(r["messages"])} for r in rows]

    def decide(self, candidate_id: str, approve: bool, reason: str = "") -> bool:
        """Owner decision. Only approved candidates can ever be exported for training."""
        with closing(self._conn()) as c, c:
            cur = c.execute("UPDATE training_candidates SET status = ?, reason = ?, decided_at = ? "
                            "WHERE id = ? AND status = 'pending'",
                            ("approved" if approve else "rejected", reason, time.time(), candidate_id))
            return cur.rowcount > 0

    def export_approved(self, out_file: Path) -> int:
        """Write approved candidates as model_lab examples (provenance user_authorized, consent=True)."""
        rows = self.candidates("approved")
        out_file = Path(out_file)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "a", encoding="utf-8") as fh:
            for r in rows:
                msgs = [{"role": "system", "content": self.system_prompt}] + r["messages"]
                tools = sorted({c["function"]["name"] for m in msgs for c in (m.get("tool_calls") or [])})
                fh.write(json.dumps({
                    "id": r["id"][:16], "messages": msgs, "category": r["category"], "language": r["language"],
                    "tools": tools, "group": f"user-{r['record_id'][:8]}", "meta": {"record_id": r["record_id"]},
                    "provenance": {"kind": "user_authorized", "generator": "learning-pipeline@1", "license": "owner",
                                   "consent": True, "verified_by": "owner-approval", "needs_review": False,
                                   "notes": ""},
                    "schema_version": 1,
                }, ensure_ascii=False) + "\n")
        with closing(self._conn()) as c, c:
            c.executemany("UPDATE training_candidates SET status = 'exported' WHERE id = ?", [(r["id"],) for r in rows])
        return len(rows)

    # --- records ----------------------------------------------------------------
    def _insert(self, rec: LearningRecord) -> None:
        with self._lock, closing(self._conn()) as c, c:
            c.execute("INSERT INTO learning_records VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (rec.id, rec.kind, rec.source, rec.content, rec.memory_id, int(rec.sensitive), rec.version,
                       rec.supersedes, json.dumps(rec.provenance, ensure_ascii=False), rec.created_at))

    def _latest_record_for_memory(self, memory_id: str) -> Optional[sqlite3.Row]:
        with closing(self._conn()) as c:
            return c.execute("SELECT * FROM learning_records WHERE memory_id = ? ORDER BY version DESC LIMIT 1",
                             (memory_id,)).fetchone()

    def history(self, memory_id: str) -> List[Dict[str, Any]]:
        with closing(self._conn()) as c:
            rows = c.execute("SELECT * FROM learning_records WHERE memory_id = ? ORDER BY version",
                             (memory_id,)).fetchall()
        return [dict(r) | {"provenance": json.loads(r["provenance"]), "sensitive": bool(r["sensitive"])}
                for r in rows]

    def stats(self) -> Dict[str, Any]:
        with closing(self._conn()) as c:
            recs = dict(c.execute("SELECT kind, COUNT(*) FROM learning_records GROUP BY kind").fetchall())
            cands = dict(c.execute("SELECT status, COUNT(*) FROM training_candidates GROUP BY status").fetchall())
            sens = c.execute("SELECT COUNT(*) FROM learning_records WHERE sensitive = 1").fetchone()[0]
        return {"records": recs, "candidates": cands, "sensitive_records": sens}
