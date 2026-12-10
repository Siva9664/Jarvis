"""
Database access layer and CRUD operations for Central Brain.
"""

import json
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional

from backend.app.db.database import get_db
from shared.constants import ApprovalStatus, TaskStatus
from shared.protocols import DeviceHeartbeat, DeviceRegistrationRequest


class DBManager:
    def __init__(self):
        self.db = get_db()

    # --- Device Registry CRUD ---
    def register_or_update_device(self, req: DeviceRegistrationRequest) -> Dict[str, Any]:
        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO devices (
                    device_id, name, os_name, os_version, arch, ip_address,
                    status, cpu_cores, ram_total_mb, has_gpu, gpu_name, disk_free_gb,
                    capabilities, last_heartbeat
                ) VALUES (?, ?, ?, ?, ?, ?, 'online', ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(device_id) DO UPDATE SET
                    name = excluded.name,
                    os_name = excluded.os_name,
                    os_version = excluded.os_version,
                    arch = excluded.arch,
                    ip_address = excluded.ip_address,
                    status = 'online',
                    cpu_cores = excluded.cpu_cores,
                    ram_total_mb = excluded.ram_total_mb,
                    has_gpu = excluded.has_gpu,
                    gpu_name = excluded.gpu_name,
                    disk_free_gb = excluded.disk_free_gb,
                    capabilities = excluded.capabilities,
                    last_heartbeat = CURRENT_TIMESTAMP
                """,
                (
                    req.device_id, req.name, req.os_name, req.os_version, req.arch,
                    req.ip_address, req.cpu_cores, req.ram_total_mb, 1 if req.has_gpu else 0,
                    req.gpu_name, req.disk_free_gb, json.dumps(req.capabilities)
                )
            )
            conn.commit()
            return self.get_device(req.device_id)

    def update_heartbeat(self, heartbeat: DeviceHeartbeat):
        with self.db.get_connection() as conn:
            # Update device status
            conn.execute(
                """
                UPDATE devices SET
                    status = 'online',
                    disk_free_gb = ?,
                    last_heartbeat = CURRENT_TIMESTAMP
                WHERE device_id = ?
                """,
                (heartbeat.metrics.disk_free_gb, heartbeat.device_id)
            )
            # Record telemetry metric
            conn.execute(
                """
                INSERT INTO device_metrics (
                    device_id, cpu_percent, ram_used_mb, gpu_util_percent,
                    disk_free_gb, active_workloads
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    heartbeat.device_id, heartbeat.metrics.cpu_percent,
                    heartbeat.metrics.ram_used_mb, heartbeat.metrics.gpu_util_percent,
                    heartbeat.metrics.disk_free_gb, heartbeat.metrics.active_workloads
                )
            )
            conn.commit()

    def mark_stale_devices_offline(self, timeout_seconds: int = 45) -> int:
        cutoff = datetime.utcnow() - timedelta(seconds=timeout_seconds)
        with self.db.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE devices SET status = 'offline'
                WHERE status = 'online' AND last_heartbeat < ?
                """,
                (cutoff.strftime("%Y-%m-%d %H:%M:%S"),)
            )
            conn.commit()
            return cursor.rowcount

    def get_device(self, device_id: str) -> Optional[Dict[str, Any]]:
        with self.db.get_connection() as conn:
            cursor = conn.execute("SELECT * FROM devices WHERE device_id = ?", (device_id,))
            row = cursor.fetchone()
            if not row:
                return None
            data = dict(row)
            data["capabilities"] = json.loads(data["capabilities"]) if data.get("capabilities") else []
            return data

    def list_devices(self, online_only: bool = False) -> List[Dict[str, Any]]:
        query = "SELECT * FROM devices"
        if online_only:
            query += " WHERE status = 'online'"
        query += " ORDER BY name ASC"
        with self.db.get_connection() as conn:
            rows = conn.execute(query).fetchall()
            devices = []
            for r in rows:
                d = dict(r)
                d["capabilities"] = json.loads(d["capabilities"]) if d.get("capabilities") else []
                devices.append(d)
            return devices

    # --- Tasks CRUD ---
    def create_task(
        self,
        task_id: str,
        session_id: str,
        title: str,
        description: Optional[str] = None,
        assigned_device_id: Optional[str] = None,
        project_path: Optional[str] = None,
        command: Optional[str] = None,
        status: TaskStatus = TaskStatus.CREATED,
    ) -> Dict[str, Any]:
        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, session_id, title, description, assigned_device_id,
                    project_path, command, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                """,
                (task_id, session_id, title, description, assigned_device_id, project_path, command, status.value)
            )
            conn.commit()
            return self.get_task(task_id)

    def update_task_status(
        self,
        task_id: str,
        status: TaskStatus,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        device_id: Optional[str] = None,
    ):
        result_str = json.dumps(result) if result else None
        completed_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S") if status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED) else None
        with self.db.get_connection() as conn:
            conn.execute(
                """
                UPDATE tasks SET
                    status = ?,
                    result = COALESCE(?, result),
                    error = COALESCE(?, error),
                    assigned_device_id = COALESCE(?, assigned_device_id),
                    updated_at = CURRENT_TIMESTAMP,
                    completed_at = COALESCE(?, completed_at)
                WHERE task_id = ?
                """,
                (status.value, result_str, error, device_id, completed_at, task_id)
            )
            conn.commit()

    # Columns transition_task() may set alongside the status.
    _TRANSITION_FIELDS = ("result", "error", "cancel_requested_at", "cancel_sent_at", "cancel_outcome", "cancel_detail")

    def transition_task(
        self,
        task_id: str,
        to_status: TaskStatus,
        from_statuses: Iterable[TaskStatus],
        require_cancel_requested: bool = False,
        **fields: Any,
    ) -> bool:
        """Atomically move a task to `to_status` only if it is currently in `from_statuses`.

        Returns False (and changes nothing) otherwise, so concurrent events (stop vs.
        completion, duplicate acks) cannot overwrite each other. `cancel_requested_at`
        is only set if it is still empty, keeping the first stop time.
        """
        unknown = set(fields) - set(self._TRANSITION_FIELDS)
        if unknown:
            raise ValueError(f"unknown task fields: {sorted(unknown)}")
        sets = ["status = ?", "updated_at = CURRENT_TIMESTAMP"]
        params: List[Any] = [to_status.value]
        for name, value in fields.items():
            if name == "result" and value is not None:
                value = json.dumps(value)
            if name == "cancel_requested_at":
                sets.append("cancel_requested_at = COALESCE(cancel_requested_at, ?)")
            else:
                sets.append(f"{name} = ?")
            params.append(value)
        if to_status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
            sets.append("completed_at = COALESCE(completed_at, ?)")
            params.append(datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"))
        froms = [s.value for s in from_statuses]
        where = f"task_id = ? AND status IN ({','.join('?' * len(froms))})"
        if require_cancel_requested:
            where += " AND cancel_requested_at IS NOT NULL"
        with self.db.get_connection() as conn:
            cursor = conn.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE {where}", (*params, task_id, *froms))
            conn.commit()
            return cursor.rowcount > 0

    def list_tasks_with_status(
        self, statuses: Iterable[TaskStatus], device_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        values = [s.value for s in statuses]
        query = f"SELECT * FROM tasks WHERE status IN ({','.join('?' * len(values))})"
        params: List[Any] = list(values)
        if device_id is not None:
            query += " AND assigned_device_id = ?"
            params.append(device_id)
        with self.db.get_connection() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def reject_pending_approvals_for_task(self, task_id: str) -> List[str]:
        """Reject every still-pending approval of a task (used when the task is stopped)."""
        with self.db.get_connection() as conn:
            ids = [r["approval_id"] for r in conn.execute(
                "SELECT approval_id FROM approvals WHERE task_id = ? AND status = 'PENDING'", (task_id,)
            ).fetchall()]
            conn.execute(
                "UPDATE approvals SET status = 'REJECTED', resolved_at = CURRENT_TIMESTAMP "
                "WHERE task_id = ? AND status = 'PENDING'",
                (task_id,),
            )
            conn.commit()
        return ids

    def add_task_event(self, task_id: str, event_type: str, payload: Dict[str, Any], device_id: Optional[str] = None):
        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO task_events (task_id, event_type, device_id, payload, created_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (task_id, event_type, device_id, json.dumps(payload))
            )
            conn.commit()

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self.db.get_connection() as conn:
            cursor = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,))
            row = cursor.fetchone()
            if not row:
                return None
            d = dict(row)
            if d.get("result"):
                try:
                    d["result"] = json.loads(d["result"])
                except Exception:
                    pass
            return d

    def list_tasks(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.db.get_connection() as conn:
            rows = conn.execute("SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            tasks = []
            for r in rows:
                d = dict(r)
                if d.get("result"):
                    try:
                        d["result"] = json.loads(d["result"])
                    except Exception:
                        pass
                tasks.append(d)
            return tasks

    # --- Approvals CRUD ---
    def create_approval(
        self,
        approval_id: str,
        task_id: str,
        device_id: str,
        action_type: str,
        description: str,
        payload: Dict[str, Any],
        diff: Optional[str] = None,
        expires_seconds: int = 300,
        operation_hash: Optional[str] = None,
        policy_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        expires_at = datetime.utcnow() + timedelta(seconds=expires_seconds)
        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO approvals (
                    approval_id, task_id, device_id, action_type, description,
                    payload, diff, status, expires_at, operation_hash, policy_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?)
                """,
                (
                    approval_id,
                    task_id,
                    device_id,
                    action_type,
                    description,
                    json.dumps(payload),
                    diff,
                    expires_at.strftime("%Y-%m-%d %H:%M:%S"),
                    operation_hash,
                    policy_version,
                ),
            )
            conn.commit()
            return self.get_approval(approval_id)

    def resolve_approval(self, approval_id: str, approved: bool) -> bool:
        new_status = ApprovalStatus.APPROVED.value if approved else ApprovalStatus.REJECTED.value
        with self.db.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE approvals SET
                    status = ?,
                    resolved_at = CURRENT_TIMESTAMP
                WHERE approval_id = ? AND status = 'PENDING'
                """,
                (new_status, approval_id)
            )
            conn.commit()
            return cursor.rowcount > 0

    def get_approval(self, approval_id: str) -> Optional[Dict[str, Any]]:
        with self.db.get_connection() as conn:
            row = conn.execute("SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            if d.get("payload"):
                try:
                    d["payload"] = json.loads(d["payload"])
                except Exception:
                    pass
            return d

    def list_pending_approvals(self) -> List[Dict[str, Any]]:
        with self.db.get_connection() as conn:
            rows = conn.execute("SELECT * FROM approvals WHERE status = 'PENDING' ORDER BY created_at ASC").fetchall()
            res = []
            for r in rows:
                d = dict(r)
                if d.get("payload"):
                    try:
                        d["payload"] = json.loads(d["payload"])
                    except Exception:
                        pass
                res.append(d)
            return res

    # --- Facts / Memory CRUD ---
    def set_fact(self, key: str, value: str, category: str = "general", source: str = "user"):
        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO facts (key, value, category, source, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    category = excluded.category,
                    source = excluded.source,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (key, value, category, source)
            )
            conn.commit()

    def get_fact(self, key: str) -> Optional[str]:
        with self.db.get_connection() as conn:
            row = conn.execute("SELECT value FROM facts WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else None

    def list_facts(self) -> List[Dict[str, Any]]:
        with self.db.get_connection() as conn:
            rows = conn.execute("SELECT * FROM facts ORDER BY category, key").fetchall()
            return [dict(r) for r in rows]

    def search_facts(self, query: str) -> List[Dict[str, Any]]:
        with self.db.get_connection() as conn:
            rows = conn.execute("SELECT * FROM facts WHERE key LIKE ? OR value LIKE ?", (f"%{query}%", f"%{query}%")).fetchall()
            return [dict(r) for r in rows]

    # --- Audit Logs ---
    def record_audit(self, actor: str, action: str, risk_level: str, result: str, device_id: Optional[str] = None, details: Optional[str] = None):
        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO security_audit_logs (actor, action, risk_level, result, device_id, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (actor, action, risk_level, result, device_id, details)
            )
            conn.commit()

    def list_audits(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.db.get_connection() as conn:
            rows = conn.execute("SELECT * FROM security_audit_logs ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]
