"""
Central Brain SQLite Database Connection & Initialization.
Enables WAL mode and foreign keys for high-concurrency async operations.
"""

import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Optional

from backend.app.core.config import get_config

BUSY_SECONDS = 5.0  # how long to wait for another process that is writing

SCHEMA_SQL = """
-- Devices Registry
CREATE TABLE IF NOT EXISTS devices (
    device_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    os_name TEXT NOT NULL,
    os_version TEXT NOT NULL,
    arch TEXT NOT NULL,
    ip_address TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'offline',
    cpu_cores INTEGER NOT NULL,
    ram_total_mb INTEGER NOT NULL,
    has_gpu BOOLEAN NOT NULL DEFAULT 0,
    gpu_name TEXT,
    disk_free_gb REAL NOT NULL,
    capabilities TEXT NOT NULL,
    last_heartbeat TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Live Telemetry Log
CREATE TABLE IF NOT EXISTS device_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id TEXT NOT NULL REFERENCES devices(device_id) ON DELETE CASCADE,
    cpu_percent REAL NOT NULL,
    ram_used_mb INTEGER NOT NULL,
    gpu_util_percent REAL,
    disk_free_gb REAL NOT NULL,
    active_workloads INTEGER NOT NULL DEFAULT 0,
    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Distributed Tasks
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT,
    assigned_device_id TEXT REFERENCES devices(device_id),
    status TEXT NOT NULL,
    priority INTEGER DEFAULT 5,
    requires_approval BOOLEAN DEFAULT 0,
    project_path TEXT,
    command TEXT,
    result TEXT,
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP
);

-- Task Events & Output Stream History
CREATE TABLE IF NOT EXISTS task_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    device_id TEXT,
    payload TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Interactive Approval Challenges
CREATE TABLE IF NOT EXISTS approvals (
    approval_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
    device_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    description TEXT NOT NULL,
    payload TEXT NOT NULL,
    diff TEXT,
    status TEXT NOT NULL DEFAULT 'PENDING',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP NOT NULL,
    resolved_at TIMESTAMP,
    operation_hash TEXT,
    policy_version TEXT
);

-- Facts & User Memory
CREATE TABLE IF NOT EXISTS facts (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    category TEXT DEFAULT 'general',
    confidence REAL DEFAULT 1.0,
    source TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Conversations & Messages
CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    device_id TEXT,
    tool_calls TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Security Audit Logs
CREATE TABLE IF NOT EXISTS security_audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    device_id TEXT,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    risk_level TEXT NOT NULL,
    result TEXT NOT NULL,
    details TEXT
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_devices_status ON devices(status);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
CREATE INDEX IF NOT EXISTS idx_task_events_task_id ON task_events(task_id);
CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals(status);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);
    -- Users Table
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL UNIQUE,
        email TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        is_admin BOOLEAN NOT NULL DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS token_blacklist (
        token TEXT PRIMARY KEY,
        expires_at TIMESTAMP NOT NULL
    );
    CREATE TABLE IF NOT EXISTS policies (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        version TEXT NOT NULL,
        definition JSON NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS policy_audit (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        decision TEXT NOT NULL,
        operation_json JSON NOT NULL,
        user_id TEXT NOT NULL,
        device_id TEXT NOT NULL,
        policy_version TEXT NOT NULL,
        risk_level TEXT NOT NULL
    );
    -- The audit tables are append-only: no code path can change or delete an entry.
    CREATE TRIGGER IF NOT EXISTS security_audit_no_update BEFORE UPDATE ON security_audit_logs
    BEGIN SELECT RAISE(ABORT, 'the audit log is append-only'); END;
    CREATE TRIGGER IF NOT EXISTS security_audit_no_delete BEFORE DELETE ON security_audit_logs
    BEGIN SELECT RAISE(ABORT, 'the audit log is append-only'); END;
    CREATE TRIGGER IF NOT EXISTS policy_audit_no_update BEFORE UPDATE ON policy_audit
    BEGIN SELECT RAISE(ABORT, 'the audit log is append-only'); END;
    CREATE TRIGGER IF NOT EXISTS policy_audit_no_delete BEFORE DELETE ON policy_audit
    BEGIN SELECT RAISE(ABORT, 'the audit log is append-only'); END;
"""

class Database:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or get_config().db_path
        self._init_db()

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=BUSY_SECONDS)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self):
        """Safe when several processes open the same new database at once: one of them sets it up, the others wait
        for it and then find everything in place."""
        with closing(self.get_connection()) as conn, conn:
            _use_wal(conn)
            # The write lock is taken before anything is looked at, and held until the commit. (executescript() would
            # commit a transaction that is already open, so BEGIN has to be part of the script.)
            conn.executescript("BEGIN IMMEDIATE;\n" + SCHEMA_SQL)
            _add_missing_columns(conn)


def _use_wal(conn: sqlite3.Connection) -> None:
    """Cannot be done inside a transaction, and SQLite reports "database is locked" here without waiting for the busy
    timeout when another process is switching the same file."""
    deadline = time.monotonic() + BUSY_SECONDS
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or time.monotonic() > deadline:
                raise
        time.sleep(0.02)


# Columns added after the first release. CREATE TABLE IF NOT EXISTS does not
# alter existing hub databases, so add them in place (idempotent).
MIGRATION_COLUMNS = {
    "approvals": {"risk_level": "TEXT", "tool_name": "TEXT"},
    "devices": {"public_key": "TEXT"},
}


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    """Call it with the write lock held, or another process can add a column between the check and the ALTER."""
    for table, columns in MIGRATION_COLUMNS.items():
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, sql_type in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")

_db_instance = None

def get_db() -> Database:
    global _db_instance
    if _db_instance is None:
        _db_instance = Database()
    return _db_instance
