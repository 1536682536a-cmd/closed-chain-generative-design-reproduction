"""Transactional work queue; immutable JSON evidence remains in Library."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from spatial_folding_wing.dual_route.storage import identity


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def exclusive(root):
    path = Path(root) / "runner.lock"
    with path.open("a+b") as handle:
        if path.stat().st_size == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            unlock = lambda: (handle.seek(0), msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1))
        except ImportError:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            unlock = lambda: fcntl.flock(handle, fcntl.LOCK_UN)
        except OSError as error:
            raise RuntimeError("Another worker owns this campaign") from error
        try:
            yield
        finally:
            unlock()


class State:
    def __init__(self, root):
        self.root = Path(root)
        self.db = sqlite3.connect(self.root / "state.sqlite", timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS tasks(key TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS streams(task TEXT, family TEXT, cursor INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(task,family));
            CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, kind TEXT, task TEXT, family TEXT,
                payload TEXT, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, result_path TEXT);
            CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY AUTOINCREMENT, job TEXT, batch TEXT,
                started TEXT, finished TEXT, status TEXT, result_path TEXT);
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, utc TEXT, kind TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS batches(id INTEGER PRIMARY KEY AUTOINCREMENT, started TEXT, finished TEXT, result_path TEXT);
        """)
        self.db.commit()

    def close(self):
        self.db.close()

    def put_meta(self, key, payload):
        self.db.execute("INSERT INTO meta VALUES (?,?)", (key, json.dumps(payload, allow_nan=False)))
        self.db.commit()

    def meta(self, key):
        row = self.db.execute("SELECT payload FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def task(self, key):
        return json.loads(self.db.execute("SELECT payload FROM tasks WHERE key=?", (key,)).fetchone()[0])

    def add_task(self, key, task):
        self.db.execute("INSERT OR IGNORE INTO tasks VALUES (?,?)", (key, json.dumps(task, allow_nan=False)))
        self.db.commit()

    def enqueue(self, task, family, spec, kind="evaluate", origin="generation", extra=None):
        payload = {"spec": spec, "origin": origin, **(extra or {})}
        job = identity({"task": task, "family": family, "kind": kind,
                        "spec": spec, "plan": extra if kind == "plan" else None})
        cursor = self.db.execute("INSERT OR IGNORE INTO jobs(id,kind,task,family,payload,status) VALUES(?,?,?,?,?,?)",
            (job, kind, task, family, json.dumps(payload, allow_nan=False), "READY"))
        self.db.commit()
        return job, bool(cursor.rowcount)

    def recover(self):
        rows = self.db.execute("SELECT id FROM jobs WHERE status='RUNNING'").fetchall()
        self.db.execute("UPDATE jobs SET status='READY' WHERE status='RUNNING'")
        self.db.execute("UPDATE attempts SET status='INTERRUPTED',finished=? WHERE status='RUNNING'", (now(),))
        self.db.execute("UPDATE batches SET finished=? WHERE finished IS NULL", (now(),))
        if rows:
            self.db.execute("INSERT INTO events(utc,kind,payload) VALUES(?,?,?)",
                (now(), "RECOVERED_INTERRUPTED_JOBS", json.dumps([r[0] for r in rows])))
        self.db.commit()
        return len(rows)

    def take(self, task, family, kind, batch, only_ids=None):
        query = "SELECT * FROM jobs WHERE status='READY' AND task=? AND family=? AND kind=?"
        parameters = [task, family, kind]
        if only_ids is not None:
            if not only_ids:
                return None
            query += " AND id IN (" + ",".join("?" for _ in only_ids) + ")"
            parameters.extend(only_ids)
        row = self.db.execute(query + " ORDER BY rowid LIMIT 1", parameters).fetchone()
        if row is None:
            return None
        self.db.execute("UPDATE jobs SET status='RUNNING',attempts=attempts+1 WHERE id=?", (row["id"],))
        attempt = self.db.execute("INSERT INTO attempts(job,batch,started,status) VALUES(?,?,?,?)",
            (row["id"], batch, now(), "RUNNING")).lastrowid
        self.db.commit()
        return {**dict(row), "payload": json.loads(row["payload"]), "attempt_id": attempt}

    def finish(self, job, status, result_path, max_unknown_attempts):
        count = self.db.execute("SELECT attempts FROM jobs WHERE id=?", (job["id"],)).fetchone()[0]
        state = "DONE" if status != "UNKNOWN" else ("READY" if count < max_unknown_attempts else "DEFERRED")
        self.db.execute("UPDATE jobs SET status=?,result_path=? WHERE id=?", (state, str(result_path), job["id"]))
        self.db.execute("UPDATE attempts SET finished=?,status=?,result_path=? WHERE id=?",
            (now(), status, str(result_path), job["attempt_id"]))
        self.db.commit()

    def summary(self):
        return {"jobs": {r[0]: r[1] for r in self.db.execute("SELECT status,count(*) FROM jobs GROUP BY status")},
            "streams": [dict(r) for r in self.db.execute("SELECT * FROM streams ORDER BY task,family")],
            "attempts": self.db.execute("SELECT count(*) FROM attempts").fetchone()[0],
            "batches": self.db.execute("SELECT count(*) FROM batches").fetchone()[0],
            "tasks": self.db.execute("SELECT count(*) FROM tasks").fetchone()[0]}
