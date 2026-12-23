"""SQLite storage. Every step is recorded, so an interrupted collection resumes where it stopped."""
import gzip
import pathlib
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS windows(repo TEXT, day TEXT, status TEXT, total INT, listed INT,
  PRIMARY KEY(repo, day, status));
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, repo TEXT, workflow_id INT, workflow TEXT, event TEXT,
  branch TEXT, head_repo INT, sha TEXT, attempts INT, conclusion TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS checked(kind TEXT, run_id INT, error TEXT, PRIMARY KEY(kind, run_id));
CREATE TABLE IF NOT EXISTS failures(job_id INTEGER PRIMARY KEY, repo TEXT, run_id INT, attempt INT, name TEXT,
  step TEXT, step_kind TEXT, label TEXT, repeats INT, fixed_by_run INT, started_at TEXT, completed_at TEXT,
  log_status TEXT, log_path TEXT, log_bytes INT, signature TEXT, group_id INT);
CREATE INDEX IF NOT EXISTS runs_repo ON runs(repo, created_at);
"""


class Store:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "ci.db")
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def rows(self, sql, args=()):
        return [dict(r) for r in self.db.execute(sql, args)]

    def upsert(self, table, row, ignore=False):
        verb = "INSERT OR IGNORE" if ignore else "INSERT OR REPLACE"
        self.db.execute(f"{verb} INTO {table}({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values()))

    def save_log(self, repo, job_id, data):
        rel = pathlib.Path("logs", repo.replace("/", "__"), f"{job_id}.log.gz")
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(data))
        tmp.replace(path)
        return rel.as_posix()

    def log_disk_bytes(self):
        return sum(p.stat().st_size for p in (self.root / "logs").rglob("*.gz"))
