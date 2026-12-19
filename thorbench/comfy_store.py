"""Persistent browser-session ownership; no model-provided filesystem paths."""
import hashlib
from contextlib import contextmanager
import json
import os
import secrets
import sqlite3
import time


TERMINAL = ('success', 'failed', 'cancelled')


class Store:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS sessions (owner TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS jobs
                  (id TEXT PRIMARY KEY, owner TEXT NOT NULL, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS assets
                  (id TEXT PRIMARY KEY, owner TEXT NOT NULL, value TEXT NOT NULL);
            ''')
        os.chmod(path, 0o600)

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def session(self, cookie):
        owner = hashlib.sha256((cookie or '').encode()).hexdigest()
        with self.connect() as db:
            if cookie and db.execute('SELECT 1 FROM sessions WHERE owner=?', (owner,)).fetchone():
                return owner, None
            token = secrets.token_hex(32)
            owner = hashlib.sha256(token.encode()).hexdigest()
            db.execute('INSERT INTO sessions VALUES (?)', (owner,))
        return owner, token

    def save_job(self, record):
        value = {**record, 'updated_at': time.time()}
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO jobs VALUES (?,?,?)',
                       (record['id'], record['owner'], json.dumps(value)))
        return value

    def job(self, owner, job_id):
        with self.connect() as db:
            row = db.execute('SELECT value FROM jobs WHERE id=? AND owner=?', (job_id, owner)).fetchone()
        return json.loads(row[0]) if row else None

    def jobs(self, owner=None, *, active=False):
        clauses, values = [], []
        if owner is not None:
            clauses, values = ['owner=?'], [owner]
        if active:
            clauses += ["json_extract(value, '$.status') NOT IN ('success','failed','cancelled')"]
        where = ' WHERE ' + ' AND '.join(clauses) if clauses else ''
        query = ('SELECT value FROM jobs' + where +
                 " ORDER BY json_extract(value, '$.created_at') DESC LIMIT 128")
        with self.connect() as db:
            rows = db.execute(query, values).fetchall()
        return [json.loads(row[0]) for row in rows]

    def save_asset(self, owner, asset):
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO assets VALUES (?,?,?)',
                       (asset['id'], owner, json.dumps(asset)))

    def asset(self, owner, asset_id):
        with self.connect() as db:
            row = db.execute('SELECT value FROM assets WHERE id=? AND owner=?', (asset_id, owner)).fetchone()
        return json.loads(row[0]) if row else None
