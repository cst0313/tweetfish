"""SQLite state. Everything the bot must not lose goes through here, and each game step is one transaction."""
import json, sqlite3, time

SCHEMA = """
CREATE TABLE IF NOT EXISTS games(root TEXT PRIMARY KEY, start_fen TEXT, moves TEXT DEFAULT '', status TEXT DEFAULT 'live', result TEXT, reason TEXT,
  human TEXT DEFAULT 'w', window_ends REAL, since TEXT, last_post TEXT, created REAL);
CREATE TABLE IF NOT EXISTS votes(root TEXT, ply INT, author TEXT, name TEXT, post TEXT, move TEXT, at REAL, PRIMARY KEY(root, ply, author));
CREATE TABLE IF NOT EXISTS replies(post TEXT PRIMARY KEY, root TEXT, ply INT, author TEXT, name TEXT, text TEXT, verdict TEXT, at REAL);
CREATE TABLE IF NOT EXISTS positions(id INTEGER PRIMARY KEY, root TEXT, ply INT, fen TEXT, played TEXT, by TEXT, legal INT, votes TEXT,
  depth INT, score INT, ms INT, source_sha TEXT, source_chars INT, at REAL);
CREATE TABLE IF NOT EXISTS outbox(id INTEGER PRIMARY KEY, root TEXT, key TEXT UNIQUE, text TEXT, png BLOB, media TEXT, post TEXT, tries INT DEFAULT 0, not_before REAL DEFAULT 0, error TEXT);
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
"""

class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(path); self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL"); self.db.executescript(SCHEMA)
    def one(self, sql, *a): return self.db.execute(sql, a).fetchone()
    def all(self, sql, *a): return self.db.execute(sql, a).fetchall()
    def run(self, sql, *a): return self.db.execute(sql, a)
    def get(self, k, d=None): r = self.one("SELECT v FROM kv WHERE k=?", k); return json.loads(r["v"]) if r else d
    def put(self, k, v): self.run("INSERT INTO kv VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", k, json.dumps(v))
    def log(self, root, board, move, by, legal, votes=None, info=None, eng=None, at=None):
        """One row per position: what was on the board, what was played from it, and by whom."""
        i = info or {}
        self.run("INSERT INTO positions(root,ply,fen,played,by,legal,votes,depth,score,ms,source_sha,source_chars,at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                 root, board.ply(), board.fen(), move, by, int(legal), json.dumps(votes) if votes else None, i.get("depth"), i.get("score"),
                 eng.ms if eng else None, eng.sha if eng else None, eng.chars if eng else None, at or time.time())
