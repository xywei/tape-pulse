-- TapePulse D1 schema (Cloudflare Workers Free Plan)

CREATE TABLE IF NOT EXISTS headlines (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  url TEXT UNIQUE NOT NULL,
  title TEXT NOT NULL,
  source TEXT,
  published_at TEXT,
  fetched_at TEXT NOT NULL,
  label TEXT,
  score INTEGER,
  p_pos REAL,
  p_neg REAL,
  p_neu REAL,
  tokens INTEGER,
  pruned_to INTEGER,
  status TEXT NOT NULL DEFAULT 'pending'
);

CREATE INDEX IF NOT EXISTS idx_headlines_status_fetched
  ON headlines (status, fetched_at DESC);

CREATE INDEX IF NOT EXISTS idx_headlines_fetched
  ON headlines (fetched_at DESC);

CREATE TABLE IF NOT EXISTS cron_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
