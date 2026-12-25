"""拾藏 V5 数据库 Schema 迁移与只读兼容工具。

设计原则：
- 原始收藏层（entries / sources / messages / media_files / media_sources / entry_media / evidence）完整保留，绝不破坏。
- 新增 4 张极简 V5 表作为单一事实源：notes、search_chunks、search_fts、llm_usage。
"""
from __future__ import annotations

import sqlite3
from contextlib import nullcontext

V5_MIN_READ_ONLY_VERSION = 9
V5_USER_VERSION = 11

V5_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS notes (
    entry_id TEXT PRIMARY KEY REFERENCES entries(id),
    title_zh TEXT NOT NULL DEFAULT '',
    content_type TEXT NOT NULL DEFAULT 'reference',
    summary TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '[]',
    entities TEXT NOT NULL DEFAULT '[]',
    markdown TEXT NOT NULL DEFAULT '',
    privacy TEXT NOT NULL DEFAULT 'normal',
    ai_visible INTEGER NOT NULL DEFAULT 1,
    ai_visible_manual INTEGER NOT NULL DEFAULT 0,
    model TEXT NOT NULL DEFAULT '',
    input_hash TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT 'pending',
    lease_token TEXT NOT NULL DEFAULT '',
    lease_until REAL NOT NULL DEFAULT 0,
    compile_origin TEXT NOT NULL DEFAULT '',
    attempts INTEGER NOT NULL DEFAULT 0,
    next_at REAL NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    list_cost REAL NOT NULL DEFAULT 0,
    created REAL NOT NULL DEFAULT 0,
    updated REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_notes_state_next ON notes(state, next_at);
CREATE INDEX IF NOT EXISTS idx_notes_type ON notes(content_type);
CREATE INDEX IF NOT EXISTS idx_notes_ai_visible ON notes(ai_visible, privacy);

CREATE TABLE IF NOT EXISTS search_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id TEXT NOT NULL REFERENCES entries(id),
    chunk_kind TEXT NOT NULL,
    ordinal INTEGER NOT NULL DEFAULT 0,
    start_sec REAL,
    heading TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embed_model TEXT NOT NULL DEFAULT '',
    embedding BLOB,
    updated REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_search_chunks_entry ON search_chunks(entry_id);
CREATE INDEX IF NOT EXISTS idx_search_chunks_hash ON search_chunks(content_hash);

CREATE VIRTUAL TABLE IF NOT EXISTS search_fts USING fts5(
    chunk_id UNINDEXED,
    entry_id UNINDEXED,
    chunk_kind UNINDEXED,
    tokens,
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    kind TEXT NOT NULL,
    entry_id TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    list_cost REAL NOT NULL DEFAULT 0,
    elapsed_s REAL NOT NULL DEFAULT 0,
    ok INTEGER NOT NULL DEFAULT 1,
    error TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_llm_usage_at ON llm_usage(at DESC);
"""

SCOUT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scout_topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    queries TEXT NOT NULL DEFAULT '[]',
    sources TEXT NOT NULL DEFAULT '["github","hn"]',
    weight REAL NOT NULL DEFAULT 1.0,
    enabled INTEGER NOT NULL DEFAULT 1,
    created REAL NOT NULL DEFAULT 0,
    updated REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS scout_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_key TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    title_zh TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL,
    canonical_url TEXT NOT NULL,
    discuss_url TEXT NOT NULL DEFAULT '',
    raw_summary TEXT NOT NULL DEFAULT '',
    meta_json TEXT NOT NULL DEFAULT '{}',
    topic_hits TEXT NOT NULL DEFAULT '[]',
    score REAL NOT NULL DEFAULT 0.0,
    max_kb_sim REAL NOT NULL DEFAULT 0.0,
    related_entry_id TEXT NOT NULL DEFAULT '',
    related_title TEXT NOT NULL DEFAULT '',
    reason_zh TEXT NOT NULL DEFAULT '',
    maturity TEXT NOT NULL DEFAULT '',
    caveat_zh TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL DEFAULT 'inbox',
    saved_entry_id TEXT NOT NULL DEFAULT '',
    batch_id TEXT NOT NULL DEFAULT '',
    discovered_at REAL NOT NULL DEFAULT 0,
    decided_at REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_scout_items_state_score ON scout_items(state, discovered_at DESC, score DESC);
CREATE INDEX IF NOT EXISTS idx_scout_items_canonical ON scout_items(canonical_url);
"""


def ensure_v5_schema(db: sqlite3.Connection) -> None:
    """幂等升级到 V5 Schema（user_version=11，向后只读兼容 V9/V10），不触碰任何原始收藏与媒体数据。"""
    current = db.execute("PRAGMA user_version").fetchone()[0]
    has_notes = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='notes'"
    ).fetchone()
    if current < V5_MIN_READ_ONLY_VERSION or not has_notes:
        db.executescript(V5_SCHEMA_SQL)
    if current < V5_USER_VERSION or not has_scout_tables(db):
        db.executescript(SCOUT_SCHEMA_SQL)
    # 旧版 V5/V10 库按列增量升级，保留只读打开旧库的能力。
    note_additions = {
        "lease_token": "TEXT NOT NULL DEFAULT ''",
        "lease_until": "REAL NOT NULL DEFAULT 0",
        "compile_origin": "TEXT NOT NULL DEFAULT ''",
        "ai_visible": "INTEGER NOT NULL DEFAULT 1",
        "ai_visible_manual": "INTEGER NOT NULL DEFAULT 0",
    }
    scout_additions = {
        "maturity": "TEXT NOT NULL DEFAULT ''",
        "caveat_zh": "TEXT NOT NULL DEFAULT ''",
    }
    columns = {row[1] for row in db.execute("PRAGMA table_info(notes)")}
    scout_cols = (
        {row[1] for row in db.execute("PRAGMA table_info(scout_items)")}
        if has_scout_tables(db)
        else set()
    )
    if (
        current >= V5_USER_VERSION
        and note_additions.keys() <= columns
        and (not scout_cols or scout_additions.keys() <= scout_cols)
        and has_scout_tables(db)
    ):
        return
    # 并发启动时在写锁内复核列名，只提交本函数自行开启的事务。
    with nullcontext() if db.in_transaction else db:
        if not db.in_transaction:
            db.execute("BEGIN IMMEDIATE")
        columns = {row[1] for row in db.execute("PRAGMA table_info(notes)")}
        added_ai_visible = "ai_visible" not in columns
        for name, definition in note_additions.items():
            if name not in columns:
                db.execute(f"ALTER TABLE notes ADD COLUMN {name} {definition}")
        if added_ai_visible:
            # 仅在首次新增 ai_visible 列时执行一次性存量按类型回填，绝不覆盖后续人工或 AI 判定。
            db.execute(
                """UPDATE notes
                   SET ai_visible = 0
                   WHERE ai_visible_manual = 0
                     AND (privacy = 'local_only' OR content_type IN ('opinion', 'news', 'demo'))"""
            )
        db.execute("CREATE INDEX IF NOT EXISTS idx_notes_ai_visible ON notes(ai_visible, privacy)")
        if has_scout_tables(db):
            scout_cols = {row[1] for row in db.execute("PRAGMA table_info(scout_items)")}
            for name, definition in scout_additions.items():
                if name not in scout_cols:
                    db.execute(f"ALTER TABLE scout_items ADD COLUMN {name} {definition}")
        if current < V5_USER_VERSION:
            db.execute(f"PRAGMA user_version={V5_USER_VERSION}")


def has_ai_visible_column(db: sqlite3.Connection) -> bool:
    """只读检查 notes 表是否已包含 ai_visible 列（兼容旧版 V9/V10 只读库）。"""
    cols = {row[1] for row in db.execute("PRAGMA table_info(notes)")}
    return "ai_visible" in cols


def has_scout_decision_columns(db: sqlite3.Connection) -> bool:
    """只读检查 scout_items 表是否已包含 maturity 与 caveat_zh 列。"""
    if not has_scout_tables(db):
        return False
    cols = {row[1] for row in db.execute("PRAGMA table_info(scout_items)")}
    return {"maturity", "caveat_zh"} <= cols


def has_scout_tables(db: sqlite3.Connection) -> bool:
    """只读检查拾藏雷达（Scout v1）物理隔离表是否已建立。"""
    names = {
        r[0]
        for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('scout_topics','scout_items')"
        )
    }
    return len(names) == 2


def has_v5_tables(db: sqlite3.Connection) -> bool:
    """只读检查数据库是否已完成 V5 表初始化。"""
    names = {
        r[0]
        for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('notes','search_chunks','search_fts','llm_usage')"
        )
    }
    return len(names) == 4


VISIBLE_ENTRY_SQL = "NOT EXISTS (SELECT 1 FROM meta _m WHERE _m.key IN ('alias:'||e.id, 'hidden:'||e.id))"


def is_entry_hidden_or_alias(db: sqlite3.Connection, entry_id: str) -> tuple[str | None, str | None]:
    """检查指定收藏是否已被标记为 hidden 或 alias，命中则返回 (类型, 值)。"""
    row = db.execute(
        "SELECT key, value FROM meta WHERE key IN ('hidden:'||?, 'alias:'||?) ORDER BY key LIMIT 1",
        (entry_id, entry_id),
    ).fetchone()
    if not row:
        return None, None
    key = str(row[0])
    if key.startswith("hidden:"):
        return "hidden", str(row[1])
    if key.startswith("alias:"):
        return "alias", str(row[1])
    return None, None


def resolve_entry_alias(db: sqlite3.Connection, entry_id: str) -> str:
    """若收藏存在 alias 重定向，沿链路解析到规范收藏 ID（最多跟随 4 层防环）。"""
    current = str(entry_id)
    seen = {current}
    for _ in range(4):
        row = db.execute("SELECT value FROM meta WHERE key=?", ("alias:" + current,)).fetchone()
        if not row or not row[0]:
            break
        nxt = str(row[0])
        if nxt in seen:
            break
        seen.add(nxt)
        current = nxt
    return current
