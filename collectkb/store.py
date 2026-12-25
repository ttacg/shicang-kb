from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import re
import sqlite3
import time
import uuid
from pathlib import Path

from .extract import classify, message_links, post_url
from .search import excerpt, indexed, query_terms, rank_documents
from .multistore import MultimediaStore, SCHEMA_3
from .v5_schema import V5_MIN_READ_ONLY_VERSION, V5_USER_VERSION, VISIBLE_ENTRY_SQL, ensure_v5_schema, is_entry_hidden_or_alias

MAX_BODY_ATTEMPTS = 5

# A healthy collector polls every 15 s; a few missed polls mean the page is up but
# Telegram is no longer being reached, which must be visible rather than looking fine.
SYNC_STALE_SECONDS = 120


def encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def telegram_content_digest(raw) -> str:
    """Compare archival content independently of expiring download references."""
    def without_references(value):
        if isinstance(value, dict):
            return {k: without_references(v) for k, v in value.items() if k != 'file_reference'}
        if isinstance(value, list):
            return [without_references(v) for v in value]
        return value

    content = without_references({k: v for k, v in raw.items() if k not in ('views', 'forwards', 'reactions')})
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def project_identity(item):
    """Compare a body list item ("Name：purpose") with a card item ("Name") for the same project."""
    name = str(item.get('name') or '')
    for separator in ('：', ':'):
        name = name.split(separator)[0]
    return (str(item.get('url') or '').lower().rstrip('/'), name.strip().casefold())


def project_name_key(item):
    """Name-only key: the body index and the card index can disagree on the URL."""
    name = str((item or {}).get('name') or '')
    for separator in ('：', ':'):
        name = name.split(separator)[0]
    return re.sub(r'\s+', '', name).casefold()


def slim_project(project, limit=200):
    """One matched project as a candidate view; fields stay, payload is bounded."""
    if not isinstance(project, dict):
        return project
    item = dict(project)
    for key in ('summary', 'description', 'text'):
        if isinstance(item.get(key), str):
            item[key] = item[key][:limit]
    for key in ('features', 'use_cases'):
        if isinstance(item.get(key), list):
            item[key] = item[key][:2]
    if isinstance(item.get('refs'), list):
        item['refs'] = [{**ref, 'quote': str(ref.get('quote') or '')[:120]}
                        for ref in item['refs'][:2] if isinstance(ref, dict)]
    if isinstance(item.get('evidence'), str):
        item['evidence'] = item['evidence'][:160]
    return item


def dedupe_project_results(results, limit, offset=0):
    """One row per project, not per source index.

    The same project is indexed from the post body and from the card; body names carry a
    "Name：purpose" suffix. Rows with the same entry and name are merged unless both sides
    name a different explicit address (then they are genuinely different projects).
    """
    ordered, by_key = [], {}
    for result in results:
        project = (result.get('matched_projects') or [None])[0]
        name = project_name_key(project)
        key = (result['id'], name or f"#{len(ordered)}")
        url = str((project or {}).get('url') or '').rstrip('/').casefold()
        previous = by_key.get(key)
        if previous is None:
            by_key[key] = (result, url)
            ordered.append(result)
            continue
        prev_result, prev_url = previous
        if prev_url and url and prev_url != url:
            # Same display name, two explicit addresses: keep both.
            ordered.append(result)
            continue
        if result['score'] > prev_result['score']:
            ordered[ordered.index(prev_result)] = result
            by_key[key] = (result, url)
    page = ordered[offset:offset + limit]
    more = len(ordered) > offset + len(page)
    for row in page:
        row['more_results'] = more
    return page


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS entries(
 id TEXT PRIMARY KEY,url TEXT NOT NULL,title TEXT NOT NULL DEFAULT '',
 state TEXT NOT NULL DEFAULT 'pending',content TEXT,created REAL NOT NULL,
 updated REAL NOT NULL,last_error TEXT,last_success REAL,index_dirty INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS jobs(
 entry_id TEXT PRIMARY KEY REFERENCES entries(id),state TEXT NOT NULL DEFAULT 'pending',
 attempts INTEGER NOT NULL DEFAULT 0,next_at REAL NOT NULL DEFAULT 0,
 lease_until REAL NOT NULL DEFAULT 0,last_error TEXT);
CREATE TABLE IF NOT EXISTS updates(
 update_id INTEGER PRIMARY KEY,chat_id TEXT,message_id INTEGER,received REAL NOT NULL,raw TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages(
 chat_id TEXT NOT NULL,message_id INTEGER NOT NULL,update_id INTEGER NOT NULL,
 text TEXT NOT NULL,raw TEXT NOT NULL,source_url TEXT,PRIMARY KEY(chat_id,message_id));
CREATE TABLE IF NOT EXISTS sources(
 entry_id TEXT NOT NULL REFERENCES entries(id),source_key TEXT NOT NULL,
 kind TEXT NOT NULL,chat_id TEXT,message_id INTEGER,url TEXT,active INTEGER NOT NULL DEFAULT 1,
 created REAL NOT NULL,PRIMARY KEY(entry_id,source_key));
CREATE TABLE IF NOT EXISTS attempts(
 id INTEGER PRIMARY KEY,entry_id TEXT NOT NULL REFERENCES entries(id),fetched REAL NOT NULL,
 endpoint TEXT NOT NULL,http_status INTEGER,error TEXT,payload TEXT);
CREATE TABLE IF NOT EXISTS labels(
 entry_id TEXT NOT NULL REFERENCES entries(id),kind TEXT NOT NULL,name TEXT NOT NULL,
 PRIMARY KEY(entry_id,kind,name));
CREATE INDEX IF NOT EXISTS labels_filter ON labels(kind,name,entry_id);
CREATE INDEX IF NOT EXISTS jobs_due ON jobs(state,next_at);
CREATE INDEX IF NOT EXISTS sources_message ON sources(chat_id,message_id);
CREATE INDEX IF NOT EXISTS attempts_entry ON attempts(entry_id,id);
CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(
 entry_id UNINDEXED,kind UNINDEXED,project_index UNINDEXED,title,body,tags,
 tokenize='unicode61 remove_diacritics 2');
"""

MIGRATION_2 = """
CREATE TABLE IF NOT EXISTS message_versions(
 chat_id TEXT NOT NULL,message_id INTEGER NOT NULL,digest TEXT NOT NULL,
 transport TEXT NOT NULL,received REAL NOT NULL,raw TEXT NOT NULL,
 PRIMARY KEY(chat_id,message_id,digest));
CREATE TABLE IF NOT EXISTS message_ingestion(
 chat_id TEXT NOT NULL,message_id INTEGER NOT NULL,raw_saved REAL NOT NULL,
 links_identified INTEGER NOT NULL,PRIMARY KEY(chat_id,message_id));
CREATE TABLE IF NOT EXISTS sync_channels(
 chat_id TEXT PRIMARY KEY,user_id TEXT NOT NULL,history_cursor INTEGER NOT NULL DEFAULT 0,
 reconcile_cursor INTEGER NOT NULL DEFAULT 0,reconciling INTEGER NOT NULL DEFAULT 0,
 last_success REAL,last_error TEXT);
"""


@contextlib.contextmanager
def read_only_sqlite_target(path):
    uri = path.as_uri() + '?mode=ro'
    if os.name != 'nt':
        yield uri
        return

    # On Windows, a cold WAL-mode read otherwise creates persistent sidecar files.
    # Deny writers and deletion while reading a checkpointed file without a WAL.
    import ctypes
    from ctypes import wintypes
    wal, shm = (Path(str(path) + suffix) for suffix in ('-wal', '-shm'))
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    open_file = kernel.CreateFileW
    open_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                          wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    open_file.restype = wintypes.HANDLE
    close_handle = kernel.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    invalid = ctypes.c_void_p(-1).value
    for _ in range(10):
        if wal.is_file() and shm.is_file():
            yield uri
            return
        handle = open_file(str(path), 0x80000000, 1, None, 3, 0x80, None)
        if handle == invalid:
            error = ctypes.get_last_error()
            if error not in (32, 33):
                raise ctypes.WinError(error)
        else:
            try:
                if not wal.exists() and not Path(str(path) + '-journal').exists():
                    yield uri + '&immutable=1'
                    return
            finally:
                close_handle(handle)
        time.sleep(0.05)
    raise sqlite3.OperationalError('资料库正在切换或需要恢复，请稍后重试或启动拾藏后台')


class Store(MultimediaStore):
    read_only = False

    @classmethod
    def open_read_only(cls, path: Path):
        """Use the committed archive without running the writable constructor."""
        store = cls.__new__(cls)
        store.path = Path(path).resolve()
        store.read_only = True
        return store

    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > V5_USER_VERSION:
                raise RuntimeError("Database is newer than this app; refusing to downgrade")
            if version in (1, 2):
                # SQLite backup includes committed WAL pages; never overwrite an existing backup.
                destination = self.path.parent / (("pre-v2-" if version == 1 else "pre-v3-") + str(time.time_ns()) + ".sqlite3")
                with contextlib.closing(sqlite3.connect(destination)) as target:
                    db.backup(target)
                    if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                        raise RuntimeError("迁移前备份校验失败，未迁移")
            db.executescript(SCHEMA)
            if version < 2:
                # One transaction: a failed migration can safely be retried.
                db.executescript("BEGIN IMMEDIATE;" + MIGRATION_2)
                for row in db.execute("SELECT chat_id,message_id,raw FROM messages").fetchall():
                    digest = hashlib.sha256(row["raw"].encode()).hexdigest()
                    db.execute("INSERT OR IGNORE INTO message_versions VALUES (?,?,?,?,?,?)",
                               (row["chat_id"], row["message_id"], digest, "legacy", time.time(), row["raw"]))
                    db.execute("INSERT OR IGNORE INTO message_ingestion VALUES (?,?,?,?)",
                               (row["chat_id"], row["message_id"], time.time(), len(message_links(json.loads(row["raw"])))))
                db.execute("PRAGMA user_version=2")
            db.commit()
            if version < 3:
                try:
                    db.executescript("BEGIN IMMEDIATE;" + SCHEMA_3)
                    db.execute("PRAGMA user_version=3")
                    db.commit()
                except Exception:
                    db.rollback()
                    raise
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE INDEX IF NOT EXISTS message_versions_latest '
                       'ON message_versions(chat_id,message_id,transport,received DESC)')
            db.execute('CREATE TABLE IF NOT EXISTS telegram_message_content('
                       'chat_id TEXT NOT NULL,message_id INTEGER NOT NULL,digest TEXT NOT NULL,observed REAL NOT NULL,'
                       'PRIMARY KEY(chat_id,message_id))')
            evidence_columns = {r[1] for r in db.execute('PRAGMA table_info(evidence)')}
            if 'run_token' not in evidence_columns:
                db.execute("ALTER TABLE evidence ADD COLUMN run_token TEXT NOT NULL DEFAULT ''")
                db.execute("ALTER TABLE evidence ADD COLUMN active INTEGER NOT NULL DEFAULT 1")
                db.execute("CREATE INDEX IF NOT EXISTS evidence_active ON evidence(sha256,stage,active)")
                db.execute("INSERT OR REPLACE INTO meta VALUES ('evidence_runs_v1','1')")
            db.execute('CREATE TABLE IF NOT EXISTS evidence_runs('
                       'sha256 TEXT NOT NULL,stage TEXT NOT NULL,token TEXT NOT NULL,'
                       'started REAL NOT NULL,committed REAL,PRIMARY KEY(sha256,stage,token))')
            db.execute('COMMIT')
            db.execute('BEGIN IMMEDIATE')
            task_columns = {r[1] for r in db.execute('PRAGMA table_info(media_tasks)')}
            for column, ddl in (
                    ('input_key', "TEXT NOT NULL DEFAULT ''"),
                    ('lease_token', "TEXT NOT NULL DEFAULT ''"),
                    ('first_at', 'REAL NOT NULL DEFAULT 0'),
                    ('done_at', 'REAL'),
                    ('state_reason', 'TEXT'),
                    ('input_requeues', 'INTEGER NOT NULL DEFAULT 0')):
                if column not in task_columns:
                    db.execute(f'ALTER TABLE media_tasks ADD COLUMN {column} {ddl}')
            if 'first_at' not in task_columns:
                db.execute('UPDATE media_tasks SET first_at=updated WHERE first_at IS NULL OR first_at=0')
            card_columns = {r[1] for r in db.execute('PRAGMA table_info(knowledge_cards)')}
            if 'created' not in card_columns:
                db.execute("ALTER TABLE knowledge_cards ADD COLUMN created REAL NOT NULL DEFAULT 0")
                db.execute('UPDATE knowledge_cards SET created=updated WHERE created IS NULL OR created=0')
            db.execute('CREATE TABLE IF NOT EXISTS media_task_events('
                       'id INTEGER PRIMARY KEY,task_id INTEGER,stage TEXT NOT NULL,object_key TEXT NOT NULL,entry_id TEXT,'
                       'event TEXT NOT NULL,seconds REAL,detail TEXT,at REAL NOT NULL)')
            db.execute('CREATE INDEX IF NOT EXISTS media_task_events_at ON media_task_events(at)')
            db.execute('CREATE INDEX IF NOT EXISTS media_tasks_entry ON media_tasks(entry_id,state)')
            db.execute('CREATE INDEX IF NOT EXISTS media_tasks_first ON media_tasks(state,first_at)')
            if version < 4:
                db.execute('PRAGMA user_version=4')
            db.execute('COMMIT')
            # V5: 增量建立 notes / search_chunks / search_fts / llm_usage 表（不破坏任何原始表）
            ensure_v5_schema(db)
            dirty = [r[0] for r in db.execute("SELECT id FROM entries WHERE index_dirty=1")]
        for pid in dirty:
            self.reindex(pid)

    def refresh_knowledge_index(self, db):
        """Small additive index migration; preserves corpus, translations and legacy row IDs."""
        for row in db.execute('SELECT e.id,k.content,a.notes FROM entries e LEFT JOIN knowledge_cards k ON k.entry_id=e.id LEFT JOIN annotations a ON a.entry_id=e.id WHERE k.content IS NOT NULL OR a.notes IS NOT NULL').fetchall():
            card = json.loads(row['content']) if row['content'] else {}
            projects = '\n'.join(f"{p.get('name','')} {p.get('summary','')} {' '.join(p.get('features') or [])} {' '.join(p.get('use_cases') or [])} {p.get('stars','')}"
                                 for p in card.get('projects') or [])
            methods = '\n'.join(f"{m.get('name','')} {m.get('text','')} {' '.join(m.get('steps') or [])} {' '.join(m.get('tools') or [])}"
                                for m in card.get('methods') or [])
            claims = '\n'.join(f"{c.get('name','')} {c.get('text','')}" for c in card.get('claims') or [])
            text = '\n'.join([card.get('summary',''), '\n'.join(p.get('text','') for p in card.get('model_steps',[])),
                              projects, methods, claims, row['notes'] or ''])
            labels = ' '.join(r[0] for r in db.execute('SELECT name FROM labels WHERE entry_id=?',(row['id'],)))
            db.execute("DELETE FROM docs WHERE entry_id=? AND kind IN ('knowledge','knowledge_project')",(row['id'],))
            db.execute("INSERT INTO docs VALUES (?,'knowledge',-1,'',?,?)",(row['id'],indexed(text),indexed(labels)))
            for i, project in enumerate(card.get('projects') or []):
                if not project.get('name'):
                    continue
                body = '\n'.join([project.get('summary') or '', ' '.join(project.get('features') or []),
                                  ' '.join(project.get('use_cases') or []), project.get('stars') or '',
                                  project.get('url') or ''])
                db.execute("INSERT INTO docs VALUES (?,'knowledge_project',?,?,?,?)",
                           (row['id'], i, indexed(project['name']), indexed(body), indexed(labels)))
        db.execute("INSERT OR REPLACE INTO meta VALUES ('knowledge_search_index_v2','1')")

    @contextlib.contextmanager
    def connect(self):
        target = read_only_sqlite_target(self.path) if self.read_only else contextlib.nullcontext(self.path)
        with target as name, contextlib.closing(sqlite3.connect(name, uri=self.read_only, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            if self.read_only:
                db.execute("PRAGMA query_only=ON")
                if db.execute("PRAGMA user_version").fetchone()[0] < V5_MIN_READ_ONLY_VERSION:
                    raise RuntimeError('只读资料库尚未升级到 V5，请先启动拾藏后台完成迁移')
                from .v5_schema import has_v5_tables
                if not has_v5_tables(db):
                    raise RuntimeError('拾藏 V5 索引表尚未建立，请先启动拾藏后台完成迁移')
            else:
                db.execute("PRAGMA synchronous=FULL")
            with db:
                yield db

    def meta(self, key: str, default=None):
        with self.connect() as db:
            row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return row[0] if row else default

    def set_meta(self, key: str, value: str):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(value)))

    def record_worker_health(self, name, error=None):
        now = time.time()
        key = 'worker_health:' + name
        with self.connect() as db:
            row = db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
            status = json.loads(row[0]) if row else {}
            field = 'last_error_at' if error else 'last_ok_at'
            if error == status.get('current_error') and now - status.get(field, 0) < 30:
                return
            status.update({field: now, 'current_error': error})
            if error:
                status['last_error'] = error
            db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (key, encode(status)))

    def _enqueue(self, db, pid: str, url: str, refresh: bool = False):
        now = time.time()
        db.execute("INSERT OR IGNORE INTO entries(id,url,created,updated) VALUES (?,?,?,?)", (pid, url, now, now))
        db.execute("INSERT OR IGNORE INTO jobs(entry_id) VALUES (?)", (pid,))
        if refresh:
            db.execute("UPDATE jobs SET state='pending',next_at=0 WHERE entry_id=? AND state!='running'", (pid,))

    def add(self, url: str, refresh: bool = False, source: str = "manual") -> str:
        result = post_url(url)
        if not result:
            raise ValueError("Expected a public X/Twitter status URL")
        pid, canonical = result
        with self.connect() as db:
            self._enqueue(db, pid, canonical, refresh)
            db.execute("INSERT OR IGNORE INTO sources(entry_id,source_key,kind,url,created) VALUES (?,?,?,?,?)",
                       (pid, source, source, url, time.time()))
        return pid

    @staticmethod
    def _find_existing_link_id(db, raw_url: str, canonical: str) -> str | None:
        """优先精确命中规范化/原始哈希 ID，未命中时再轻量匹配历史 `link:` 记录以避免重复建条。"""
        from .web_fetch import canonicalize_url

        for candidate in dict.fromkeys([canonical, raw_url]):
            pid = "link:" + hashlib.sha256(candidate.encode()).hexdigest()[:24]
            if db.execute("SELECT 1 FROM entries WHERE id=?", (pid,)).fetchone():
                return pid
        for row in db.execute("SELECT id, url FROM entries WHERE id LIKE 'link:%'"):
            try:
                if canonicalize_url(row["url"]) == canonical:
                    return str(row["id"])
            except ValueError:
                continue
        return None

    @staticmethod
    def _merge_annotation(db, pid: str, note: str) -> None:
        """合并用户收录附注，绝不用空字符串覆盖已有备注。"""
        text = (note or "").strip()
        if not text:
            return
        if len(text) > 100000:
            raise ValueError("备注过长")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='annotations'").fetchone():
            return
        now = time.time()
        row = db.execute("SELECT notes FROM annotations WHERE entry_id=?", (pid,)).fetchone()
        existing = (row[0] or "").strip() if row else ""
        if existing and text in existing:
            return
        merged = f"{existing}\n\n{text}".strip() if existing else text
        db.execute(
            """INSERT INTO annotations(entry_id, notes, categories, tags, updated)
               VALUES (?, ?, NULL, NULL, ?)
               ON CONFLICT(entry_id) DO UPDATE SET notes=excluded.notes, updated=excluded.updated""",
            (pid, merged[:100000], now),
        )

    @staticmethod
    def _apply_initial_privacy(db, pid: str, privacy: str) -> None:
        if privacy != "local_only":
            return
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='notes'").fetchone():
            return
        now = time.time()
        db.execute(
            """INSERT INTO notes(entry_id, privacy, state, created, updated)
               VALUES (?, 'local_only', 'pending', ?, ?)
               ON CONFLICT(entry_id) DO UPDATE SET privacy='local_only', updated=excluded.updated""",
            (pid, now, now),
        )

    @classmethod
    def _add_url(
        cls,
        db,
        url: str,
        *,
        note: str = "",
        title: str = "",
        source: str = "manual",
        source_key: str | None = None,
        refresh: bool = False,
        privacy: str = "normal",
    ) -> tuple[str, str, bool]:
        """在调用方已有写事务内统一入库 URL（X / 抖音 / GitHub / 通用网页）。

        返回 `(entry_id, kind, created)`，不在内部二次开启数据库连接。
        """
        from .web_fetch import canonicalize_url, is_douyin_url, parse_github_repo

        raw_url = (url or "").strip()
        if not raw_url:
            raise ValueError("请输入有效链接")
        if privacy not in ("normal", "local_only"):
            raise ValueError("privacy 必须为 normal 或 local_only")
        now = time.time()
        x_match = post_url(raw_url)
        if x_match:
            pid, canonical = x_match
            created = db.execute("SELECT 1 FROM entries WHERE id=?", (pid,)).fetchone() is None
            db.execute("INSERT OR IGNORE INTO entries(id,url,title,state,created,updated) VALUES (?,?,?,'pending',?,?)",
                       (pid, canonical, (title or "").strip()[:180], now, now))
            db.execute("INSERT OR IGNORE INTO jobs(entry_id,state,next_at) VALUES (?,'pending',-1)", (pid,))
            if refresh:
                db.execute("UPDATE jobs SET state='pending',attempts=0,next_at=-1 WHERE entry_id=? AND state!='running'", (pid,))
            kind = "x"
        else:
            canonical = canonicalize_url(raw_url)
            existing_pid = cls._find_existing_link_id(db, raw_url, canonical)
            created = existing_pid is None
            pid = existing_pid or ("link:" + hashlib.sha256(canonical.encode()).hexdigest()[:24])
            if is_douyin_url(canonical):
                if created:
                    cls.create_local(db, pid, canonical, (note or title or canonical).strip(), source_key or source)
                    cls.attach_source(db, pid, "url:" + canonical, dict(transport="external", url=canonical))
                kind = "douyin"
            else:
                kind = "github" if parse_github_repo(canonical) else "external"
                if created:
                    init_title = (title or "").strip()[:180] or canonical
                    db.execute(
                        "INSERT INTO entries(id,url,title,state,content,created,updated) VALUES (?,?,?,'pending',NULL,?,?)",
                        (pid, canonical, init_title, now, now),
                    )
                    db.execute(
                        "INSERT OR IGNORE INTO jobs(entry_id,state,next_at) VALUES (?,'pending',-1)",
                        (pid,),
                    )
                elif refresh:
                    db.execute(
                        "INSERT OR IGNORE INTO jobs(entry_id,state,next_at) VALUES (?,'pending',-1)",
                        (pid,),
                    )
                    db.execute(
                        "UPDATE jobs SET state='pending',attempts=0,next_at=-1,last_error=NULL WHERE entry_id=? AND state!='running'",
                        (pid,),
                    )

        skey = source_key or f"{source}:{pid}"
        db.execute(
            """INSERT INTO sources(entry_id,source_key,kind,url,active,created)
               VALUES (?,?,?,?,1,?)
               ON CONFLICT(entry_id,source_key) DO UPDATE SET active=1,url=excluded.url""",
            (pid, skey, source, raw_url, now),
        )
        cls._merge_annotation(db, pid, note)
        cls._apply_initial_privacy(db, pid, privacy)
        if not created and (note or "").strip():
            db.execute("UPDATE entries SET index_dirty=1, updated=? WHERE id=?", (now, pid))
        return pid, kind, created

    def add_url(
        self,
        url: str,
        *,
        note: str = "",
        title: str = "",
        source: str = "manual",
        refresh: bool = False,
        privacy: str = "normal",
    ) -> str:
        """统一对外 URL 入库入口（X / 抖音 / GitHub / 通用网页）。"""
        with self.connect() as db:
            pid, _kind, _created = self._add_url(
                db, url, note=note, title=title, source=source, refresh=refresh, privacy=privacy
            )
            state_row = db.execute("SELECT state FROM entries WHERE id=?", (pid,)).fetchone()
            should_reindex = bool(state_row and state_row[0] == "ready")
            if should_reindex and (note or "").strip():
                self._queue_card_if_needed(db, pid, reason="annotate")
        if should_reindex:
            self.reindex(pid)
        return pid

    @classmethod
    def _add_note(
        cls,
        db,
        title: str,
        text: str,
        *,
        tags: list[str] | None = None,
        source: str = "manual",
        privacy: str = "normal",
    ) -> str:
        """在调用方事务内写入一条用户主动保存的纯文本笔记（`note:<uuid>`）。"""
        body = (text or "").strip()
        if not body:
            raise ValueError("笔记内容不能为空")
        if len(body) > 100000:
            raise ValueError("笔记内容过长（最多 100,000 字符）")
        if privacy not in ("normal", "local_only"):
            raise ValueError("privacy 必须为 normal 或 local_only")
        now = time.time()
        pid = "note:" + uuid.uuid4().hex[:20]
        clean_title = (title or "").strip()[:180] or body.splitlines()[0][:80]
        cats, auto_tags = classify(f"{clean_title}\n{body}")
        merged_tags = list(dict.fromkeys([str(t).strip() for t in (tags or []) if str(t).strip()] + auto_tags))[:12]
        content = {
            "id": pid,
            "url": "",
            "title": clean_title,
            "text": body,
            "summary": body[:400],
            "categories": cats,
            "tags": merged_tags,
            "projects": [],
            "posts": [],
            "warnings": [],
            "completeness": "original_saved",
            "provider": "ManualNote",
        }
        db.execute(
            "INSERT INTO entries(id,url,title,state,content,created,updated) VALUES (?,'',?,'ready',?,?,?)",
            (pid, clean_title, encode(content), now, now),
        )
        db.execute(
            "INSERT INTO sources(entry_id,source_key,kind,url,active,created) VALUES (?,?,?, '',1,?)",
            (pid, f"{source}:{pid}", source, now),
        )
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='notes'").fetchone():
            db.execute(
                """INSERT INTO notes(entry_id, privacy, state, attempts, next_at, last_error, created, updated)
                   VALUES (?, ?, 'pending', 0, -1, '', ?, ?)""",
                (pid, privacy, now, now),
            )
        return pid

    def add_note(
        self,
        title: str,
        text: str,
        *,
        tags: list[str] | None = None,
        source: str = "manual",
        privacy: str = "normal",
    ) -> str:
        """对外纯文本笔记入库入口，保存后立即可搜并排入 V5 整理队列。"""
        with self.connect() as db:
            pid = self._add_note(db, title, text, tags=tags, source=source, privacy=privacy)
        self.reindex(pid)
        return pid

    def ingest_update(self, update: dict, channel_id: str) -> list[str]:
        message = update.get("channel_post") or update.get("edited_channel_post")
        uid = int(update["update_id"])
        chat = (message or {}).get("chat") or {}
        accepted = str(chat.get("id")) == str(channel_id) or (
            str(channel_id).startswith("@") and ("@" + str(chat.get("username", ""))).casefold() == str(channel_id).casefold())
        affected = []
        with self.connect() as db:
            # All message data, deduplication, queue writes and offset commit atomically.
            exists = db.execute("SELECT 1 FROM updates WHERE update_id=?", (uid,)).fetchone()
            if not exists and message and accepted:
                chat_id, mid = str(chat["id"]), int(message["message_id"])
                db.execute("INSERT INTO updates VALUES (?,?,?,?,?)", (uid, chat_id, mid, time.time(), encode(update)))
                old = db.execute("SELECT raw FROM messages WHERE chat_id=? AND message_id=?", (chat_id, mid)).fetchone()
                previous = json.loads(old[0]) if old else {}
                # Telegram may randomize update IDs after a week of inactivity. Compare message revisions,
                # not numerical update IDs, so a later edit with a smaller ID still applies.
                revision = message.get("edit_date") or message.get("date") or 0
                old_revision = previous.get("edit_date") or previous.get("date") or 0
                if not old or revision >= old_revision:
                    username = chat.get("username")
                    source_url = f"https://t.me/{username}/{mid}" if username else f"https://t.me/c/{chat_id.removeprefix('-100')}/{mid}"
                    db.execute("INSERT OR REPLACE INTO messages VALUES (?,?,?,?,?,?)", (
                        chat_id, mid, uid, (message.get("text") or "") + "\n" + (message.get("caption") or ""), encode(message), source_url))
                    affected = [r[0] for r in db.execute("SELECT entry_id FROM sources WHERE chat_id=? AND message_id=?", (chat_id, mid))]
                    db.execute("UPDATE sources SET active=0 WHERE chat_id=? AND message_id=?", (chat_id, mid))
                    for pid, canonical in message_links(message).items():
                        self._enqueue(db, pid, canonical)
                        db.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,1,?) ON CONFLICT(entry_id,source_key) DO UPDATE SET active=1,url=excluded.url",
                                   (pid, f"tg:{chat_id}:{mid}", "telegram", chat_id, mid, source_url, time.time()))
                        affected.append(pid)
                    affected.extend(self.discover_message(db, message))
                    db.executemany("UPDATE entries SET index_dirty=1 WHERE id=?", ((pid,) for pid in set(affected)))
            # Telegram confirms receipt on the NEXT getUpdates(offset=...). No network fetching before this commit.
            db.execute("INSERT OR REPLACE INTO meta VALUES ('telegram_offset',?)", (str(uid + 1),))
        for pid in set(affected):
            self.reindex(pid)
        return list(set(affected))

    def bind_channel(self, chat_id: str, user_id: str):
        with self.connect() as db:
            row = db.execute("SELECT user_id FROM sync_channels WHERE chat_id=?", (chat_id,)).fetchone()
            if row and row[0] != user_id:
                raise RuntimeError("该频道同步记录属于另一账号，请使用原账号或独立数据目录")
            db.execute("INSERT OR IGNORE INTO sync_channels(chat_id,user_id) VALUES (?,?)", (chat_id, user_id))

    def sync_state(self, chat_id: str) -> dict:
        with self.connect() as db:
            return dict(db.execute("SELECT * FROM sync_channels WHERE chat_id=?", (chat_id,)).fetchone())

    def begin_reconcile(self, chat_id: str):
        with self.connect() as db:
            db.execute("UPDATE sync_channels SET reconcile_cursor=0,reconciling=1 WHERE chat_id=? AND reconciling=0", (chat_id,))

    def complete_sync(self, chat_id: str, reconcile: bool, metrics=None):
        with self.connect() as db:
            now = time.time()
            db.execute("UPDATE sync_channels SET last_success=?,last_error=NULL,reconciling=CASE WHEN ? THEN 0 ELSE reconciling END WHERE chat_id=?",
                       (now, reconcile, chat_id))
            if reconcile and metrics is not None:
                row = db.execute("SELECT value FROM meta WHERE key='reconcile_recent'").fetchone()
                recent = json.loads(row[0]) if row else []
                recent = (recent + [{**metrics, 'finished_at': now}])[-8:]
                db.execute("INSERT OR REPLACE INTO meta VALUES ('reconcile_recent',?)", (encode(recent),))

    def ingest_history(self, message: dict, raw: dict, chat_id: str, reconcile: bool = False) -> dict:
        """MTProto has no Bot update_id. Only ordered history calls may move this cursor."""
        chat_id, mid = str(chat_id), int(message["message_id"])
        if str(message["chat"]["id"]) != chat_id:
            raise ValueError("History message belongs to another channel")
        snapshot = encode(raw)
        digest = hashlib.sha256(snapshot.encode()).hexdigest()
        content_digest = telegram_content_digest(raw)
        affected = set()
        added = duplicates = 0
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM sync_channels WHERE chat_id=?", (chat_id,)).fetchone():
                raise RuntimeError("频道未绑定，不能推进同步进度")
            fingerprint = db.execute('SELECT digest,observed FROM telegram_message_content WHERE chat_id=? AND message_id=?',
                                     (chat_id, mid)).fetchone()
            latest = db.execute("SELECT digest,raw,received FROM message_versions "
                                "WHERE chat_id=? AND message_id=? AND transport='mtproto' "
                                "ORDER BY received DESC LIMIT 1", (chat_id, mid)).fetchone()
            fingerprint_current = fingerprint and (not latest or fingerprint['observed'] >= latest['received'])
            if fingerprint_current:
                previous_digest = fingerprint['digest']
            elif latest:
                # Seed from existing history and account for writes by an older app after rollback.
                previous_digest = content_digest if latest['digest'] == digest else telegram_content_digest(json.loads(latest['raw']))
            else:
                previous_digest = None
            version_changed = previous_digest != content_digest
            if version_changed or not fingerprint_current:
                now = time.time()
                db.execute('INSERT OR REPLACE INTO telegram_message_content VALUES (?,?,?,?)',
                           (chat_id, mid, content_digest, now))
            if version_changed:
                # Retain the original payload for a real version. Downloads obtain a fresh
                # message from Telegram, so an expired reference need not become history.
                db.execute("INSERT OR IGNORE INTO message_versions VALUES (?,?,?,?,?,?)",
                           (chat_id, mid, digest, "mtproto", now, snapshot))
            old = db.execute("SELECT raw FROM messages WHERE chat_id=? AND message_id=?", (chat_id, mid)).fetchone()
            previous = json.loads(old[0]) if old else {}
            links = message_links(message)
            edited = bool(old) and (message.get("edit_date") or message.get("date") or 0) > (previous.get("edit_date") or previous.get("date") or 0)
            missing = any(not db.execute("SELECT 1 FROM entries WHERE id=?", (pid,)).fetchone() for pid in links)
            missing_ingestion = not db.execute("SELECT 1 FROM message_ingestion WHERE chat_id=? AND message_id=?",
                                               (chat_id, mid)).fetchone()
            changed = not old or version_changed or edited or missing or missing_ingestion
            if changed:
                source_url = f"https://t.me/c/{chat_id.removeprefix('-100')}/{mid}"
                if message["chat"].get("username"):
                    source_url = f"https://t.me/{message['chat']['username']}/{mid}"
                # -2 is a legacy-column sentinel, never a fabricated Telegram update ID.
                db.execute("INSERT OR REPLACE INTO messages VALUES (?,?,?,?,?,?)",
                           (chat_id, mid, -2, (message.get("text") or "") + "\n" + (message.get("caption") or ""), encode(message), source_url))
                affected.update(r[0] for r in db.execute("SELECT entry_id FROM sources WHERE chat_id=? AND message_id=?", (chat_id, mid)))
                db.execute("UPDATE sources SET active=0 WHERE chat_id=? AND message_id=?", (chat_id, mid))
                for pid, url in links.items():
                    archived = db.execute("SELECT 1 FROM entries WHERE id=?", (pid,)).fetchone()
                    if archived:
                        duplicates += 1
                    else:
                        added += 1
                    # An edit (or a missing archive row) asks the body worker to look again;
                    # a byte-identical message leaves a finished job untouched.
                    self._enqueue(db, pid, url, refresh=bool(edited or not archived))
                    db.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,1,?) ON CONFLICT(entry_id,source_key) DO UPDATE SET active=1,url=excluded.url",
                               (pid, f"tg:{chat_id}:{mid}", "telegram", chat_id, mid, source_url, time.time()))
                    affected.add(pid)
                affected.update(self.discover_message(db, message, raw))
                db.executemany("UPDATE entries SET index_dirty=1 WHERE id=?", ((pid,) for pid in affected))
                db.execute("INSERT OR REPLACE INTO message_ingestion VALUES (?,?,?,?)", (chat_id, mid, time.time(), len(links)))
            else:
                # Stable content is unchanged. Keep the duplicate counter and advance the cursor.
                duplicates = sum(1 for pid in links
                                 if db.execute("SELECT 1 FROM entries WHERE id=?", (pid,)).fetchone())
            # Raw, links, queue and ordered cursor are a single durable commit.
            db.execute("UPDATE sync_channels SET history_cursor=max(history_cursor,?),reconcile_cursor=CASE WHEN ? THEN max(reconcile_cursor,?) ELSE reconcile_cursor END WHERE chat_id=?",
                       (mid, reconcile, mid, chat_id))
        for pid in affected:
            self.reindex(pid)
        return {"new": added, "duplicates": duplicates, "links": len(links), "message_id": mid,
                "version_changed": version_changed, "processed": changed}

    def claim(self, pid: str | None = None) -> dict | None:
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE ((state IN ('pending','retry') AND next_at<=?) OR (state='running' AND lease_until<?)) AND (? IS NULL OR entry_id=?) ORDER BY next_at LIMIT 1", (now, now, pid, pid)).fetchone()
            if not row:
                return None
            db.execute("UPDATE jobs SET state='running',attempts=attempts+1,lease_until=? WHERE entry_id=?", (now + 600, row["entry_id"]))
            entry = db.execute("SELECT id,url FROM entries WHERE id=?", (row["entry_id"],)).fetchone()
            return dict(entry)

    def recover_jobs(self):
        # Caller must own collector.lock; the previous collector can no longer be running.
        with self.connect() as db:
            db.execute("UPDATE jobs SET state='retry',next_at=0,lease_until=0 WHERE state='running'")

    def finish(self, pid: str, content: dict | None, attempts: list[dict], error: str | None = None, *, retryable: bool = True):
        now = time.time()
        with self.connect() as db:
            for attempt in attempts:
                db.execute("INSERT INTO attempts(entry_id,fetched,endpoint,http_status,error,payload) VALUES (?,?,?,?,?,?)", (
                    pid, now, attempt["endpoint"], attempt.get("http_status"), attempt.get("error"), encode(attempt.get("payload")) if attempt.get("payload") is not None else None))
            if content:
                partial = content.get("completeness") == "partial"
                target_url = content.get("url") or ""
                if pid.startswith("link:"):
                    # 普通外链保留原有 entries.url 避免重定向导致历史去重键漂移。
                    cur = db.execute("SELECT url FROM entries WHERE id=?", (pid,)).fetchone()
                    if cur and cur[0]:
                        target_url = cur[0]
                warn_text = "; ".join(content.get("warnings") or []) or None
                db.execute("UPDATE entries SET url=?,title=?,state=?,content=?,updated=?,last_success=?,last_error=?,index_dirty=1 WHERE id=?", (
                    target_url, content["title"], "partial" if partial else "ready", encode(content), now, now,
                    warn_text, pid))
                if content.get("provider") == "FxEmbed":
                    self.discover_x(db, pid, content)
                if not partial:
                    db.execute("UPDATE jobs SET state='done',lease_until=0,last_error=? WHERE entry_id=?", (warn_text, pid))
                    self._queue_card_if_needed(db, pid, reason='body_refresh')
                else:
                    self._retry(db, pid, warn_text or "内容不完整，待自动补全", retryable=retryable)
            else:
                # 已有有效正文时刷新失败绝不把状态降级为 partial，避免阻塞检索与编译。
                existing = db.execute("SELECT state, content FROM entries WHERE id=?", (pid,)).fetchone()
                keep_ready = bool(existing and existing["state"] == "ready" and existing["content"])
                if keep_ready:
                    db.execute("UPDATE entries SET last_error=?,updated=? WHERE id=?", (error, now, pid))
                else:
                    db.execute("UPDATE entries SET state=CASE WHEN content IS NULL THEN 'failed' ELSE 'partial' END,last_error=?,updated=? WHERE id=?", (error, now, pid))
                self._retry(db, pid, error or "Unknown fetch failure", retryable=retryable)
        self.reindex(pid)

    @staticmethod
    def _retry(db, pid: str, error: str, *, retryable: bool = True):
        count = db.execute("SELECT attempts FROM jobs WHERE entry_id=?", (pid,)).fetchone()[0]
        if not retryable or count >= MAX_BODY_ATTEMPTS:
            db.execute("UPDATE jobs SET state='failed',next_at=0,lease_until=0,last_error=? WHERE entry_id=?", (error, pid))
            return
        delay = min(21600, 30 * 2 ** min(count, 10)) + random.uniform(0, 5)
        db.execute("UPDATE jobs SET state='retry',next_at=?,lease_until=0,last_error=? WHERE entry_id=?", (time.time() + delay, error, pid))

    def reindex(self, pid: str):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            entry = db.execute("SELECT * FROM entries WHERE id=?", (pid,)).fetchone()
            if not entry:
                return
            if is_entry_hidden_or_alias(db, pid)[0] is not None:
                db.execute("DELETE FROM docs WHERE entry_id=?", (pid,))
                db.execute("UPDATE entries SET index_dirty=0 WHERE id=?", (pid,))
            else:
                notes = "\n".join(row[0] for row in db.execute("SELECT m.text FROM messages m JOIN sources s USING(chat_id,message_id) WHERE s.entry_id=? AND s.active=1", (pid,)))
                content = json.loads(entry["content"]) if entry["content"] else {}
                docs = [(pid, "entry", -1, indexed(entry["title"]), indexed(content.get("text", "") + "\n" + notes + "\n" + entry["url"]), "")]
                for i, p in enumerate(content.get("projects", [])):
                    docs.append((pid, "project", i, indexed(p.get("name") or ""), indexed(p.get("description", "") + "\n" + p.get("evidence", "") + "\n" + p.get("url", "")), ""))
                db.execute("DELETE FROM docs WHERE entry_id=?", (pid,))
                db.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?)", docs)
                db.execute("UPDATE entries SET index_dirty=0 WHERE id=?", (pid,))
        # 同步更新 V5 混合索引（FTS 实时更新，向量由编译流程或后台补齐；隐藏/别名条目的分块会被清空）
        from .hybrid_search import index_entry
        index_entry(self, pid, compute_embeddings=False)

    def source_record(self, pid: str, *, body: bool, evidence_ids=None, offset: int = 0) -> dict:
        """Read the MCP source projection without loading the archive detail view."""
        with self.connect() as db:
            db.execute('BEGIN')
            alias = db.execute('SELECT value FROM meta WHERE key=?', ('alias:' + str(pid),)).fetchone()
            if alias:
                pid = alias[0]
            if body:
                row = db.execute(
                    "SELECT id,title,url,json_extract(content,'$.text') AS body,"
                    "CASE WHEN coalesce(json_extract(content,'$.text'),'')='' AND json_type(content,'$.posts')='array' "
                    "THEN json_extract(content,'$.posts') END AS posts FROM entries WHERE id=?",
                    (pid,)).fetchone()
            else:
                row = db.execute(
                    "SELECT e.id,e.title,e.url,e.state,json_extract(k.content,'$.summary') AS summary,"
                    "CASE WHEN json_type(k.content,'$.uncertainties')='array' "
                    "THEN json_extract(k.content,'$.uncertainties') END AS uncertainties "
                    "FROM entries e LEFT JOIN knowledge_cards k ON k.entry_id=e.id WHERE e.id=?",
                    (pid,)).fetchone()
            if row is None:
                raise KeyError(f"Collection {pid} not found")
            result = dict(row)
            if not body:
                result['evidence'], result['page'] = self._source_evidence_page(db, pid, evidence_ids, offset)
            return result

    def get(self, pid: str, raw: bool = False) -> dict:
        pid = self.meta('alias:' + str(pid), str(pid))
        with self.connect() as db:
            row = db.execute("SELECT * FROM entries WHERE id=?", (str(pid),)).fetchone()
            if not row:
                raise KeyError(f"Collection {pid} not found")
            result = dict(row)
            result["content"] = json.loads(result["content"]) if result["content"] else None
            if not raw and result["content"] and result["content"].get("conversation"):
                conversation = result["content"]["conversation"]
                conversation["available_reply_count"] = len(conversation.pop("replies", []))
                conversation["reply_access"] = "Use include_raw / --raw to inspect archived replies"
            result["sources"] = [dict(r) for r in db.execute("SELECT * FROM sources WHERE entry_id=?", (pid,))]
            result["telegram_messages"] = [{**dict(r), "raw": json.loads(r["raw"])} for r in db.execute("SELECT m.* FROM messages m JOIN sources s USING(chat_id,message_id) WHERE s.entry_id=? ORDER BY m.message_id", (pid,))]
            job = db.execute("SELECT * FROM jobs WHERE entry_id=?", (pid,)).fetchone()
            result["job"] = dict(job) if job else None
            result.update(self.multimedia(db, pid))
            result['effective_labels'] = self.effective_labels(db, pid, result['content'] or {})
            note_row = db.execute("SELECT * FROM notes WHERE entry_id=?", (pid,)).fetchone()
            if note_row:
                note = dict(note_row)
                # 租约令牌仅用于编译任务内部写回，不随收藏详情返回。
                note.pop("lease_token", None)
                note['tags'] = json.loads(note.get('tags') or '[]')
                note['entities'] = json.loads(note.get('entities') or '[]')
                result['note'] = note
            else:
                result['note'] = None
            result['translation'] = {'fields': {}, 'state': 'retired'}
            result['display'] = {'title': (result['note']['title_zh'] if result['note'] and result['note'].get('title_zh') else result['title']),
                                 'content': result['content'], 'evidence': [], 'knowledge_card': result.get('knowledge_card')}
            if raw:
                result["telegram_versions"] = [{**dict(r), "raw": json.loads(r["raw"])} for r in db.execute(
                    "SELECT v.* FROM message_versions v JOIN sources s USING(chat_id,message_id) WHERE s.entry_id=? ORDER BY v.received", (pid,))]
                result["fetch_attempts"] = [{**dict(r), "payload": json.loads(r["payload"]) if r["payload"] else None} for r in db.execute("SELECT * FROM attempts WHERE entry_id=? ORDER BY id", (pid,))]
            return result

    def search(self, query: str = "", category: str | None = None, tag: str | None = None,
               limit: int = 10, projects_only: bool = False, offset: int = 0,
               source: str | None = None, media_type: str | None = None, analysis_state: str | None = None) -> list[dict]:
        limit, offset = max(1, min(int(limit), 50)), max(0, int(offset))
        tokens = query_terms(query) if query.strip() else []
        clauses, args = ["NOT EXISTS(SELECT 1 FROM meta hidden WHERE hidden.key='alias:'||e.id OR hidden.key='hidden:'||e.id)"], []
        if source:
            douyin_sql = "(lower(e.url) LIKE 'http://douyin.com/%' OR lower(e.url) LIKE 'https://douyin.com/%' OR lower(e.url) LIKE 'http://www.douyin.com/%' OR lower(e.url) LIKE 'https://www.douyin.com/%' OR lower(e.url) LIKE 'http://v.douyin.com/%' OR lower(e.url) LIKE 'https://v.douyin.com/%')"
            if source == 'x':
                clauses.append("e.id NOT LIKE 'tg:%' AND e.id NOT LIKE 'link:%' AND e.id NOT LIKE 'upload:%' AND e.id NOT LIKE 'note:%'")
            elif source == 'douyin':
                clauses.append(f"e.id LIKE 'link:%' AND {douyin_sql}")
            elif source == 'external':
                clauses.append(f"e.id LIKE 'link:%' AND NOT {douyin_sql}")
            elif source in ('telegram', 'upload', 'note'):
                clauses.append("e.id LIKE ?")
                args.append({'telegram': 'tg:%', 'upload': 'upload:%', 'note': 'note:%'}[source])
        if media_type in ('image', 'video', 'audio'):
            clauses.append("EXISTS(SELECT 1 FROM entry_media em JOIN media_sources ms ON ms.id=em.source_id JOIN media_files mf USING(sha256) WHERE em.entry_id=e.id AND mf.mime LIKE ?)")
            args.append(media_type + '/%')
        if analysis_state:
            clauses.append("EXISTS(SELECT 1 FROM media_tasks mt WHERE mt.state=? AND (mt.entry_id=e.id OR mt.object_key IN (SELECT ms.sha256 FROM entry_media em JOIN media_sources ms ON ms.id=em.source_id WHERE em.entry_id=e.id)))")
            args.append(analysis_state)
        for kind, value in [("categories", category), ("tags", tag)]:
            if value:
                clauses.append("EXISTS(SELECT 1 FROM labels l WHERE l.entry_id=e.id AND l.kind=? AND l.name=? COLLATE NOCASE)")
                args.extend([kind, value])
        if projects_only:
            clauses.append("d.kind IN ('project','knowledge_project')")
        elif not tokens:
            clauses.append("d.kind='entry'")
        where = " AND ".join(clauses) or "1=1"
        with self.connect() as db:
            blocked_projects = set()
            if query.strip() and not tokens:
                return []
            if tokens:
                match = " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)
                rows = db.execute(f"SELECT d.entry_id,d.kind,d.project_index,d.title,d.body,bm25(docs,0,0,0,5,1,0.6) AS rank FROM docs d JOIN entries e ON e.id=d.entry_id WHERE docs MATCH ? AND {where} ORDER BY rank", [match] + args).fetchall()
            else:
                rows = db.execute(f"SELECT d.entry_id,d.kind,d.project_index,0 AS rank FROM docs d JOIN entries e ON e.id=d.entry_id WHERE {where} ORDER BY e.created DESC LIMIT ? OFFSET ?", args + [limit, offset]).fetchall()
        results = []
        grouped: dict[str, dict] = {}
        if tokens:
            rows = rank_documents(rows, query)
            # Rank all source rows before loading full entries (large videos have thousands of fields).
            if not projects_only:
                ids = list(dict.fromkeys(r['entry_id'] for r in rows))[offset:offset + limit]
                rows = [r for r in rows if r['entry_id'] in ids]
        cached = {}
        for row in rows:
            if row["entry_id"] not in cached:
                cached[row["entry_id"]] = self.get(row["entry_id"])
            entry = cached[row["entry_id"]]
            c = entry["content"] or {}
            display = entry['display']
            dc = display['content'] or {}
            if row["kind"] == "project":
                p = c.get("projects", [])[row["project_index"]]
            elif row["kind"] == "knowledge_project":
                card_projects = (entry.get('knowledge_card') or {}).get('projects') or []
                p = card_projects[row["project_index"]] if 0 <= row["project_index"] < len(card_projects) else None
                if p:
                    p = dict(p, description=p.get('summary', ''), post_id=entry['id'])
            else:
                p = None
            body = (p.get("name") or "") + "\n" + p["evidence"] if p and row["kind"] == "project" else c.get("text", "")
            if p:
                if row['kind'] == 'knowledge_project':
                    dp = p
                    body = (dp.get('name') or '') + '\n' + dp.get('description', '') + '\n' + ' '.join(dp.get('features') or []) + '\n' + ' '.join(dp.get('use_cases') or [])
                    display_body = body
                else:
                    dp = dc.get('projects', [])[row['project_index']]
                    body = (dp.get('name') or '') + '\n' + dp.get('description','') + '\n' + dp['evidence']
                    p = {**p,'name_zh':dp.get('name'),'description_zh':dp.get('description'),'evidence_zh':dp['evidence']}
                    display_body = (dp.get('name') or '')+'\n'+dp.get('description','')+'\n'+dp['evidence']
            else:
                body = dc.get('text','') + '\n' + c.get('text','')
                display_body = dc.get('text','')
            matched_evidence = []
            if row['kind'] == 'evidence':
                ev = next((ev for ev in entry['evidence'] if ev['id'] == row['project_index']), None)
                if ev:
                    translated = next((x['text'] for x in display['evidence'] if x['id']==ev['id']),ev['text'])
                    body = translated + '\n' + ev['text']
                    display_body = translated
                    matched_evidence = [{**ev,'text_zh':translated}]
            elif row['kind'] == 'translation':
                fields = list(entry['translation']['fields'].items())
                if row['project_index'] < len(fields):
                    field, translated = fields[row['project_index']]
                    body = translated['text']
                    display_body = body
                    if field.startswith('evidence/'):
                        ev = next((ev for ev in entry['evidence'] if str(ev['id'])==field.split('/')[1]),None)
                        if ev:matched_evidence=[{**ev,'text_zh':body}]
            elif row['kind'] == 'knowledge':
                card = display['knowledge_card'] or {}
                body = card.get('summary', '') + '\n' + '\n'.join(p.get('text', '') for p in card.get('model_steps', [])) + '\n' + entry['manual']['notes']
                display_body = body
            elif not p:
                body += '\n' + '\n'.join(m['text'] for m in entry['telegram_messages'])
            score = row['score'] if tokens else 0
            # Search returns a bounded candidate view; read_collection retains the archive.
            matched_evidence = [{k: v for k, v in ev.items()
                                 if k in ('id', 'sha256', 'stage', 'start', 'end', 'text', 'text_zh', 'media_position')}
                                for ev in matched_evidence]
            for ev in matched_evidence:
                ev['text'] = excerpt(ev['text'], query, 400)
                if 'text_zh' in ev:
                    ev['text_zh'] = excerpt(ev['text_zh'], query, 400)
            matched_projects = [slim_project(p)] if p else []
            if projects_only and not matched_projects:
                continue
            result = {"id": entry["id"], "title": display["title"], 'original_title':entry['title'], 'translation_state':entry['translation']['state'], "url": entry["url"], "state": entry["state"],
                      "created": entry["created"], **entry['effective_labels'],
                      "detail_url": entry['detail_url'], 'evidence': matched_evidence[:3],
                      'cover_url': next((m['file_url'] for m in entry['media'] if (m.get('mime') or '').startswith('image/')), None) or next(('/frames/' + m['sha256'] + '/' + m['metadata']['poster'] for m in entry['media'] if m['sha256'] and m['metadata'].get('poster')), None),
                      'media_count': len(entry['media']),
                      "excerpt": excerpt(display_body or body, query, 240), "matched_projects": matched_projects, "score": round(score, 5),
                      'matched_terms': row.get('matched_terms', []) if tokens else [],
                      'lexical_coverage': row.get('coverage', 0) if tokens else 0,
                      'low_context': bool(row.get('low_context')) if tokens else False,
                      'matched_counts': {'projects': 1 if p else 0, 'evidence': len(matched_evidence)},
                      'truncated': len(matched_evidence) > 3}
            if projects_only:
                results.append(result)
            elif entry["id"] not in grouped:
                grouped[entry["id"]] = result
            else:
                current = grouped[entry["id"]]
                # The same project is indexed once from the post body and once from the card,
                # under slightly different names ("Name：purpose" vs "Name"). Keep the richer row.
                for item in result["matched_projects"]:
                    identity = project_identity(item)
                    same = next((other for other in current["matched_projects"]
                                 if project_identity(other) == identity), None)
                    if same is None:
                        if len(current["matched_projects"]) < 3:
                            current["matched_projects"].append(item)
                    elif not (same.get('summary') or '').strip() and (item.get('summary') or '').strip():
                        current["matched_projects"].remove(same)
                        current["matched_projects"].append(item)
                current['evidence'].extend(result['evidence'])
                current['matched_counts']['projects'] += result['matched_counts']['projects']
                current['matched_counts']['evidence'] += result['matched_counts']['evidence']
                if result['score'] > current['score']:
                    current['excerpt'] = result['excerpt']
                current["score"] = max(current["score"], result["score"])
        if not projects_only:
            results = list(grouped.values())
        results.sort(key=lambda r: (r["score"], r["created"]), reverse=True)
        if projects_only:
            return dedupe_project_results(results, limit, offset)
        for result in results:
            unique = {ev['id']: ev for ev in reversed(result['evidence'])}
            hits = len(unique)
            result['evidence_hits'] = hits
            result['evidence'] = list(reversed(list(unique.values())))[:3]
            result['matched_counts']['evidence'] = max(hits, result['matched_counts'].get('evidence', 0))
            result['truncated'] = bool(result.get('truncated')) or hits > len(result['evidence']) \
                or result['matched_counts'].get('projects', 0) > len(result['matched_projects'])
        return results[:limit]

    def labels(self) -> list[dict]:
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT kind,name,count(*) AS count FROM labels GROUP BY kind,name ORDER BY kind,count DESC,name")]

    def sync_health(self, db=None) -> dict:
        """Tell 'the web page is up but Telegram stopped syncing' from a healthy loop."""
        now = time.time()
        query = (
            "SELECT key,value FROM meta WHERE key IN "
            "('last_poll','last_poll_error','last_poll_state','last_poll_recovered')"
        )
        if db is not None:
            values = {key: value for key, value in db.execute(query)}
        else:
            with self.connect() as conn:
                values = {key: value for key, value in conn.execute(query)}
        last_poll = values.get("last_poll")
        error = values.get("last_poll_error") or ""
        state = values.get("last_poll_state") or ("ok" if not error else "retrying")
        age = None
        if last_poll:
            try:
                age = max(0.0, round(now - float(last_poll), 1))
            except ValueError:
                age = None
        if state == "auth_required":
            label = "auth_required"
        elif error:
            label = state if state in ("retrying", "reconnecting") else "retrying"
        elif age is None:
            label = "never"
        elif age > SYNC_STALE_SECONDS:
            label = "stale"
        else:
            label = "ok"
        return {"state": label, "age_seconds": age, "error": error,
                "recovered": values.get("last_poll_recovered")}

    def status(self) -> dict:
        with self.connect() as db:
            counts = {r[0]: r[1] for r in db.execute("SELECT state,count(*) FROM entries GROUP BY state")}
            jobs = [dict(r) for r in db.execute("SELECT * FROM jobs WHERE state!='done' ORDER BY next_at LIMIT 50")]
            # 一次性读取状态所需 meta 键值并复用当前连接，避免多次重开 SQLite 连接
            meta_map = {
                k: v for k, v in db.execute(
                    "SELECT key,value FROM meta WHERE key IN "
                    "('telegram_offset','last_poll','last_poll_error','worker_last_error','reconcile_recent')"
                )
            }
            return {"database": str(self.path), "entries": counts, "jobs": jobs,
                    'visible_entries': db.execute("SELECT count(*) FROM entries e WHERE NOT EXISTS(SELECT 1 FROM meta a WHERE a.key='alias:'||e.id OR a.key='hidden:'||e.id)").fetchone()[0],
                    "pending_tasks": db.execute("SELECT count(*) FROM jobs WHERE state!='done'").fetchone()[0],
                    "body_failures": db.execute("SELECT count(*) FROM entries WHERE content IS NULL AND state='failed'").fetchone()[0],
                    "partial_contents": counts.get("partial", 0),
                    "raw_saved": db.execute("SELECT count(*) FROM message_ingestion").fetchone()[0],
                    "messages_with_x_links": db.execute("SELECT count(*) FROM message_ingestion WHERE links_identified>0").fetchone()[0],
                    "history_sync": [dict(r) for r in db.execute("SELECT * FROM sync_channels")],
                    "messages": db.execute("SELECT count(*) FROM messages").fetchone()[0],
                    "offset": meta_map.get("telegram_offset"), "last_poll": meta_map.get("last_poll"),
                    "last_poll_error": meta_map.get("last_poll_error"), "worker_last_error": meta_map.get("worker_last_error"),
                    "reconcile_recent": json.loads(meta_map.get("reconcile_recent") or '[]'),
                    "workers": {key.removeprefix('worker_health:'): json.loads(value)
                                for key, value in db.execute("SELECT key,value FROM meta WHERE key LIKE 'worker_health:%'")},
                    "sync": self.sync_health(db=db)}

    def stale_card_ids(self, limit=20):
        """返回尚未完成 V5 知识整理的收藏 ID（兼容旧命令行入口，排除隐藏/别名和已跳过条目）。"""
        limit = max(1, min(int(limit), 200))
        with self.connect() as db:
            return [r[0] for r in db.execute(
                f"SELECT e.id FROM entries e LEFT JOIN notes n ON n.entry_id=e.id "
                f"WHERE {VISIBLE_ENTRY_SQL} AND COALESCE(n.state,'pending') NOT IN ('done','skipped') "
                "ORDER BY e.created DESC LIMIT ?", (limit,))]

    def queue_stale_cards(self, limit=20, force=False):
        """将未完成整理的收藏排入 V5 编译队列。"""
        ids = self.stale_card_ids(limit)
        queued = []
        with self.connect() as db:
            for pid in ids:
                if self._queue_card_if_needed(db, pid, force=force, reason='manual'):
                    queued.append(pid)
        return dict(queued=len(queued), entry_ids=queued)

    def compact_legacy_data(self) -> dict:
        """安全清理历史遗留的重复 message_versions 与已退役的派生表，并压缩数据库空间。

        绝不触碰 entries、sources、messages、media_files、media_sources、entry_media、evidence、notes、search_chunks。
        """
        before_mb = round(self.path.stat().st_size / 1048576.0, 2)
        removed_versions = 0
        dropped_tables: list[str] = []
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            # 1) 保留每条 (chat_id, message_id) 最新的一条原始消息版本，清理早期同步 Bug 累积的 ~59,000 行冗余版本
            cur = db.execute(
                """DELETE FROM message_versions
                   WHERE rowid NOT IN (
                       SELECT rowid FROM (
                           SELECT rowid, ROW_NUMBER() OVER (
                               PARTITION BY chat_id, message_id ORDER BY received DESC
                           ) AS rn
                           FROM message_versions
                       ) WHERE rn = 1
                   )"""
            )
            removed_versions = cur.rowcount
            # 2) 清理已退役的 V3/V4 知识层和全量碎片翻译派生表（原始数据与 V5 表零影响）
            legacy_tables = (
                "kb_docs", "kb_item_evidence", "kb_entity_conflicts", "kb_entities",
                "kb_items", "kb_tasks", "kb_enrichment", "kb_state",
                "entry_translations", "translation_index_cache", "translation_refs", "translations",
                "auto_labels",
            )
            existing = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for tbl in legacy_tables:
                if tbl in existing:
                    db.execute(f'DROP TABLE IF EXISTS "{tbl}"')
                    dropped_tables.append(tbl)
            # 3) 清理遗留的旧版 stage='card' 媒体任务（V5 由 notes 表接管）
            db.execute("DELETE FROM media_tasks WHERE stage='card'")
            db.execute("COMMIT")
        # 4) 清理隐藏/别名及已跳过条目残留的派生笔记与索引
        from .compiler import cleanup_hidden_derived_artifacts
        cleaned = cleanup_hidden_derived_artifacts(self)
        # 独立连接执行 VACUUM 真正回收磁盘空间
        with contextlib.closing(sqlite3.connect(str(self.path))) as vdb:
            vdb.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            vdb.execute("VACUUM")
        after_mb = round(self.path.stat().st_size / 1048576.0, 2)
        return {
            "before_mb": before_mb,
            "after_mb": after_mb,
            "removed_message_versions": removed_versions,
            "dropped_legacy_tables": dropped_tables,
            "cleaned_hidden_artifacts": cleaned,
        }

    def backup(self, destination: Path):
        destination = destination.resolve()
        if destination == self.path or destination.exists():
            raise ValueError("Backup destination must be a new file")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as source, contextlib.closing(sqlite3.connect(destination)) as target:
            source.backup(target)
            if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError("Backup integrity check failed")

    def export(self, destination: Path):
        # A consistent SQLite snapshot makes the JSONL export coherent while collection continues.
        import tempfile
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            snapshot = Path(tmp) / "snapshot.sqlite3"
            self.backup(snapshot)
            copy = Store(snapshot)
            with copy.connect() as db:
                ids = [r[0] for r in db.execute("SELECT id FROM entries ORDER BY created")]
            with destination.open("x", encoding="utf-8") as out:
                for pid in ids:
                    out.write(encode(copy.get(pid, raw=True)) + "\n")
