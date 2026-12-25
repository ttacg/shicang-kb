"""Additive multimedia schema and durable stages; original archive tables retain their IDs."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import re
import time
from uuid import uuid4
from urllib.parse import urlsplit, urlunsplit

from .extract import classify, message_links, post_url, urls
from .search import indexed, query_terms


SCHEMA_3 = """
CREATE TABLE IF NOT EXISTS media_files(
 sha256 TEXT PRIMARY KEY,relative_path TEXT NOT NULL UNIQUE,mime TEXT NOT NULL,size INTEGER NOT NULL,
 metadata TEXT NOT NULL DEFAULT '{}',created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS media_sources(
 id INTEGER PRIMARY KEY,source_key TEXT NOT NULL UNIQUE,descriptor TEXT NOT NULL,
 sha256 TEXT REFERENCES media_files(sha256),state TEXT NOT NULL DEFAULT 'pending',last_error TEXT);
CREATE TABLE IF NOT EXISTS entry_media(
 entry_id TEXT NOT NULL REFERENCES entries(id),source_id INTEGER NOT NULL REFERENCES media_sources(id),
 album TEXT NOT NULL DEFAULT '',position INTEGER NOT NULL DEFAULT 0,role TEXT NOT NULL DEFAULT 'original',
 PRIMARY KEY(entry_id,source_id));
CREATE TABLE IF NOT EXISTS media_tasks(
 id INTEGER PRIMARY KEY,stage TEXT NOT NULL,object_key TEXT NOT NULL,entry_id TEXT REFERENCES entries(id),
 state TEXT NOT NULL DEFAULT 'pending',attempts INTEGER NOT NULL DEFAULT 0,next_at REAL NOT NULL DEFAULT 0,
 lease_until REAL NOT NULL DEFAULT 0,last_error TEXT,updated REAL NOT NULL,
 UNIQUE(stage,object_key));
CREATE INDEX IF NOT EXISTS media_tasks_due ON media_tasks(state,next_at);
CREATE TABLE IF NOT EXISTS media_task_events(
 id INTEGER PRIMARY KEY,task_id INTEGER,stage TEXT NOT NULL,object_key TEXT NOT NULL,entry_id TEXT,
 event TEXT NOT NULL,seconds REAL,detail TEXT,at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS media_task_events_at ON media_task_events(at);
CREATE TABLE IF NOT EXISTS evidence(
 id INTEGER PRIMARY KEY,sha256 TEXT NOT NULL REFERENCES media_files(sha256),stage TEXT NOT NULL,
 segment TEXT NOT NULL,start REAL,end REAL,text TEXT NOT NULL,data TEXT NOT NULL DEFAULT '{}',
 created REAL NOT NULL,UNIQUE(sha256,stage,segment));
CREATE TABLE IF NOT EXISTS evidence_runs(
 sha256 TEXT NOT NULL,stage TEXT NOT NULL,token TEXT NOT NULL,
 started REAL NOT NULL,committed REAL,PRIMARY KEY(sha256,stage,token));
CREATE TABLE IF NOT EXISTS knowledge_cards(
 entry_id TEXT PRIMARY KEY REFERENCES entries(id),content TEXT NOT NULL,updated REAL NOT NULL,created REAL NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS annotations(
 entry_id TEXT PRIMARY KEY REFERENCES entries(id),notes TEXT NOT NULL DEFAULT '',
 categories TEXT,tags TEXT,updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS auto_labels(
 entry_id TEXT NOT NULL REFERENCES entries(id),kind TEXT NOT NULL,name TEXT NOT NULL,
 PRIMARY KEY(entry_id,kind,name));
"""

# Stage dependency order inside one collection: everything that produces evidence runs
# before the card that consumes it.
STAGE_ORDER = ('download', 'probe', 'frames', 'transcribe', 'ocr', 'vision', 'card')
PARSING_STAGES = ('frames', 'transcribe', 'ocr', 'vision')
# Automatic retries are bounded; a task that cannot pass content checks ends as failed
# and is only revived by an explicit retry command.
MAX_AUTO_ATTEMPTS = 4
# A task that finishes while its inputs changed is queued again immediately, but only a
# bounded number of times, so a moving target cannot spin forever.
MAX_INPUT_REQUEUES = 3
INPUT_CHANGE_COOLDOWN = 300
TASK_EVENT_RETENTION = 30 * 24 * 3600
_media_lease = ContextVar('media_lease', default=None)


class MediaLeaseLost(Exception):
    """A newer execution owns the task, or its lease has expired."""


@contextmanager
def media_task_scope(task_id, lease_token):
    marker = _media_lease.set((task_id, lease_token) if task_id is not None else None)
    try:
        yield
    finally:
        _media_lease.reset(marker)


def guard_media_write(db, lease=None):
    """Check the lease under the same write transaction as the published result."""
    lease = lease if lease is not None else _media_lease.get()
    if lease is None:
        return
    if not db.in_transaction:
        db.execute('BEGIN IMMEDIATE')
    if not db.execute("SELECT 1 FROM media_tasks WHERE id=? AND lease_token=? "
                      "AND state='running' AND lease_until>?", (*lease, time.time())).fetchone():
        raise MediaLeaseLost()


ACTIVE_EVIDENCE_JOIN = (
    'FROM evidence ev JOIN media_sources ms USING(sha256) JOIN entry_media em ON em.source_id=ms.id '
    'WHERE em.entry_id=? AND ev.active=1'
)
EVIDENCE_ORDER = 'GROUP BY ev.id ORDER BY min(em.album),min(em.position),ev.start,ev.id'
# SQLite trims only ASCII spaces by default. This matches Python's Unicode strip().
EVIDENCE_WHITESPACE = ''.join(chr(n) for n in (
    *range(9, 14), *range(28, 33), 133, 160, 5760, *range(8192, 8203), 8232, 8233, 8239, 8287, 12288))


def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


class MultimediaStore:
    @staticmethod
    def _media_due_conditions(telegram=None):
        clauses = [
            "((t.state IN ('pending','retry') AND t.next_at<=?) OR (t.state='running' AND t.lease_until<?))",
            "NOT EXISTS(SELECT 1 FROM meta a WHERE a.key IN ('alias:'||t.entry_id,'hidden:'||t.entry_id))",
            "(t.stage!='card' OR NOT EXISTS("
            " SELECT 1 FROM media_tasks d WHERE d.stage!='card' AND d.state IN ('pending','running','retry')"
            " AND (d.entry_id=t.entry_id OR d.object_key IN ("
            "   SELECT ms.sha256 FROM entry_media em JOIN media_sources ms ON ms.id=em.source_id"
            "   WHERE em.entry_id=t.entry_id))))",
        ]
        source = "SELECT cast(id AS TEXT) FROM media_sources"
        transport = " WHERE json_extract(descriptor,'$.transport')"
        if telegram is True:
            clauses.append(f"t.stage='download' AND t.object_key IN ({source}{transport}='telegram')")
        else:
            if telegram is False:
                source += transport + "!='telegram'"
            clauses.append(f"(t.stage!='download' OR t.object_key IN ({source}))")
        return clauses

    @staticmethod
    def queue_stage(db, stage, key, entry_id=None, refresh=False):
        now = time.time()
        db.execute("INSERT OR IGNORE INTO media_tasks(stage,object_key,entry_id,updated,first_at) VALUES (?,?,?,?,?)",
                   (stage, str(key), entry_id, now, now))
        if refresh:
            # ``refresh`` is an explicit re-run: a newer recognition round starts at zero
            # attempts. Ordinary reconciliation must never call it on a finished task.
            db.execute("UPDATE media_tasks SET state='pending',next_at=0,attempts=0,last_error=NULL,state_reason=?,updated=?,"
                       "lease_token='',lease_until=0,input_requeues=0 "
                       "WHERE stage=? AND object_key=? AND state!='running'",
                       ('requeued', now, stage, str(key)))

    def enqueue_stage(self, stage, key, entry_id=None, refresh=False):
        with self.connect() as db:
            guard_media_write(db)
            self.queue_stage(db, stage, key, entry_id, refresh)

    # ------------------------------------------------------------------ card idempotency

    def card_input_key(self, db, pid):
        """Digest of everything a card is made from: body, URL, live evidence and version.

        Only cheap metadata is aggregated (ids, round tokens, timestamps, text length), so
        this stays a single indexed query even for collections with hundreds of segments.
        A changed body, edited message, new evidence round or a new card version all change
        the digest and therefore request a rebuild; an unchanged input does not.
        """
        VERSION = '5.0'
        row = db.execute('SELECT content,url FROM entries WHERE id=?', (pid,)).fetchone()
        if not row:
            return ''
        try:
            text = (json.loads(row['content'] or '{}') or {}).get('text') or ''
        except (TypeError, ValueError):
            text = ''
        digest = hashlib.sha256()
        digest.update(b'card-input-v1\0')
        digest.update(str(VERSION).encode())
        digest.update(b'\0')
        digest.update(text.encode('utf-8', 'replace'))
        digest.update(b'\0')
        digest.update(str(row['url'] or '').encode('utf-8', 'replace'))
        for item in db.execute(
                "SELECT ev.id,ev.stage,ev.run_token,ev.created,length(ev.text) AS size "
                "FROM evidence ev JOIN media_sources ms USING(sha256) "
                "JOIN entry_media em ON em.source_id=ms.id "
                "WHERE em.entry_id=? AND ev.active=1 AND ev.stage!='frames' ORDER BY ev.id", (pid,)):
            digest.update(f"|{item['id']}:{item['stage']}:{item['run_token']}:{int(item['created'] or 0)}:{item['size']}".encode())
        return digest.hexdigest()

    def card_needs_work(self, db, pid):
        """Return ``(needs_work, reason, input_key)`` for one collection's knowledge card."""
        key = self.card_input_key(db, pid)
        row = db.execute('SELECT content FROM knowledge_cards WHERE entry_id=?', (pid,)).fetchone()
        if not row or not row['content']:
            return True, 'missing', key
        try:
            content = json.loads(row['content'])
        except (TypeError, ValueError):
            return True, 'unreadable', key
        VERSION = '5.0'
        if str(content.get('card_version') or '') != str(VERSION):
            return True, 'version', key
        if content.get('model_error'):
            return True, 'model_error', key
        if not content.get('input_digest'):
            # A card written before the digest existed cannot prove which inputs it used.
            # Its version already matches this extractor and it has no recorded failure, so
            # treat the current inputs as its basis and backfill the digest (see recover-queue)
            # rather than rebuilding every historical card once.
            return False, 'current_legacy', key
        if content.get('input_digest') != key:
            return True, 'input', key
        return False, 'current', key

    def _enqueue_card(self, db, pid, reason='', force=False, input_key=None):
        """Queue one card task without disturbing a running one.

        A terminal failure applies to its input. Repeated requests for that input preserve
        both the retry count and its deadline.
        """
        now = time.time()
        row = db.execute("SELECT * FROM media_tasks WHERE stage='card' AND object_key=?", (pid,)).fetchone()
        if row and row['state'] == 'running':
            return False
        key = self.card_input_key(db, pid) if input_key is None else input_key
        if row and not force:
            previous = row['input_key']
            if row['state'] == 'retry' and row['state_reason'] == 'input_changed_cooldown' and row['next_at'] > now:
                db.execute('UPDATE media_tasks SET input_key=? WHERE id=? AND input_key!=?', (key, row['id'], key))
                return False
            if row['state'] in ('pending', 'retry', 'failed', 'blocked') and (not previous or previous == key):
                if not previous:
                    db.execute('UPDATE media_tasks SET input_key=? WHERE id=?', (key, row['id']))
                return False
        reason = (reason or '')[:80]
        if row:
            db.execute("UPDATE media_tasks SET state='pending',next_at=0,attempts=0,lease_until=0,lease_token='',"
                       "last_error=NULL,input_key=?,input_requeues=0,done_at=NULL,state_reason=?,updated=? WHERE id=?",
                       (key, reason, now, row['id']))
        else:
            cursor = db.execute("INSERT INTO media_tasks(stage,object_key,entry_id,updated,first_at,state_reason,input_key) "
                                "VALUES ('card',?,?,?,?,?,?)", (pid, pid, now, now, reason, key))
        db.execute('UPDATE entries SET index_dirty=1 WHERE id=?', (pid,))
        self.record_task_event(db, row['id'] if row else cursor.lastrowid, 'card', pid, pid, 'queued', None, reason)
        return True

    def card_task_is_current(self, db, pid, task):
        """Whether a finished card task can be retired instead of queued again."""
        needs, reason, key = self.card_needs_work(db, pid)
        if needs:
            return False
        if task and task['state'] in ('pending', 'retry'):
            db.execute("UPDATE media_tasks SET state='done',attempts=0,next_at=0,lease_until=0,last_error=NULL,"
                       "state_reason='already_current',done_at=?,updated=? WHERE id=?",
                       (time.time(), time.time(), task['id']))
        return True

    def record_task_event(self, db, task_id, stage, object_key, entry_id, event, seconds=None, detail=None):
        try:
            db.execute("INSERT INTO media_task_events(task_id,stage,object_key,entry_id,event,seconds,detail,at) "
                       "VALUES (?,?,?,?,?,?,?,?)",
                       (task_id, stage, str(object_key or ''), entry_id, event,
                        None if seconds is None else round(float(seconds), 3), (detail or '')[:500], time.time()))
        except Exception:
            # Metrics must never break the task they describe.
            pass

    def prune_task_events(self, db=None):
        cutoff = time.time() - TASK_EVENT_RETENTION
        if db is not None:
            db.execute('DELETE FROM media_task_events WHERE at<?', (cutoff,))
        else:
            with self.connect() as own:
                own.execute('DELETE FROM media_task_events WHERE at<?', (cutoff,))

    def retire_superseded_tasks(self):
        """Close tasks whose collection was merged away; the claim query skips them forever.

        Without this, a merged collection leaves a pending row that looks like real backlog
        on the status page although no worker will ever pick it up again.
        """
        now = time.time()
        with self.connect() as db:
            rows = db.execute(
                "SELECT t.id FROM media_tasks t WHERE t.state NOT IN ('done','failed') AND t.entry_id IS NOT NULL "
                "AND EXISTS(SELECT 1 FROM meta m WHERE m.key='alias:'||t.entry_id OR m.key='hidden:'||t.entry_id)"
            ).fetchall()
            for row in rows:
                db.execute("UPDATE media_tasks SET state='failed',next_at=0,lease_until=0,last_error=?,"
                           "state_reason='superseded',updated=? WHERE id=?",
                           ('条目已合并到另一条收藏，该阶段任务不再执行', now, row['id']))
            return len(rows)

    @staticmethod
    def create_local(db, pid, url, text, source_key, chat_id=None, mid=None):
        now = time.time()
        cats, tags = classify(text)
        content = dict(id=pid, url=url, title=text.splitlines()[0][:180] if text.strip() else '媒体收藏',
                       text=text, summary=text[:400], categories=cats, tags=tags, projects=[], posts=[],
                       warnings=[], completeness='original_saved')
        db.execute("INSERT OR IGNORE INTO entries(id,url,title,state,content,created,updated) VALUES (?,?,?,'ready',?,?,?)",
                   (pid, url, content['title'], packed(content), now, now))
        # Only Telegram-owned text is refreshed; externally fetched bodies remain intact.
        if pid.startswith('tg:'):
            db.execute("UPDATE entries SET content=?,title=?,updated=?,index_dirty=1 WHERE id=?",
                       (packed(content), content['title'], now, pid))
        db.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,1,?) ON CONFLICT(entry_id,source_key) "
                   "DO UPDATE SET active=1,url=excluded.url", (pid, source_key, 'telegram' if chat_id else 'external', chat_id, mid, url, now))
        return pid

    @staticmethod
    def attach_source(db, pid, key, descriptor, album='', position=0, role='original'):
        db.execute("INSERT OR IGNORE INTO media_sources(source_key,descriptor) VALUES (?,?)", (key, packed(descriptor)))
        sid = db.execute("SELECT id FROM media_sources WHERE source_key=?", (key,)).fetchone()[0]
        db.execute("INSERT OR IGNORE INTO entry_media VALUES (?,?,?,?,?)", (pid, sid, str(album or ''), position, role))
        MultimediaStore.queue_stage(db, 'download', sid, pid)
        return sid

    def discover_message(self, db, message, raw=None):
        """Called inside original ingestion transaction. No network or history cursor changes."""
        from .media import telegram_descriptor
        chat, mid = str(message['chat']['id']), int(message['message_id'])
        source = f'tg:{chat}:{mid}'
        text = (message.get('text') or '') + '\n' + (message.get('caption') or '')
        targets = list(message_links(message))
        descriptor = telegram_descriptor(message, raw)
        group = message.get('grouped_id') or message.get('media_group_id')
        group_targets = []
        if group and descriptor:
            group_targets = [r[0] for r in db.execute('SELECT DISTINCT em.entry_id FROM entry_media em JOIN media_sources ms ON ms.id=em.source_id WHERE em.album=? AND json_extract(ms.descriptor,\'$.chat_id\')=?', (str(group), chat))]
            if targets:
                # A later caption can identify an existing X collection for the entire album.
                for old in group_targets:
                    if old.startswith('tg:'):
                        for pid in targets:
                            db.execute('INSERT OR IGNORE INTO entry_media SELECT ?,source_id,album,position,role FROM entry_media WHERE entry_id=?', (pid, old))
                            db.execute('INSERT OR IGNORE INTO sources SELECT ?,source_key,kind,chat_id,message_id,url,active,created FROM sources WHERE entry_id=?', (pid, old))
                        if not db.execute('SELECT 1 FROM annotations WHERE entry_id=?', (old,)).fetchone():
                            db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', ('alias:' + old, targets[0]))
            elif group_targets:
                targets = [r for r in group_targets if not r.startswith('tg:')] or group_targets
        candidates = urls(text) + [e['url'] for e in message.get('entities', []) if e.get('url')]
        if not targets:
            external_links = []
            for u in candidates:
                parts = urlsplit(u)
                if not post_url(u) and parts.hostname:
                    # Sharing clients disagree on the trailing slash of the same Douyin short code.
                    if parts.hostname.lower() in {'v.douyin.com', 'www.douyin.com', 'douyin.com'}:
                        u = urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip('/'), parts.query, ''))
                    if u not in external_links:
                        external_links.append(u)
            for link in external_links:
                pid = 'link:' + hashlib.sha256(link.encode()).hexdigest()[:24]
                self.create_local(db, pid, link, text.strip(), source, chat, mid)
                targets.append(pid)
                # External pages remain links unless a supported public media adapter recognizes them.
                host = (urlsplit(link).hostname or '').lower()
                if host in {'v.douyin.com', 'www.douyin.com', 'douyin.com'} or urlsplit(link).path.lower().endswith(('.mp4', '.webm', '.jpg', '.jpeg', '.png', '.webp')):
                    self.attach_source(db, pid, 'url:' + link, dict(transport='external', url=link))
            if not targets and descriptor:
                pid = f'tg:{chat}:album:{group}' if group else source
                url = f"https://t.me/c/{chat.removeprefix('-100')}/{mid}"
                # Collect all existing captions in album order, rather than losing earlier captions.
                old = db.execute('SELECT content FROM entries WHERE id=?', (pid,)).fetchone()
                prior = json.loads(old[0]).get('text', '') if group and old and old[0] else ''
                if prior and text.strip() and text.strip() not in prior:
                    text = prior + '\n' + text.strip()
                elif prior and not text.strip():
                    text = prior
                self.create_local(db, pid, url, text.strip(), source, chat, mid)
                targets.append(pid)
        if group and descriptor:
            captions = '\n'.join(r[0] for r in db.execute("SELECT text FROM messages WHERE chat_id=? AND (cast(json_extract(raw,'$.grouped_id') AS TEXT)=? OR cast(json_extract(raw,'$.media_group_id') AS TEXT)=?) ORDER BY message_id", (chat, str(group), str(group))) if r[0].strip())
            for pid in targets:
                if pid.startswith('tg:'):
                    self.create_local(db, pid, f"https://t.me/c/{chat.removeprefix('-100')}/{mid}", captions or text.strip(), source, chat, mid)
        if descriptor:
            descriptor.update(chat_id=chat, message_id=mid)
            key = source + ':' + str(descriptor.get('file_unique_id') or descriptor.get('media_id') or 'file')
            for pid in targets:
                self.attach_source(db, pid, key, descriptor, message.get('grouped_id') or message.get('media_group_id'), mid)
        for pid in targets:
            db.execute('UPDATE entries SET index_dirty=1 WHERE id=?', (pid,))
            # A caption-only message never reaches probe, so its card is queued here instead.
            if not self.queue_text_card(db, pid) and pid.startswith('tg:') and db.execute(
                'SELECT 1 FROM knowledge_cards WHERE entry_id=?', (pid,)
            ).fetchone():
                self._queue_card_if_needed(db, pid, reason='telegram_edit')
        return targets

    def discover_x(self, db, pid, content):
        for post in content.get('posts', []):
            media = post.get('media') or {}
            position = 0
            # Only explicit originals: thumbnails are kept separately in metadata, never downloaded as videos.
            for kind in ('photos', 'videos'):
                for item in media.get(kind, []):
                    url = item.get('url')
                    if kind == 'videos':
                        variants = [v for v in item.get('formats', item.get('variants', [])) if v.get('url') and v.get('container', v.get('content_type', '')) in ('mp4', 'video/mp4')]
                        if variants:
                            url = max(variants, key=lambda v: v.get('bitrate') or 0)['url']
                    if not url:
                        continue
                    self.attach_source(db, pid, 'x:' + url, dict(transport='http', url=url,
                                       expected='image' if kind == 'photos' else 'video', post_id=post['id']),
                                       post['id'], position)
                    position += 1
        # Posts without media never reach probe; queue their text-only card at the same point.
        self.queue_text_card(db, pid)

    def backfill_media(self):
        with self.connect() as db:
            before = db.execute('SELECT count(*) FROM media_sources').fetchone()[0]
            for r in db.execute('SELECT id,content FROM entries WHERE content IS NOT NULL').fetchall():
                self.discover_x(db, r['id'], json.loads(r['content']))
            for r in db.execute('SELECT raw FROM messages ORDER BY chat_id,message_id').fetchall():
                msg = json.loads(r['raw'])
                if 'chat' not in msg:
                    continue
                raw = db.execute('SELECT raw FROM message_versions WHERE chat_id=? AND message_id=? AND transport=\'mtproto\' ORDER BY received DESC LIMIT 1',
                                 (str(msg['chat']['id']), msg['message_id'])).fetchone()
                self.discover_message(db, msg, json.loads(raw[0]) if raw else None)
            added = db.execute('SELECT count(*) FROM media_sources').fetchone()[0] - before
            dirty = [r[0] for r in db.execute('SELECT id FROM entries WHERE index_dirty=1')]
        for pid in dirty:
            self.reindex(pid)
        return dict(new_media_sources=added, history_cursor_unchanged=True)

    def claim_media_task(self, stages=None, telegram=False):
        if self.meta('media_paused') == '1':
            return None
        now = time.time()
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            clauses = self._media_due_conditions(telegram)
            args = [now, now]
            if stages:
                clauses.append('t.stage IN (' + ','.join('?' for _ in stages) + ')')
                args += list(stages)
            else:
                # V5: 知识整理已迁移至 compiler.py，media_worker 不再执行旧 4B card 阶段
                clauses.append("t.stage != 'card'")
            # Downloads gate everything. Parsing stages are the content a collection needs
            # before it can be carded, so they run ahead of the (usually long) card backlog;
            # within one group the oldest queue time is served first.
            sql = ("SELECT t.* FROM media_tasks t WHERE " + ' AND '.join(clauses) +
                   " ORDER BY CASE WHEN t.stage IN ('download','probe') THEN 0"
                   "   WHEN t.stage!='card' THEN 1 ELSE 2 END,"
                   " COALESCE(NULLIF(t.first_at,0), t.id),"
                   " CASE t.stage WHEN 'frames' THEN 0 WHEN 'transcribe' THEN 1 WHEN 'ocr' THEN 2"
                   "   WHEN 'vision' THEN 3 WHEN 'card' THEN 4 ELSE 5 END,"
                   " t.id LIMIT 1")
            while row := db.execute(sql, args).fetchone():
                input_key = self.card_input_key(db, row['entry_id'] or row['object_key']) if row['stage'] == 'card' else ''
                changed = bool(row['input_key'] and row['input_key'] != input_key)
                attempts = 0 if changed else row['attempts']
                if attempts < MAX_AUTO_ATTEMPTS:
                    break
                reason = 'retry_limit'
                db.execute("UPDATE media_tasks SET state='failed',next_at=0,lease_until=0,lease_token='',updated=?,"
                           "state_reason=?,last_error=coalesce(last_error,?) WHERE id=?", (now, reason, reason, row['id']))
                if row['stage'] == 'download':
                    db.execute("UPDATE media_sources SET state='failed',last_error=coalesce(last_error,?) WHERE id=?",
                               (reason, row['object_key']))
                self.record_task_event(db, row['id'], row['stage'], row['object_key'], row['entry_id'], 'failed', None, reason)
            else:
                return None
            token = uuid4().hex
            db.execute("UPDATE media_tasks SET state='running',attempts=?,lease_until=?,lease_token=?,updated=?,"
                       "input_key=?,input_requeues=? WHERE id=?",
                       (attempts + 1, now + 7200, token, now, input_key,
                        0 if changed else row['input_requeues'], row['id']))
            self.record_task_event(db, row['id'], row['stage'], row['object_key'], row['entry_id'],
                                   'claimed', None, f"first_at={int(row['first_at'] or 0)}")
            return {**dict(row), 'attempts': attempts + 1, 'input_key': input_key, 'lease_token': token}

    def finish_media_task(self, task, error=None, blocked=False):
        now = time.time()
        with self.connect() as db:
            try:
                guard_media_write(db, (task['id'], task['lease_token']))
            except MediaLeaseLost:
                return None
            row = db.execute('SELECT * FROM media_tasks WHERE id=?', (task['id'],)).fetchone()
            seconds = max(0.0, now - float(row['updated'] or now))
            requeues = int(row['input_requeues'] or 0)
            attempts, key = row['attempts'], row['input_key']
            if blocked:
                state, reason, next_at = 'blocked', error, 0.0
            elif error:
                state = 'retry' if attempts < MAX_AUTO_ATTEMPTS else 'failed'
                reason = error
                next_at = now + min(3600, 30 * 2 ** min(attempts, 6)) if state == 'retry' else 0.0
            else:
                state, reason, next_at = 'done', '', 0.0
            if row['stage'] == 'card':
                current = self.card_input_key(db, row['entry_id'] or row['object_key'])
                if current != key:
                    key, next_at = current, 0.0
                    if requeues < MAX_INPUT_REQUEUES:
                        state, reason, attempts = 'pending', 'input_changed', 0
                        requeues += 1
                    else:
                        # Let editing settle, then consume the latest version with a fresh budget.
                        state, reason = 'retry', 'input_changed_cooldown'
                        attempts, requeues, next_at = 0, 0, now + INPUT_CHANGE_COOLDOWN
            db.execute("UPDATE media_tasks SET state=?,attempts=?,next_at=?,lease_until=0,lease_token='',last_error=?,updated=?,"
                       "done_at=?,state_reason=?,input_key=?,input_requeues=? WHERE id=?",
                       (state, 0 if state == 'done' else attempts, next_at, reason or None,
                        now, now if state == 'done' else None, (reason or '')[:80], key,
                        0 if state == 'done' else requeues, row['id']))
            self.record_task_event(db, row['id'], row['stage'], row['object_key'], row['entry_id'],
                                   state if state in ('done', 'retry', 'failed', 'blocked') else 'requeued',
                                   seconds, reason or '')
            if row['stage'] == 'download' and error:
                db.execute("UPDATE media_sources SET state=?,last_error=? WHERE id=?", (state, error, row['object_key']))
            return state

    #: Stages whose rows are timestamped evidence for one media object. ``card`` and
    #: ``probe`` write cards/metadata, not evidence, so they do not take a run token.
    EVIDENCE_STAGES = ('frames', 'ocr', 'transcribe', 'vision')

    @staticmethod
    def evidence_run_key(sha, stage):
        return f'evidence-run:{sha}:{stage}'

    def begin_evidence_run(self, sha, stage, reset=False):
        """Open (or resume) one recognition round and return its token.

        A round only becomes *current* when it finishes: rows written with a token stay
        inactive, so a failed or interrupted re-run never replaces the last good evidence.
        Resuming the same token reuses the segments that round already finished. ``reset``
        starts a fresh round (a different model or an explicit re-analysis); unfinished rows
        of an older attempt are left alone here and removed only after a round commits.
        """
        key = self.evidence_run_key(sha, stage)
        with self.connect() as db:
            guard_media_write(db)
            row = db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
            if row and not reset:
                return row[0]
            token = str(time.time_ns())
            db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', (key, token))
            db.execute('INSERT OR REPLACE INTO evidence_runs(sha256,stage,token,started,committed) '
                       'VALUES (?,?,?,?,NULL)', (sha, stage, token, time.time()))
        return token

    def commit_evidence_run(self, sha, stage, token):
        """Promote one finished round and retire every older round for this media/stage.

        The token must still be the current one: a re-analysis started while this round was
        running has already superseded it, and demoting the valid evidence then would leave
        the collection with nothing. Returns False in that case.
        """
        key = self.evidence_run_key(sha, stage)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            guard_media_write(db)
            current = db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
            if not current or current[0] != token:
                db.rollback()
                return False
            db.execute('UPDATE evidence_runs SET committed=? WHERE sha256=? AND stage=? AND token=?',
                       (time.time(), sha, stage, token))
            db.execute('UPDATE evidence SET active=0 WHERE sha256=? AND stage=? AND active=1', (sha, stage))
            db.execute('UPDATE evidence SET active=1 WHERE sha256=? AND stage=? AND run_token=?', (sha, stage, token))
            db.execute('DELETE FROM meta WHERE key=?', (key,))
            # Never-published rounds are not history; drop them so the table does not grow.
            db.execute("DELETE FROM evidence WHERE sha256=? AND stage=? AND active=0 AND run_token!='' "
                       "AND run_token NOT IN (SELECT token FROM evidence_runs WHERE sha256=? AND stage=? "
                       "AND committed IS NOT NULL)", (sha, stage, sha, stage))
            db.execute("DELETE FROM evidence_runs WHERE sha256=? AND stage=? AND committed IS NULL "
                       "AND token!=?", (sha, stage, token))
            self.queue_cards(db, sha)
        self.reindex_for_media(sha)
        return True

    def save_evidence(self, sha, stage, segments, token=''):
        """Persist raw recognition exactly as produced.

        With a run token the segment key is namespaced, so a newer round adds rows beside
        the current evidence instead of overwriting it; the previous round keeps serving
        cards, search and MCP until ``commit_evidence_run`` succeeds. Checkpoint rows stay
        inactive, so they cannot change the card input digest; the card is requested once
        when the round commits instead of after every segment.
        """
        with self.connect() as db:
            guard_media_write(db)
            for i, seg in enumerate(segments):
                key = str(seg.get('key', i))
                segment = f'{token}|{key}' if token else key
                db.execute('INSERT INTO evidence(sha256,stage,segment,start,end,text,data,created,run_token,active) '
                           'VALUES (?,?,?,?,?,?,?,?,?,?) '
                           'ON CONFLICT(sha256,stage,segment) DO UPDATE SET start=excluded.start,end=excluded.end,'
                           'text=excluded.text,data=excluded.data,created=excluded.created,run_token=excluded.run_token,'
                           'active=excluded.active',
                           (sha, stage, segment, seg.get('start'), seg.get('end'), seg['text'],
                            packed(seg.get('data', {})), time.time(), token, 0 if token else 1))
            if not token:
                self.queue_cards(db, sha)
        self.reindex_for_media(sha)

    def queue_cards(self, db, sha):
        """A finished recognition stage requests a card only when its inputs really changed.

        Previously every stage commit forced the card back to pending, which made a finished
        card run again after each reconcile pass. The digest comparison keeps a genuinely
        changed body, message edit, evidence round or card version visible while an unchanged
        one is left alone.
        """
        for r in db.execute('SELECT DISTINCT em.entry_id FROM entry_media em JOIN media_sources ms ON ms.id=em.source_id WHERE ms.sha256=?', (sha,)).fetchall():
            pid = r[0]
            self._queue_card_if_needed(db, pid, reason='evidence')

    def reindex_for_media(self, sha):
        with self.connect() as db:
            ids = [r[0] for r in db.execute('SELECT DISTINCT em.entry_id FROM entry_media em JOIN media_sources ms ON ms.id=em.source_id WHERE ms.sha256=?', (sha,))]
        for pid in ids:
            self.reindex(pid)

    def multimedia(self, db, pid):
        media = [dict(r) for r in db.execute('SELECT ms.*,em.album,em.position,em.role,mf.relative_path,mf.mime,mf.size,mf.metadata '
                 'FROM entry_media em JOIN media_sources ms ON ms.id=em.source_id LEFT JOIN media_files mf USING(sha256) '
                 'WHERE em.entry_id=? ORDER BY em.album,em.position,ms.id', (pid,))]
        for m in media:
            m['descriptor'] = json.loads(m['descriptor'])
            m['metadata'] = json.loads(m['metadata'] or '{}')
            m['file_url'] = '/media/' + m['sha256'] if m['sha256'] and not m['metadata'].get('cache_removed') else None
            acquisition = m['descriptor'].get('acquisition', {})
            if acquisition:
                m['pipeline_status'] = acquisition.get('status', 'pending')
                tasks = [dict(r) for r in db.execute('SELECT stage,state,last_error FROM media_tasks WHERE object_key=? OR (stage=\'card\' AND object_key=?)', (m['sha256'] or '', pid))]
                parsing = [t for t in tasks if t['stage'] != 'card']
                failed = [t for t in parsing if t['state'] in ('blocked', 'failed', 'retry')]
                card_task = next((t for t in tasks if t['stage'] == 'card'), None)
                if failed:
                    m['pipeline_status'] = 'parse_failed'
                elif parsing and all(t['state'] == 'done' for t in parsing):
                    m['pipeline_status'] = 'knowledge_store_failed' if card_task and card_task['state'] in ('blocked', 'failed', 'retry') else 'knowledge_pending'
                    kc = db.execute('SELECT content FROM knowledge_cards WHERE entry_id=?', (pid,)).fetchone()
                    if card_task and card_task['state'] == 'done' and kc:
                        content = json.loads(kc[0])
                        m['pipeline_status'] = 'complete' if content.get('method') == 'local_model_with_evidence' and not content.get('model_error') else 'parse_failed'
                m['pipeline_tasks'] = tasks
        evidence = [{**dict(r), 'data': json.loads(r['data'])} for r in db.execute(
            'SELECT ev.*,min(em.position) AS media_position,min(em.album) AS media_album '
            f'{ACTIVE_EVIDENCE_JOIN} {EVIDENCE_ORDER}', (pid,))]
        # Superseded rounds stay readable for audit, but are never part of current knowledge.
        history = db.execute('SELECT count(*) FROM evidence ev JOIN media_sources ms USING(sha256) '
                             'JOIN entry_media em ON em.source_id=ms.id WHERE em.entry_id=? AND ev.active=0',
                             (pid,)).fetchone()[0]
        card = db.execute('SELECT content,updated FROM knowledge_cards WHERE entry_id=?', (pid,)).fetchone()
        ann = db.execute('SELECT * FROM annotations WHERE entry_id=?', (pid,)).fetchone()
        manual = dict(ann) if ann else dict(notes='', categories=None, tags=None)
        for kind in ('categories', 'tags'):
            manual[kind] = json.loads(manual[kind]) if manual[kind] is not None else None
        auto = {kind: [r[0] for r in db.execute('SELECT name FROM labels WHERE entry_id=? AND kind=? ORDER BY name', (pid, kind))] for kind in ('categories', 'tags')}
        return dict(media=media, evidence=evidence, knowledge_card=json.loads(card[0]) if card else None,
                    manual=manual, auto_labels=auto, history_evidence=history,
                    detail_url='http://127.0.0.1:8765/collection/' + pid)

    def _source_evidence_page(self, db, pid, evidence_ids, offset):
        where = ACTIVE_EVIDENCE_JOIN + " AND trim(ev.text, ?)<>''"
        args = [pid, EVIDENCE_WHITESPACE]
        if evidence_ids is not None:
            ids = list(dict.fromkeys(evidence_ids))
            where += ' AND ev.id IN (SELECT value FROM json_each(?))'
            args.append(json.dumps(ids[:50]))
        rows = [dict(row) for row in db.execute(
            f'SELECT ev.id,ev.stage,ev.text,ev.start,ev.end {where} {EVIDENCE_ORDER} LIMIT 2 OFFSET ?',
            [*args, offset])]
        total = db.execute(f'SELECT count(DISTINCT ev.id) {where}', args).fetchone()[0]
        end = offset + len(rows)
        page = dict(total=total, returned=len(rows), offset=offset, truncated=end < total,
                    next_offset=end if end < total else None)
        if evidence_ids is not None and len(ids) > 50:
            page['requested_ids_capped'] = True
        return rows, page

    def evidence_history(self, pid):
        """Read-only view of evidence a finished re-run superseded; never fed to cards or search.

        Rows from a round that was started but never committed are not history and are excluded.
        """
        with self.connect() as db:
            rows = db.execute("SELECT ev.id,ev.sha256,ev.stage,ev.segment,ev.start,ev.end,ev.text,ev.data,ev.created "
                              "FROM evidence ev JOIN media_sources ms USING(sha256) JOIN entry_media em ON em.source_id=ms.id "
                              "WHERE em.entry_id=? AND ev.active=0 AND (ev.run_token='' OR ev.run_token IN ("
                              "SELECT r.token FROM evidence_runs r WHERE r.sha256=ev.sha256 AND r.stage=ev.stage "
                              "AND r.committed IS NOT NULL)) ORDER BY ev.stage,ev.created,ev.id", (pid,)).fetchall()
        return [{**dict(r), 'data': json.loads(r['data'])} for r in rows]

    def effective_labels(self, db, pid, content):
        """读取收藏标签（兼容新旧数据库结构，不依赖已退役的 auto_labels 表）。"""
        ann = db.execute('SELECT categories,tags FROM annotations WHERE entry_id=?', (pid,)).fetchone()
        result = {}
        for i, kind in enumerate(('categories', 'tags')):
            stored = [r[0] for r in db.execute(
                "SELECT name FROM labels WHERE entry_id=? AND kind=? ORDER BY name",
                (pid, kind))]
            auto = sorted(set(content.get(kind, []) + stored))
            result[kind] = json.loads(ann[i]) if ann and ann[i] is not None else auto
        return result

    def extra_docs(self, db, pid, labels):
        docs = []
        card_row = db.execute('SELECT content FROM knowledge_cards WHERE entry_id=?', (pid,)).fetchone()
        card_content = json.loads(card_row[0]) if card_row else {}
        # Speech is indexed with the spelling grounded by OCR/body (see terminology.py); the raw
        # transcript stays in the evidence table and in the full-text corpus of the entry.
        fixes = {}
        for item in card_content.get('term_corrections') or []:
            if isinstance(item, dict) and item.get('evidence_id') and item.get('original'):
                fixes.setdefault(item['evidence_id'], []).append(item)
        for r in db.execute('SELECT DISTINCT ev.id,ev.text FROM evidence ev JOIN media_sources ms USING(sha256) '
                            'JOIN entry_media em ON em.source_id=ms.id WHERE em.entry_id=? AND ev.active=1', (pid,)):
            docs.append((pid, 'evidence', r['id'], '', indexed(r['text']), indexed(labels)))
        ann = db.execute('SELECT notes FROM annotations WHERE entry_id=?', (pid,)).fetchone()
        if card_row or ann:
            content = card_content
            # Raw OCR/transcripts already have their own rows; JSON keys and every
            # repeated key_point must not masquerade as one highly relevant passage.
            card_projects = [p for p in content.get('projects') or [] if p.get('name')]
            projects = '\n'.join(f"{p.get('name','')} {p.get('summary','')} {' '.join(p.get('features') or [])} {' '.join(p.get('use_cases') or [])} {p.get('stars','')}"
                                 for p in card_projects)
            methods = '\n'.join(f"{m.get('name','')} {m.get('text','')} {' '.join(m.get('steps') or [])} {' '.join(m.get('tools') or [])}"
                                for m in content.get('methods') or [])
            claims = '\n'.join(f"{c.get('name','')} {c.get('text','')}" for c in content.get('claims') or [])
            text = '\n'.join([content.get('summary', ''), '\n'.join(p.get('text', '') for p in content.get('model_steps', [])),
                              projects, methods, claims])
            docs.append((pid, 'knowledge', -1, '', indexed(text + '\n' + (ann[0] if ann else '')), indexed(labels)))
            for i, project in enumerate(card_projects):
                body = '\n'.join([project.get('summary') or '', ' '.join(project.get('features') or []),
                                  ' '.join(project.get('use_cases') or []), project.get('stars') or '',
                                  project.get('url') or ''])
                docs.append((pid, 'knowledge_project', i, indexed(project.get('name') or ''),
                             indexed(body), indexed(labels)))
        return docs

    def annotate(self, pid, notes, categories=None, tags=None):
        self.get(pid)
        if len(notes) > 100000 or any(v is not None and (len(v) > 100 or any(not isinstance(x, str) or len(x) > 100 for x in v)) for v in (categories, tags)):
            raise ValueError('备注或标签过长')
        with self.connect() as db:
            db.execute('INSERT INTO annotations VALUES (?,?,?,?,?) ON CONFLICT(entry_id) DO UPDATE SET notes=excluded.notes,categories=excluded.categories,tags=excluded.tags,updated=excluded.updated',
                       (pid, notes, packed(categories) if categories is not None else None, packed(tags) if tags is not None else None, time.time()))
            db.execute('UPDATE entries SET index_dirty=1 WHERE id=?', (pid,))
            # 人工备注或标签变更后，将收藏同步排入 V5 知识整理队列。
            self._queue_card_if_needed(db, pid, reason='annotate')
        self.reindex(pid)

    def multimedia_status(self):
        with self.connect() as db:
            tasks = [dict(r) for r in db.execute("SELECT * FROM media_tasks WHERE state!='done' AND NOT EXISTS(SELECT 1 FROM meta a WHERE a.key='alias:'||media_tasks.entry_id) ORDER BY CASE state WHEN 'running' THEN 0 WHEN 'blocked' THEN 1 WHEN 'failed' THEN 2 ELSE 3 END,id LIMIT 200")]
            for task in tasks:
                task.pop('lease_token', None)
                if not task['entry_id']:
                    related = db.execute('SELECT em.entry_id FROM entry_media em JOIN media_sources ms ON ms.id=em.source_id WHERE ms.sha256=? LIMIT 1', (task['object_key'],)).fetchone()
                    task['entry_id'] = related[0] if related else None
            now_ts = time.time()
            # 复用当前数据库连接读取暂停标记
            paused_row = db.execute("SELECT value FROM meta WHERE key='media_paused'").fetchone()
            paused = bool(paused_row and paused_row[0] == '1')
            due_by_stage = {}
            if not paused:
                due = ' AND '.join(self._media_due_conditions())
                for row in db.execute(
                    "SELECT t.stage,count(*) n,min(CASE t.state WHEN 'running' THEN t.lease_until "
                    "WHEN 'retry' THEN max(t.updated,t.next_at) ELSE t.updated END) ready_since "
                    "FROM media_tasks t WHERE t.attempts<? AND " + due + " GROUP BY t.stage",
                    (MAX_AUTO_ATTEMPTS, now_ts, now_ts),
                ):
                    due_by_stage[row['stage']] = dict(count=row['n'], oldest_seconds=round(max(0, now_ts-row['ready_since']), 1))
            waits = {}
            for r in db.execute("SELECT stage, min(COALESCE(NULLIF(first_at,0),updated)) f FROM media_tasks "
                                "WHERE state IN ('pending','retry') GROUP BY stage"):
                waits[r['stage']] = round(max(0.0, now_ts - (r['f'] or now_ts)), 1)
            oldest = db.execute("SELECT min(COALESCE(NULLIF(first_at,0),updated)) FROM media_tasks "
                                "WHERE state IN ('pending','retry')").fetchone()[0]
            metrics = dict(
                pending=db.execute("SELECT count(*) FROM media_tasks WHERE state='pending'").fetchone()[0],
                running=db.execute("SELECT count(*) FROM media_tasks WHERE state='running'").fetchone()[0],
                oldest_wait_seconds=round(max(0.0, now_ts - oldest), 1) if oldest else 0,
                waits_by_stage=waits,
                claimable=sum(row['count'] for row in due_by_stage.values()),
                claimable_oldest_seconds=max((row['oldest_seconds'] for row in due_by_stage.values()), default=0),
                claimable_by_stage=due_by_stage,
                completed_24h=db.execute("SELECT count(*) FROM media_tasks WHERE state='done' AND done_at>?", (now_ts - 86400,)).fetchone()[0],
                failed_24h=db.execute("SELECT count(*) FROM media_tasks WHERE state='failed' AND updated>?", (now_ts - 86400,)).fetchone()[0],
                # Cards that first appeared in the window, rather than the same row being rewritten.
                # Legacy cards whose digest was backfilled are excluded: they were rebuilt from an
                # existing card, not newly produced.
                new_cards_24h=db.execute("SELECT count(*) FROM knowledge_cards WHERE created>? AND "
                                         "json_extract(content,'$.method')='local_model_with_evidence' AND "
                                         "json_extract(content,'$.model_error') IS NULL AND "
                                         "coalesce(json_extract(content,'$.input_digest_basis'),'')!='legacy_backfill'",
                                         (now_ts - 86400,)).fetchone()[0],
                failures=[dict(r) for r in db.execute("SELECT last_error, count(*) AS n FROM media_tasks "
                                                     "WHERE state IN ('failed','blocked') AND last_error IS NOT NULL "
                                                     "GROUP BY last_error ORDER BY n DESC LIMIT 5")],
            )
            return dict(paused=paused, counts={r[0]: r[1] for r in db.execute("SELECT state,count(*) FROM media_tasks WHERE NOT EXISTS(SELECT 1 FROM meta a WHERE a.key='alias:'||media_tasks.entry_id) GROUP BY state")},
                        tasks=tasks, metrics=metrics,
                        files=db.execute('SELECT count(*) FROM media_files').fetchone()[0], bytes=db.execute("SELECT coalesce(sum(size),0) FROM media_files WHERE json_extract(metadata,'$.cache_removed') IS NULL").fetchone()[0],
                        released_cache_bytes=db.execute("SELECT coalesce(sum(size),0) FROM media_files WHERE json_extract(metadata,'$.cache_removed') IS NOT NULL").fetchone()[0],
                        evidence=db.execute('SELECT count(*) FROM evidence').fetchone()[0], cards=db.execute('SELECT count(*) FROM knowledge_cards').fetchone()[0])

    @staticmethod
    def _new_run_token(db, sha, stage):
        """A fresh round inside a caller's transaction; earlier unfinished rows stay until a commit."""
        token = str(time.time_ns())
        db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',
                   (MultimediaStore.evidence_run_key(sha, stage), token))
        db.execute('INSERT OR REPLACE INTO evidence_runs(sha256,stage,token,started,committed) '
                   'VALUES (?,?,?,?,NULL)', (sha, stage, token, time.time()))
        return token

    @staticmethod
    def _body_text(content):
        if not content:
            return ''
        try:
            return (json.loads(content) or {}).get('text') or ''
        except (TypeError, ValueError):
            return ''

    def _queue_card_if_needed(self, db, pid, force=False, reason=''):
        """V5: 将收藏排入 DeepSeek 笔记编译队列，不再创建旧版 4B card 媒体任务。"""
        has_notes = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='notes'").fetchone()
        if not has_notes:
            return False
        now = time.time()
        row = db.execute("SELECT state FROM notes WHERE entry_id=?", (pid,)).fetchone()
        if row and row['state'] == 'running':
            return False
        if row and row['state'] == 'done' and not force and reason not in ('evidence', 'body_refresh', 'annotate'):
            return False
        db.execute(
            """INSERT INTO notes(entry_id, state, attempts, next_at, last_error, created, updated)
               VALUES (?, 'pending', 0, 0, '', ?, ?)
               ON CONFLICT(entry_id) DO UPDATE SET state='pending', attempts=0, next_at=0, last_error='', updated=excluded.updated""",
            (pid, now, now),
        )
        return True

    def redownload_missing_media(self, pid: str) -> int:
        """重新排队下载旧版本曾被清理掉播放缓存的原始视频。"""
        with self.connect() as db:
            rows = db.execute(
                """SELECT ms.id, mf.sha256, mf.metadata FROM entry_media em
                   JOIN media_sources ms ON ms.id=em.source_id
                   JOIN media_files mf ON mf.sha256=ms.sha256
                   WHERE em.entry_id=?""",
                (pid,),
            ).fetchall()
            queued = 0
            now = time.time()
            for r in rows:
                meta = json.loads(r['metadata'] or '{}')
                if not meta.get('cache_removed'):
                    continue
                db.execute(
                    """UPDATE media_tasks SET state='pending', attempts=0, next_at=0, last_error=NULL, updated=?
                       WHERE stage='download' AND object_key=? AND state!='running'""",
                    (now, str(r['id'])),
                )
                queued += 1
            return queued

    def queue_text_card(self, db, pid, min_chars=80, force=False, reason='text'):
        """Text-only collections still get a knowledge card; empty captions do not."""
        if db.execute('SELECT 1 FROM entry_media WHERE entry_id=? LIMIT 1', (pid,)).fetchone():
            return False
        row = db.execute('SELECT content FROM entries WHERE id=?', (pid,)).fetchone()
        text = self._body_text(row[0]) if row else ''
        # Same measure as the backfill query (trimmed length), so both paths accept the same post.
        if len(text.strip()) < min_chars:
            return False
        return self._queue_card_if_needed(db, pid, force=force, reason=reason)

    def queue_text_cards(self, limit=10, force=False):
        """Backfill cards for older text-only collections; bounded so a run stays predictable.

        This is an explicit repair command: it queues collections without a card (or with an
        outdated one when ``force`` is set) and never revives a task that already ended failed.
        """
        limit = max(1, min(int(limit), 200))
        with self.connect() as db:
            ids = [r[0] for r in db.execute(
                "SELECT e.id FROM entries e WHERE e.content IS NOT NULL "
                "AND NOT EXISTS(SELECT 1 FROM entry_media em WHERE em.entry_id=e.id) "
                "AND NOT EXISTS(SELECT 1 FROM knowledge_cards k WHERE k.entry_id=e.id) "
                "AND NOT EXISTS(SELECT 1 FROM meta a WHERE a.key='alias:'||e.id OR a.key='hidden:'||e.id) "
                "AND length(trim(coalesce(json_extract(e.content,'$.text'),'')))>=80 "
                "AND NOT EXISTS(SELECT 1 FROM media_tasks mt WHERE mt.stage='card' AND mt.object_key=e.id "
                "AND mt.state IN ('pending','running','retry')) "
                "ORDER BY e.created DESC LIMIT ?", (limit,))]
            queued = [pid for pid in ids if self._enqueue_card(db, pid, reason='backfill', force=force)]
        return dict(queued=len(queued), entry_ids=queued, media_stages_touched=[])

    def frame_reference(self, sha):
        """Digest of the current frame filenames; OCR/vision checkpoints belong to one frame set."""
        with self.connect() as db:
            rows = db.execute("SELECT data FROM evidence WHERE sha256=? AND stage='frames' AND active=1",
                              (sha,)).fetchall()
        names = []
        for row in rows:
            names.extend(frame.get('filename') for frame in (json.loads(row[0]).get('frames') or []))
        return hashlib.sha256('\n'.join(sorted(str(name) for name in names)).encode()).hexdigest()

    def queue_reasr(self, pid):
        """Re-run speech recognition from the retained audio only; no download or frame work."""
        from .analysis import audio_file
        entry = self.get(pid)
        shas = [m['sha256'] for m in entry['media']
                if m.get('sha256') and (m.get('metadata') or {}).get('has_audio')]
        ready = [sha for sha in shas if audio_file(sha).is_file()]
        if not ready:
            raise ValueError('没有可用的压缩音轨：请先补传原件，或用“重新解析全部媒体”恢复视频')
        with self.connect() as db:
            for sha in ready:
                # A new recognition round replaces the transcript only after it succeeds;
                # until then every reader keeps the previous valid transcript.
                self._new_run_token(db, sha, 'transcribe')
                self.queue_stage(db, 'transcribe', sha, pid, refresh=True)
            self._queue_card_if_needed(db, pid, force=True, reason='reasr')
            db.execute('UPDATE entries SET index_dirty=1 WHERE id=?', (pid,))
        return dict(queued=len(ready), media=ready)

    def retry_media(self, pid=None, reanalyze=False):
        with self.connect() as db:
            if pid:
                keys = [r[0] for r in db.execute('SELECT DISTINCT ms.sha256 FROM entry_media em JOIN media_sources ms ON ms.id=em.source_id WHERE em.entry_id=? AND ms.sha256 IS NOT NULL', (pid,))]
                db.execute("UPDATE media_tasks SET state='pending',attempts=0,next_at=0,last_error=NULL WHERE entry_id=? AND stage!='card' AND state IN ('blocked','failed','retry')", (pid,))
                for sha in keys:
                    db.execute("UPDATE media_tasks SET state='pending',attempts=0,next_at=0,last_error=NULL WHERE object_key=? AND stage!='card' AND state IN ('blocked','failed','retry')", (sha,))
                    if reanalyze:
                        metadata = db.execute('SELECT metadata FROM media_files WHERE sha256=?', (sha,)).fetchone()
                        if metadata and json.loads(metadata[0]).get('cache_removed'):
                            db.execute("UPDATE media_tasks SET state='pending',attempts=0,next_at=0,last_error=NULL WHERE stage='download' AND object_key IN (SELECT cast(id AS TEXT) FROM media_sources WHERE sha256=?)", (sha,))
                        db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)', ('reanalyze:' + sha, str(time.time())))
                        db.execute("UPDATE media_tasks SET state='pending',attempts=0,next_at=0,last_error=NULL WHERE object_key=? AND stage NOT IN ('download','card') AND state!='running'", (sha,))
                        for stage in ('frames', 'ocr', 'transcribe', 'vision'):
                            if db.execute("SELECT 1 FROM media_tasks WHERE stage=? AND object_key=? AND state='running'",
                                          (stage, sha)).fetchone():
                                continue
                            self._new_run_token(db, sha, stage)
                self._queue_card_if_needed(db, pid, force=True, reason='retry')
            else:
                db.execute("UPDATE media_tasks SET state='pending',attempts=0,next_at=0,last_error=NULL WHERE stage!='card' AND state IN ('blocked','failed','retry')")
