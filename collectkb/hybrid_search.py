"""拾藏 V5 混合检索引擎：细粒度段落分块 + SQLite FTS5 BM25 + 本地 qwen3-embedding 向量 RRF。

核心特点：
- 单一事实源：段落文本、FTS5 索引与 float16 向量 BLOB 全部存储在 SQLite 中，不依赖外部服务或易碎同步。
- 高效：240~5,000 条收藏下，numpy float16 矩阵点积仅需数毫秒，且内存矩阵按版本自动刷新。
- 容错：若本地 Ollama 暂不可用，自动平滑退化为 FTS5 BM25 检索，永不中断搜索和 Agent 调用。
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from typing import Any

import httpx
import numpy as np

from .config import settings
from .search import indexed, normalized, query_terms
from .v5_schema import VISIBLE_ENTRY_SQL, has_ai_visible_column, is_entry_hidden_or_alias
from .web_fetch import is_douyin_url

DOUYIN_URL_SQL = (
    "(lower(e.url) LIKE 'http://douyin.com/%' OR lower(e.url) LIKE 'https://douyin.com/%' "
    "OR lower(e.url) LIKE 'http://www.douyin.com/%' OR lower(e.url) LIKE 'https://www.douyin.com/%' "
    "OR lower(e.url) LIKE 'http://v.douyin.com/%' OR lower(e.url) LIKE 'https://v.douyin.com/%')"
)


def classify_source_kind(entry_id: str, url: str) -> str:
    """统一条目来源分类（SQL 筛选、Web 展示、CLI 与 MCP 共用）。"""
    eid = str(entry_id or "")
    if eid.startswith("tg:"):
        return "telegram"
    if eid.startswith("upload:"):
        return "upload"
    if eid.startswith("note:"):
        return "note"
    if eid.startswith("link:"):
        return "douyin" if is_douyin_url(url) else "external"
    return "x"

OLLAMA_EMBED_URL = "http://127.0.0.1:11434/api/embed"
DEFAULT_EMBED_MODEL = "qwen3-embedding:0.6b"
QUERY_INSTRUCT = "Instruct: Retrieve relevant personal saved notes, bookmarks, tutorials and tools\nQuery: "

_TS_RE = re.compile(r"\[(\d{1,2}):(\d{2})\]")
_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$", re.M)

_MATRIX_LOCK = threading.Lock()
_MATRIX_CACHE: dict[str, Any] = {
    "db_path": "",
    "sig": None,
    "chunk_ids": [],
    "entry_ids": [],
    "mat": None,
}


def embed_model_name() -> str:
    return str(settings().get("embed_model") or DEFAULT_EMBED_MODEL).strip()


def _parse_ts_seconds(text: str) -> float | None:
    m = _TS_RE.search(text or "")
    if not m:
        return None
    return float(int(m.group(1)) * 60 + int(m.group(2)))


def _split_long_text(text: str, size: int = 750, overlap: int = 120) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    out = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            # 优先在换行或句末切分
            cut = max(text.rfind("\n", start + size // 2, end), text.rfind("。", start + size // 2, end))
            if cut > start + size // 3:
                end = cut + 1
        chunk = text[start:end].strip()
        if chunk:
            out.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return out


def _split_markdown_sections(markdown: str) -> list[tuple[str, str]]:
    """按 ## / ### 标题切分 Markdown 笔记，保留局部段落上下文。"""
    md = (markdown or "").strip()
    if not md:
        return []
    matches = list(_HEADING_RE.finditer(md))
    if not matches:
        return [("", ch) for ch in _split_long_text(md, 800, 120)]
    sections: list[tuple[str, str]] = []
    if matches[0].start() > 20:
        preamble = md[: matches[0].start()].strip()
        for ch in _split_long_text(preamble, 800, 120):
            sections.append(("", ch))
    for i, m in enumerate(matches):
        heading = m.group(2).strip()
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        sec_text = md[body_start:body_end].strip()
        if not sec_text:
            continue
        for ch in _split_long_text(sec_text, 850, 120):
            sections.append((heading, ch))
    return sections


def _merge_transcript_windows(rows: list[sqlite3.Row], window_chars: int = 700) -> list[tuple[float | None, str]]:
    """将零碎语音转写按时间顺序合并为带起始时间戳的可检索段落。"""
    windows: list[tuple[float | None, str]] = []
    buf: list[str] = []
    start_sec: float | None = None
    total = 0
    for r in rows:
        t = (r["text"] or "").strip()
        if not t:
            continue
        if start_sec is None:
            start_sec = r["start"]
        buf.append(t)
        total += len(t) + 1
        if total >= window_chars:
            windows.append((start_sec, " ".join(buf)))
            buf, start_sec, total = [], None, 0
    if buf:
        windows.append((start_sec, " ".join(buf)))
    return windows


def _embed_texts(texts: list[str], timeout: float = 90.0) -> np.ndarray | None:
    """调用本地 Ollama 批量计算归一化向量；服务不可用时返回 None。"""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    model = embed_model_name()
    vecs: list[list[float]] = []
    batch_size = 24
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            for i in range(0, len(texts), batch_size):
                batch = [t[:1600] for t in texts[i : i + batch_size]]
                r = client.post(OLLAMA_EMBED_URL, json={"model": model, "input": batch})
                r.raise_for_status()
                embs = r.json().get("embeddings") or []
                if len(embs) != len(batch):
                    return None
                vecs.extend(embs)
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms
    except Exception:
        return None


def _build_entry_chunks(db: sqlite3.Connection, entry_id: str) -> list[dict]:
    """为单条收藏构建所有待索引段落（笔记优先，同时保留原文、字幕、画面与精选 OCR）。"""
    e = db.execute("SELECT id, url, title, content FROM entries WHERE id=?", (entry_id,)).fetchone()
    if not e:
        return []
    content = json.loads(e["content"] or "{}")
    note = db.execute(
        "SELECT title_zh, content_type, summary, tags, entities, markdown, state FROM notes WHERE entry_id=?",
        (entry_id,),
    ).fetchone()

    raw_title = (e["title"] or "").strip()
    title_zh = (note["title_zh"] if note and note["title_zh"] else raw_title).strip()
    tags = json.loads(note["tags"]) if note and note["tags"] else []
    entities = json.loads(note["entities"]) if note and note["entities"] else []

    chunks: list[dict] = []
    ordinal = 0

    def add(kind: str, text: str, heading: str = "", start_sec: float | None = None):
        nonlocal ordinal
        clean = (text or "").strip()
        if len(clean) < 4:
            return
        h = hashlib.sha256(f"{kind}|{heading}|{clean}".encode("utf-8")).hexdigest()[:24]
        chunks.append(
            {
                "entry_id": entry_id,
                "chunk_kind": kind,
                "ordinal": ordinal,
                "start_sec": start_sec,
                "heading": heading[:120],
                "text": clean[:2400],
                "content_hash": h,
            }
        )
        ordinal += 1

    # 1. 核心概览段（中文标题 + 原标题 + 摘要 + 标签 + 实体）
    if note and note["state"] == "done" and (note["summary"] or note["markdown"]):
        head_lines = [title_zh]
        if raw_title and raw_title != title_zh:
            head_lines.append(raw_title)
        if note["summary"]:
            head_lines.append(note["summary"])
        if tags:
            head_lines.append("标签：" + "、".join(str(t) for t in tags))
        if entities:
            head_lines.append("工具与实体：" + "、".join(str(x) for x in entities))
        add("summary", "\n".join(head_lines), heading="概览")

        # 2. 笔记细粒度分段（保留标题上下文与时间戳）
        for heading, sec_text in _split_markdown_sections(note["markdown"]):
            ts = _parse_ts_seconds(sec_text) or _parse_ts_seconds(heading)
            prefix = f"{title_zh} · {heading}\n" if title_zh and heading else f"{title_zh}\n"
            add("note", prefix + sec_text, heading=heading, start_sec=ts)
    else:
        # 尚未完成 V5 编译时，使用原正文与旧卡片摘要过渡，确保新收藏入库即可搜
        old_card = None
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='knowledge_cards'").fetchone():
            old_card = db.execute("SELECT content FROM knowledge_cards WHERE entry_id=?", (entry_id,)).fetchone()
        old_sum = ""
        if old_card:
            try:
                old_sum = (json.loads(old_card["content"] or "{}").get("summary") or "").strip()
            except Exception:
                pass
        body_head = (content.get("text") or "").strip()[:900]
        add("summary", "\n".join(x for x in (raw_title, old_sum, body_head) if x), heading="概览")

    # 3. 原始作者正文（确保原文专有名词、链接、代码片段 100% 可搜）
    body = (content.get("text") or "").strip()
    if body:
        for ch in _split_long_text(body[:12000], 900, 120):
            add("body", f"{title_zh}\n{ch}" if title_zh else ch, heading="原文")

    # 3.5 个人附注 / 收录批注（复用 annotations 表，确保手写附注可检索）
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='annotations'").fetchone():
        ann_row = db.execute("SELECT notes FROM annotations WHERE entry_id=?", (entry_id,)).fetchone()
        ann_text = (ann_row[0] or "").strip() if ann_row else ""
        if ann_text:
            for ch in _split_long_text(ann_text[:4000], 800, 100):
                add("annotation", f"{title_zh}\n{ch}" if title_zh else ch, heading="个人附注")

    # 4. 视频语音转写与关键画面观察
    shas = [
        r[0]
        for r in db.execute(
            """SELECT DISTINCT ms.sha256 FROM entry_media em
               JOIN media_sources ms ON ms.id=em.source_id
               WHERE em.entry_id=? AND ms.sha256 IS NOT NULL""",
            (entry_id,),
        )
    ]
    if shas:
        ph = ",".join("?" for _ in shas)
        tr_rows = db.execute(
            f"SELECT start, text FROM evidence WHERE sha256 IN ({ph}) AND stage='transcribe' AND active=1 AND TRIM(text)!='' ORDER BY COALESCE(start,0), id",
            shas,
        ).fetchall()
        for start_sec, win_text in _merge_transcript_windows(tr_rows, 750)[:12]:
            add("transcript", f"{title_zh}\n{win_text}" if title_zh else win_text, heading="语音字幕", start_sec=start_sec)

        vis_rows = db.execute(
            f"SELECT start, text FROM evidence WHERE sha256 IN ({ph}) AND stage='vision' AND active=1 AND TRIM(text)!='' ORDER BY COALESCE(start,0), id",
            shas,
        ).fetchall()
        for start_sec, win_text in _merge_transcript_windows(vis_rows, 700)[:8]:
            add("vision", f"{title_zh}\n{win_text}" if title_zh else win_text, heading="画面观察", start_sec=start_sec)

        # 无转写或纯图时补充去重 OCR 片段（避免大量重复录屏菜单污染索引）
        if not tr_rows:
            ocr_rows = db.execute(
                f"SELECT start, text FROM evidence WHERE sha256 IN ({ph}) AND stage='ocr' AND active=1 AND TRIM(text)!='' ORDER BY COALESCE(start,0), id",
                shas,
            ).fetchall()
            seen_prefix: set[str] = set()
            ocr_count = 0
            for r in ocr_rows:
                txt = re.sub(r"\s+", " ", (r["text"] or "").strip())
                if len(txt) < 15 or txt[:100] in seen_prefix:
                    continue
                seen_prefix.add(txt[:100])
                add("ocr", txt[:900], heading="画面文字", start_sec=r["start"])
                ocr_count += 1
                if ocr_count >= 5:
                    break

    return chunks


def index_entry(store, entry_id: str, compute_embeddings: bool = True) -> dict:
    """为单条收藏增量更新 search_chunks、search_fts 和本地向量（复用未变化段落的已有向量）。"""
    model = embed_model_name()

    def _should_exclude(db: sqlite3.Connection) -> bool:
        if is_entry_hidden_or_alias(db, entry_id)[0] is not None:
            return True
        nrow = db.execute("SELECT state FROM notes WHERE entry_id=?", (entry_id,)).fetchone()
        return bool(nrow and nrow["state"] == "skipped")

    def read_vectors(db: sqlite3.Connection) -> dict[str, bytes]:
        return {
            r["content_hash"]: r["embedding"]
            for r in db.execute(
                "SELECT content_hash, embedding FROM search_chunks WHERE entry_id=? AND embed_model=? AND embedding IS NOT NULL",
                (entry_id, model),
            )
        }

    vectors = {}
    if compute_embeddings:
        with store.connect() as db:
            if _should_exclude(db):
                chunks = []
            else:
                chunks = _build_entry_chunks(db, entry_id)
                vectors = read_vectors(db)
        missing = {c["content_hash"]: c["text"] for c in chunks if c["content_hash"] not in vectors}
        if missing:
            arr = _embed_texts(list(missing.values()))
            if arr is not None and len(arr) == len(missing):
                vectors.update((h, v.tobytes()) for h, v in zip(missing, arr.astype(np.float16)))

    embedded_count = 0
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if _should_exclude(db):
            db.execute("DELETE FROM search_fts WHERE entry_id=?", (entry_id,))
            db.execute("DELETE FROM search_chunks WHERE entry_id=?", (entry_id,))
            invalidate_matrix_cache()
            return {"entry_id": entry_id, "chunks": 0, "embedded": 0}
        # 推理期间笔记或索引可能已更新，只写当前分段，并优先复用并发写入的同模型向量。
        chunks = _build_entry_chunks(db, entry_id)
        vectors.update(read_vectors(db))
        now = time.time()
        db.execute("DELETE FROM search_fts WHERE entry_id=?", (entry_id,))
        db.execute("DELETE FROM search_chunks WHERE entry_id=?", (entry_id,))
        for c in chunks:
            blob = vectors.get(c["content_hash"])
            em = model if blob is not None else ""
            if blob is not None:
                embedded_count += 1
            cur = db.execute(
                """INSERT INTO search_chunks(entry_id,chunk_kind,ordinal,start_sec,heading,text,content_hash,embed_model,embedding,updated)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (c["entry_id"], c["chunk_kind"], c["ordinal"], c["start_sec"], c["heading"],
                 c["text"], c["content_hash"], em, blob, now),
            )
            cid = cur.lastrowid
            db.execute(
                "INSERT INTO search_fts(chunk_id,entry_id,chunk_kind,tokens) VALUES (?,?,?,?)",
                (cid, c["entry_id"], c["chunk_kind"], indexed(c["text"])),
            )
    invalidate_matrix_cache()
    return {"entry_id": entry_id, "chunks": len(chunks), "embedded": embedded_count}


def index_all(store, compute_embeddings: bool = True, only_missing: bool = False) -> dict:
    """全量或增量补齐所有收藏的分块与向量索引。"""
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        excluded_sql = (
            f"SELECT e.id FROM entries e LEFT JOIN notes n ON n.entry_id=e.id "
            f"WHERE (NOT ({VISIBLE_ENTRY_SQL})) OR n.state='skipped'"
        )
        db.execute(f"DELETE FROM search_fts WHERE entry_id IN ({excluded_sql})")
        db.execute(f"DELETE FROM search_chunks WHERE entry_id IN ({excluded_sql})")
        if only_missing:
            ids = [
                r[0]
                for r in db.execute(
                    f"""SELECT e.id FROM entries e
                        LEFT JOIN notes n ON n.entry_id=e.id
                        WHERE {VISIBLE_ENTRY_SQL}
                          AND COALESCE(n.state,'pending') != 'skipped'
                          AND (NOT EXISTS (
                                   SELECT 1 FROM search_chunks sc
                                   WHERE sc.entry_id=e.id AND sc.embedding IS NOT NULL
                               ) OR EXISTS (
                                   SELECT 1 FROM search_chunks sc
                                   WHERE sc.entry_id=e.id AND sc.embedding IS NULL
                               ))
                        ORDER BY e.created DESC"""
                )
            ]
        else:
            ids = [
                r[0]
                for r in db.execute(
                    f"""SELECT e.id FROM entries e
                        LEFT JOIN notes n ON n.entry_id=e.id
                        WHERE {VISIBLE_ENTRY_SQL}
                          AND COALESCE(n.state,'pending') != 'skipped'
                        ORDER BY e.created DESC"""
                )
            ]
    invalidate_matrix_cache()
    total_chunks = 0
    total_embedded = 0
    for eid in ids:
        res = index_entry(store, eid, compute_embeddings=compute_embeddings)
        total_chunks += res["chunks"]
        total_embedded += res["embedded"]
    return {"entries": len(ids), "chunks": total_chunks, "embedded": total_embedded}


def invalidate_matrix_cache() -> None:
    with _MATRIX_LOCK:
        _MATRIX_CACHE["sig"] = None


def _load_matrix(db: sqlite3.Connection, db_path: str) -> tuple[list[int], list[str], np.ndarray | None]:
    """懒加载并缓存 float32 归一化向量矩阵；按数据签名自动刷新。"""
    model = embed_model_name()
    sig_row = db.execute(
        "SELECT COUNT(*), COALESCE(MAX(id),0), COALESCE(MAX(updated),0) FROM search_chunks WHERE embed_model=? AND embedding IS NOT NULL",
        (model,),
    ).fetchone()
    sig = (model, sig_row[0], sig_row[1], sig_row[2])
    with _MATRIX_LOCK:
        if _MATRIX_CACHE["db_path"] == db_path and _MATRIX_CACHE["sig"] == sig:
            return _MATRIX_CACHE["chunk_ids"], _MATRIX_CACHE["entry_ids"], _MATRIX_CACHE["mat"]
        if sig[1] == 0:
            _MATRIX_CACHE.update(db_path=db_path, sig=sig, chunk_ids=[], entry_ids=[], mat=None)
            return [], [], None
        rows = db.execute(
            "SELECT id, entry_id, embedding FROM search_chunks WHERE embed_model=? AND embedding IS NOT NULL ORDER BY id",
            (model,),
        ).fetchall()
        chunk_ids = [int(r[0]) for r in rows]
        entry_ids = [str(r[1]) for r in rows]
        vecs = [np.frombuffer(r[2], dtype=np.float16).astype(np.float32) for r in rows]
        # 过滤维度不一致的异常行
        dim = len(vecs[0])
        valid = [(cid, eid, v) for cid, eid, v in zip(chunk_ids, entry_ids, vecs) if len(v) == dim]
        if not valid:
            mat = None
            chunk_ids, entry_ids = [], []
        else:
            chunk_ids = [x[0] for x in valid]
            entry_ids = [x[1] for x in valid]
            mat = np.vstack([x[2] for x in valid])
        _MATRIX_CACHE.update(db_path=db_path, sig=sig, chunk_ids=chunk_ids, entry_ids=entry_ids, mat=mat)
        return chunk_ids, entry_ids, mat


def _filter_sql(content_type: str | None, tag: str | None, source: str | None,
                media_type: str | None, note_state: str | None,
                ai_scope: str | None = None, has_ai_col: bool = True) -> tuple[str, list[Any]]:
    clauses: list[str] = [VISIBLE_ENTRY_SQL]
    params: list[Any] = []
    if content_type:
        clauses.append("n.content_type = ?")
        params.append(content_type)
    if tag:
        clauses.append("instr(LOWER(COALESCE(n.tags,'[]')), ?) > 0")
        params.append(json.dumps(tag.lower(), ensure_ascii=False))
    if source == "x":
        clauses.append("e.id NOT LIKE 'tg:%' AND e.id NOT LIKE 'link:%' AND e.id NOT LIKE 'upload:%' AND e.id NOT LIKE 'note:%'")
    elif source == "douyin":
        clauses.append(f"e.id LIKE 'link:%' AND {DOUYIN_URL_SQL}")
    elif source == "telegram":
        clauses.append("e.id LIKE 'tg:%'")
    elif source == "upload":
        clauses.append("e.id LIKE 'upload:%'")
    elif source == "note":
        clauses.append("e.id LIKE 'note:%'")
    elif source == "external":
        clauses.append(f"e.id LIKE 'link:%' AND NOT {DOUYIN_URL_SQL}")
    if media_type == "video":
        clauses.append(
            "EXISTS (SELECT 1 FROM entry_media em JOIN media_sources ms ON ms.id=em.source_id JOIN media_files mf ON mf.sha256=ms.sha256 WHERE em.entry_id=e.id AND mf.mime LIKE 'video/%')"
        )
    elif media_type == "image":
        clauses.append(
            "EXISTS (SELECT 1 FROM entry_media em JOIN media_sources ms ON ms.id=em.source_id JOIN media_files mf ON mf.sha256=ms.sha256 WHERE em.entry_id=e.id AND mf.mime LIKE 'image/%')"
        )
    if note_state:
        if note_state == "done":
            clauses.append("n.state = 'done'")
        elif note_state == "skipped":
            clauses.append("n.state = 'skipped'")
        elif note_state == "pending":
            clauses.append("COALESCE(n.state, 'pending') IN ('pending','running')")
        elif note_state == "failed":
            clauses.append("n.state = 'failed'")
        elif note_state == "local_only":
            clauses.append("n.privacy = 'local_only'")
    else:
        clauses.append("COALESCE(n.state, 'pending') != 'skipped'")
    if ai_scope == "ai":
        if has_ai_col:
            clauses.append("COALESCE(n.privacy, 'normal') != 'local_only' AND COALESCE(n.ai_visible, 1) = 1")
        else:
            clauses.append("COALESCE(n.privacy, 'normal') != 'local_only'")
    elif ai_scope == "personal":
        if has_ai_col:
            clauses.append("(COALESCE(n.privacy, 'normal') = 'local_only' OR COALESCE(n.ai_visible, 1) = 0)")
        else:
            clauses.append("COALESCE(n.privacy, 'normal') = 'local_only'")
    elif ai_scope == "non_local":
        clauses.append("COALESCE(n.privacy, 'normal') != 'local_only'")
    return " AND ".join(clauses), params


def _hydrate_entries(db: sqlite3.Connection, entry_ids: list[str],
                     snippets_by_entry: dict[str, list[dict]],
                     scores_by_entry: dict[str, dict]) -> list[dict]:
    if not entry_ids:
        return []
    ph = ",".join("?" for _ in entry_ids)
    has_ai_col = has_ai_visible_column(db)
    ai_cols_sql = ", n.ai_visible, n.ai_visible_manual" if has_ai_col else ""
    rows = {
        r["id"]: dict(r)
        for r in db.execute(
            f"""SELECT e.id, e.url, e.title, e.created, e.updated, e.last_error, e.content,
                       n.title_zh, n.content_type, n.summary, n.tags, n.entities,
                       n.state AS note_state, n.privacy, n.model AS note_model, n.last_error AS note_error{ai_cols_sql}
                FROM entries e
                LEFT JOIN notes n ON n.entry_id = e.id
                WHERE e.id IN ({ph})""",
            entry_ids,
        )
    }
    media_rows = db.execute(
        f"""SELECT em.entry_id, mf.sha256, mf.mime, mf.metadata, mf.relative_path, ms.state
            FROM entry_media em
            JOIN media_sources ms ON ms.id = em.source_id
            LEFT JOIN media_files mf ON mf.sha256 = ms.sha256
            WHERE em.entry_id IN ({ph})
            ORDER BY em.position, em.source_id""",
        entry_ids,
    ).fetchall()
    media_by_entry: dict[str, list[dict]] = {}
    for mr in media_rows:
        media_by_entry.setdefault(mr["entry_id"], []).append(dict(mr))

    out: list[dict] = []
    for eid in entry_ids:
        r = rows.get(eid)
        if not r:
            continue
        content = json.loads(r["content"] or "{}")
        tags = json.loads(r["tags"] or "[]") if r["tags"] else []
        entities = json.loads(r["entities"] or "[]") if r["entities"] else []
        mlist = media_by_entry.get(eid) or []
        cover_url = None
        has_video = False
        has_playable_video = False
        video_duration = None
        for m in mlist:
            mime = m.get("mime") or ""
            meta = json.loads(m.get("metadata") or "{}") if m.get("metadata") else {}
            if mime.startswith("video/"):
                has_video = True
                if not meta.get("cache_removed") and m.get("state") == "ready":
                    has_playable_video = True
                if meta.get("duration") and video_duration is None:
                    video_duration = float(meta["duration"])
                if not cover_url and meta.get("poster") and m.get("sha256"):
                    cover_url = f"/frames/{m['sha256']}/{meta['poster']}"
            elif mime.startswith("image/") and not cover_url and m.get("sha256") and m.get("state") == "ready":
                cover_url = f"/media/{m['sha256']}"

        url = r.get("url") or ""
        source_kind = classify_source_kind(eid, url)

        title = (r.get("title_zh") or r.get("title") or "未命名收藏").strip()
        summary = (r.get("summary") or (content.get("text") or "").strip()[:260]).strip()
        sc = scores_by_entry.get(eid) or {}
        out.append(
            {
                "id": eid,
                "url": url,
                "source_kind": source_kind,
                "title": title,
                "raw_title": (r.get("title") or "").strip(),
                "content_type": r.get("content_type") or "reference",
                "summary": summary,
                "tags": tags[:6],
                "entities": entities[:12],
                "created": r.get("created"),
                "note_state": r.get("note_state") or "pending",
                "privacy": r.get("privacy") or "normal",
                "ai_visible": (
                    (r.get("privacy") != "local_only")
                    and bool(1 if (not has_ai_col or r.get("ai_visible") is None) else r.get("ai_visible"))
                ),
                "ai_visible_manual": bool(r.get("ai_visible_manual") or 0) if has_ai_col else False,
                "note_model": r.get("note_model") or "",
                "note_error": r.get("note_error") or "",
                "cover_url": cover_url,
                "media_count": len(mlist),
                "has_video": has_video,
                "has_playable_video": has_playable_video,
                "video_duration": video_duration,
                "snippets": snippets_by_entry.get(eid) or [],
                "score": sc.get("rrf"),
                "semantic_score": sc.get("sim"),
                "match_mode": sc.get("mode", "recent"),
            }
        )
    return out


def hybrid_search(
    store,
    query: str = "",
    *,
    content_type: str | None = None,
    tag: str | None = None,
    source: str | None = None,
    media_type: str | None = None,
    note_state: str | None = None,
    ai_scope: str | None = None,
    limit: int = 24,
    offset: int = 0,
    use_vector: bool = True,
) -> dict:
    """执行 V5 混合检索（FTS5 BM25 + 本地向量相似度 + RRF 融合 + 精确匹配加权）。"""
    q = (query or "").strip()
    limit = max(1, min(int(limit or 24), 50))
    offset = max(0, int(offset or 0))

    with store.connect() as db:
        has_ai_col = has_ai_visible_column(db)
        where_sql, params = _filter_sql(
            content_type, tag, source, media_type, note_state,
            ai_scope=ai_scope, has_ai_col=has_ai_col,
        )
        allowed_ids = [
            r[0]
            for r in db.execute(
                f"SELECT e.id FROM entries e LEFT JOIN notes n ON n.entry_id=e.id WHERE {where_sql} ORDER BY e.created DESC",
                params,
            )
        ]
        allowed_set = set(allowed_ids)
        if not allowed_ids:
            return {"query": q, "mode": "empty", "total": 0, "results": [], "has_more": False}

        # 无查询词：直接按收藏时间倒序浏览
        if not q:
            page_ids = allowed_ids[offset : offset + limit]
            items = _hydrate_entries(db, page_ids, {}, {})
            return {
                "query": "",
                "mode": "recent",
                "total": len(allowed_ids),
                "results": items,
                "has_more": offset + len(page_ids) < len(allowed_ids),
            }

        mat = None
        if use_vector:
            chunk_ids, entry_ids, mat = _load_matrix(db, str(store.path))

    # 网络请求和相似度计算均在数据库连接外完成，筛选后再取前 120 个段落。
    filtered = bool(content_type or tag or source or media_type or note_state or ai_scope)
    vec_rank: dict[str, int] = {}
    vec_best_chunk: dict[str, tuple[int, float]] = {}
    vector_used = False
    if mat is not None:
        indices = None
        if filtered:
            indices = np.fromiter((i for i, eid in enumerate(entry_ids) if eid in allowed_set), dtype=np.intp)
        if indices is None or indices.size:
            q_arr = _embed_texts([QUERY_INSTRUCT + q], timeout=8.0)
            if q_arr is not None and q_arr.shape == (1, mat.shape[1]):
                vector_used = True
                # 宽筛选只取分数子集，避免复制几乎整张向量矩阵。
                if indices is None:
                    sims = mat @ q_arr[0]
                elif len(indices) * 2 < len(mat):
                    sims = mat[indices] @ q_arr[0]
                else:
                    sims = (mat @ q_arr[0])[indices]
                top_k = min(len(sims), 120)
                top_idx = np.argpartition(-sims, top_k - 1)[:top_k]
                for pos in top_idx[np.argsort(-sims[top_idx])]:
                    idx = pos if indices is None else indices[pos]
                    eid = entry_ids[idx]
                    sim = float(sims[pos])
                    if sim >= 0.28 and eid in allowed_set and eid not in vec_rank:
                        vec_rank[eid] = len(vec_rank) + 1
                        vec_best_chunk[eid] = (chunk_ids[idx], sim)

    with store.connect() as db:
        # 2) SQLite FTS5 BM25 关键词检索
        bm25_rank: dict[str, int] = {}
        bm25_best_chunk: dict[str, int] = {}
        toks = query_terms(q)
        if toks:
            expr = " OR ".join('"' + t.replace('"', '""') + '"' for t in toks[:18])
            # 在排序截断前应用相同的筛选条件，避免小众标签被全库高分段落挤出。
            scope = ""
            if filtered:
                scope = f"""AND entry_id IN (
                    SELECT e.id FROM entries e LEFT JOIN notes n ON n.entry_id=e.id WHERE {where_sql}
                )"""
            try:
                rows = db.execute(
                    f"""SELECT chunk_id, entry_id, bm25(search_fts) AS r FROM search_fts
                        WHERE search_fts MATCH ? {scope} ORDER BY r LIMIT 120""",
                    (expr, *params),
                ).fetchall()
                for cid, eid, _ in rows:
                    if eid not in allowed_set:
                        continue
                    if eid not in bm25_rank:
                        bm25_rank[eid] = len(bm25_rank) + 1
                        bm25_best_chunk[eid] = int(cid)
            except sqlite3.OperationalError:
                pass

        # 3) 精确名称/实体/标题子串召回（保证工具名/英文专有名词零漏检）
        q_norm = normalized(q)
        exact_hits: set[str] = set()
        if len(q_norm) >= 2:
            escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like = f"%{escaped}%"
            for r in db.execute(
                r"""SELECT e.id FROM entries e LEFT JOIN notes n ON n.entry_id=e.id
                    WHERE e.title LIKE ? ESCAPE '\' OR n.title_zh LIKE ? ESCAPE '\'
                       OR n.entities LIKE ? ESCAPE '\' OR n.tags LIKE ? ESCAPE '\'""",
                (like, like, like, like),
            ):
                if r[0] in allowed_set:
                    exact_hits.add(r[0])

        # 4) RRF 融合排序
        candidates = set(vec_rank) | set(bm25_rank) | exact_hits
        ranked: list[tuple[float, str]] = []
        scores_by_entry: dict[str, dict] = {}
        for eid in candidates:
            s = 0.0
            sim = vec_best_chunk[eid][1] if eid in vec_best_chunk else 0.0
            if eid in vec_rank:
                s += 1.25 / (35.0 + vec_rank[eid])
            if eid in bm25_rank:
                s += 1.0 / (35.0 + bm25_rank[eid])
            if eid in exact_hits:
                s += 0.035
            mode = (
                "hybrid"
                if (eid in vec_rank and eid in bm25_rank)
                else ("exact" if eid in exact_hits else ("semantic" if eid in vec_rank else "keyword"))
            )
            scores_by_entry[eid] = {"rrf": round(s, 4), "sim": round(sim, 3), "mode": mode}
            ranked.append((s, eid))

        ranked.sort(key=lambda x: x[0], reverse=True)
        total = len(ranked)
        page_eids = [eid for _, eid in ranked[offset : offset + limit]]

        # 5) 加载每条命中收藏的局部高亮片段（带视频时间戳）
        best_cids: list[int] = []
        eid_to_cids: dict[str, list[int]] = {}
        for eid in page_eids:
            cids = []
            if eid in bm25_best_chunk:
                cids.append(bm25_best_chunk[eid])
            if eid in vec_best_chunk and vec_best_chunk[eid][0] not in cids:
                cids.append(vec_best_chunk[eid][0])
            eid_to_cids[eid] = cids
            best_cids.extend(cids)

        chunk_map: dict[int, dict] = {}
        if best_cids:
            ph = ",".join("?" for _ in best_cids)
            for cr in db.execute(
                f"""SELECT c.id, c.entry_id, c.chunk_kind, c.heading, c.start_sec, c.text,
                           COALESCE(NULLIF(n.title_zh,''), e.title, '') AS prefix_title
                    FROM search_chunks c JOIN entries e ON e.id=c.entry_id
                    LEFT JOIN notes n ON n.entry_id=c.entry_id WHERE c.id IN ({ph})""",
                best_cids,
            ):
                chunk_map[int(cr["id"])] = dict(cr)

        snippets_by_entry: dict[str, list[dict]] = {}
        for eid in page_eids:
            snips = []
            for cid in eid_to_cids.get(eid) or []:
                cr = chunk_map.get(cid)
                if not cr:
                    continue
                raw_txt = cr["text"] or ""
                # 去掉 chunk 首行重复拼接的 "标题 · 章节" 前缀以及 Markdown 装饰符
                lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
                title = cr["prefix_title"].strip()
                if (title and len(lines) > 1 and cr["chunk_kind"] in ("note", "body", "transcript", "vision")
                        and lines[0] in (title, f"{title} · {cr['heading']}")):
                    raw_txt = " ".join(lines[1:])
                txt = re.sub(r"(?:^|\s)[#>*`\-]{2,}(?:\s|$)", " ", raw_txt)
                txt = re.sub(r"\*\*|__|~~|`", "", txt)
                txt = re.sub(r"\s+", " ", txt).strip()
                snips.append(
                    {
                        "kind": cr["chunk_kind"],
                        "heading": cr["heading"],
                        "start_sec": cr["start_sec"],
                        "text": txt[:200] + ("…" if len(txt) > 200 else ""),
                    }
                )
            snippets_by_entry[eid] = snips[:2]

        items = _hydrate_entries(db, page_eids, snippets_by_entry, scores_by_entry)
        return {
            "query": q,
            "mode": "hybrid" if vector_used else "bm25_fallback",
            "total": total,
            "results": items,
            "has_more": offset + len(items) < total,
        }


def index_stats(store) -> dict:
    """统计混合检索索引与向量覆盖状态（仅统计可见且未跳过的收藏）。"""
    model = embed_model_name()
    vis_where = f"{VISIBLE_ENTRY_SQL} AND COALESCE(n.state,'pending') != 'skipped'"
    with store.connect() as db:
        entries = db.execute(
            f"SELECT COUNT(*) FROM entries e LEFT JOIN notes n ON n.entry_id=e.id WHERE {vis_where}"
        ).fetchone()[0]
        # 合并为单次聚合扫描，避免反复全表读取含向量 BLOB 的 search_chunks 表
        row = db.execute(
            f"""SELECT
                    COUNT(*) AS chunks,
                    COUNT(DISTINCT sc.entry_id) AS indexed_entries,
                    COALESCE(SUM(CASE WHEN sc.embed_model=? AND sc.embedding IS NOT NULL THEN 1 ELSE 0 END), 0) AS embedded_chunks,
                    COUNT(DISTINCT CASE WHEN sc.embed_model=? AND sc.embedding IS NOT NULL THEN sc.entry_id END) AS embedded_entries
                FROM search_chunks sc
                JOIN entries e ON e.id=sc.entry_id LEFT JOIN notes n ON n.entry_id=e.id
                WHERE {vis_where}""",
            (model, model),
        ).fetchone()
    return {
        "embed_model": model,
        "entries": int(entries),
        "indexed_entries": int(row["indexed_entries"]),
        "embedded_entries": int(row["embedded_entries"]),
        "chunks": int(row["chunks"]),
        "embedded_chunks": int(row["embedded_chunks"]),
    }


def facet_counts(store, *, ai_scope: str | None = None) -> dict:
    """获取用于浏览和筛选的内容类型与热门标签计数（排除隐藏、别名和已跳过条目）。"""
    with store.connect() as db:
        has_ai_col = has_ai_visible_column(db)
        scope_sql = ""
        if ai_scope == "ai":
            if has_ai_col:
                scope_sql = " AND COALESCE(n.privacy,'normal') != 'local_only' AND COALESCE(n.ai_visible, 1) = 1"
            else:
                scope_sql = " AND COALESCE(n.privacy,'normal') != 'local_only'"
        elif ai_scope == "personal":
            if has_ai_col:
                scope_sql = " AND (COALESCE(n.privacy,'normal') = 'local_only' OR COALESCE(n.ai_visible, 1) = 0)"
            else:
                scope_sql = " AND COALESCE(n.privacy,'normal') = 'local_only'"
        elif ai_scope == "non_local":
            scope_sql = " AND COALESCE(n.privacy,'normal') != 'local_only'"

        types = [
            {"type": r[0] or "reference", "count": int(r[1])}
            for r in db.execute(
                f"""SELECT COALESCE(n.content_type,'reference') t, COUNT(*) c
                    FROM entries e LEFT JOIN notes n ON n.entry_id=e.id
                    WHERE {VISIBLE_ENTRY_SQL} AND COALESCE(n.state,'pending') != 'skipped'{scope_sql}
                    GROUP BY t ORDER BY c DESC"""
            )
        ]
        tag_counter: dict[str, int] = {}
        tag_display: dict[str, str] = {}
        for r in db.execute(
            f"SELECT n.tags FROM notes n JOIN entries e ON e.id=n.entry_id WHERE n.state='done' AND {VISIBLE_ENTRY_SQL}{scope_sql}"
        ):
            try:
                for t in json.loads(r[0] or "[]"):
                    s = str(t).strip()
                    if not s:
                        continue
                    key = re.sub(r"\s+", "", s).casefold()
                    tag_counter[key] = tag_counter.get(key, 0) + 1
                    tag_display.setdefault(key, s)
            except Exception:
                pass
        top_tags = [
            {"tag": tag_display[k], "count": v}
            for k, v in sorted(tag_counter.items(), key=lambda x: (-x[1], tag_display[x[0]]))[:30]
        ]
    return {"types": types, "tags": top_tags}
