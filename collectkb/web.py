"""拾藏 V5 Web 应用与后台服务入口（仅监听 127.0.0.1:8765）。"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager
import datetime
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time
from typing import Literal
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from . import llm_client
from .compiler import (
    CONTENT_TYPES,
    cleanup_hidden_derived_artifacts,
    compile_status,
    compile_worker,
    render_note_markdown,
    queue_entry_compile,
    set_entry_ai_visible,
    set_entry_privacy,
)
from .v5_schema import VISIBLE_ENTRY_SQL, is_entry_hidden_or_alias
from .config import data_dir
from .hybrid_search import facet_counts, hybrid_search, index_all, index_stats
from .llm_client import opencode_configured, usage_summary
from .markdown_view import render_markdown
from .media import file_path, max_bytes, media_root, supplement, temp_file
from .store import Store

ASSETS = Path(__file__).parent / "web_assets"
SYNC_RETRY_DELAYS = (15, 30, 60, 120, 300)
PROBE_CACHE_TTL = 60.0
log = logging.getLogger("collectkb.web")


class PrivacyBody(BaseModel):
    privacy: str = "normal"


class AiVisibleBody(BaseModel):
    ai_visible: bool = True


class CaptureBody(BaseModel):
    mode: Literal["url", "note"] = "url"
    url: str = ""
    title: str = ""
    text: str = ""
    note: str = ""
    privacy: Literal["normal", "local_only"] = "normal"


class ScoutTopicBody(BaseModel):
    name: str
    queries: str
    weight: float = 1.0


class ScoutToggleBody(BaseModel):
    enabled: bool = True


class ScoutRunBody(BaseModel):
    use_llm: bool = True
    max_items: int = 8


def create_app(store=None, background=True, collector=True):
    store = store or Store(data_dir() / "knowledge.sqlite3")
    csrf = secrets.token_urlsafe(32)
    tmp_dir = store.path.parent / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if background:
        tempfile.tempdir = str(tmp_dir)

    @asynccontextmanager
    async def lifespan(app):
        from .worker import body_worker_loop, media_worker, recover_media, supervise, watch_local_ollama

        stop = asyncio.Event()
        tasks = []
        with ExitStack() as resources:
            try:
                if background:
                    from .collector import CollectorLock

                    resources.enter_context(CollectorLock(store.path.parent, "media-worker.lock"))
                    anchor = resources.enter_context(store.connect())
                    anchor.execute("SELECT count(*) FROM sqlite_schema").fetchone()
                    await asyncio.to_thread(store.set_meta, "inference_active", "")

                    def startup_backfill():
                        if not store.meta("media_backfill_v1"):
                            store.backfill_media()
                            store.set_meta("media_backfill_v1", "1")
                        cleanup_hidden_derived_artifacts(store)
                        # 首次启动 V5 时为尚无搜索分块的收藏建 FTS 索引（秒级完成，保证立即可搜）
                        stats = index_stats(store)
                        if stats["entries"] > 0 and stats["indexed_entries"] < stats["entries"]:
                            index_all(store, compute_embeddings=False, only_missing=True)

                    async def media_loop():
                        await asyncio.to_thread(store.retire_superseded_tasks)
                        await asyncio.to_thread(recover_media, store)
                        await media_worker(store, stop)

                    async def report_compile(error=None):
                        await asyncio.to_thread(store.record_worker_health, "compile", error)

                    def start(factory, key, name, label, *, repeat=True):
                        tasks.append(
                            asyncio.create_task(
                                supervise(
                                    store,
                                    factory,
                                    stop,
                                    error_key=key,
                                    label=label,
                                    worker_name=name,
                                    retryable=(RuntimeError,),
                                    delays=SYNC_RETRY_DELAYS,
                                    repeat_on_return=repeat,
                                )
                            )
                        )

                    start(lambda: asyncio.to_thread(startup_backfill), "backfill_error", "backfill", "索引初始化", repeat=False)
                    # 服务启动后后台预热外部探针（OpenCode CLI / Ollama），避免首次打开状态页被阻塞
                    async def warm_probes():
                        try:
                            await asyncio.to_thread(status_probes, True)
                        except Exception as exc:
                            log.warning("启动预热状态探针失败：%s", type(exc).__name__)

                    tasks.append(asyncio.create_task(warm_probes()))
                    executable = data_dir() / "tools" / "ollama" / "ollama.exe"
                    if executable.exists():
                        start(lambda: watch_local_ollama(store, stop, executable), "ollama_worker_error", "ollama", "本地模型")
                    start(lambda: body_worker_loop(store, stop), "worker_last_error", "body", "网页正文抓取")
                    start(media_loop, "media_worker_error", "media", "媒体下载与解析")
                    start(lambda: compile_worker(store, stop, report_compile), "compile_worker_error", "compile", "知识整理")
                    if llm_client.settings().get("scout_auto_enabled", False):
                        from .scout import scout_scheduler_loop

                        start(lambda: scout_scheduler_loop(store, stop), "scout_worker_error", "scout", "拾藏雷达巡检")
                    if collector:
                        if importlib.util.find_spec("telethon") is None:
                            log.info("未安装可选依赖 [telegram]（Telethon），跳过 Telegram 自动采集；可通过 pip install -e \".[telegram]\" 启用。")
                        else:
                            from .config import channel as _tg_channel

                            try:
                                _tg_channel()
                            except RuntimeError:
                                log.info("尚未配置 Telegram 频道，跳过 Telegram 自动采集；仅启用 Web 快速收录与本地资料库。")
                            else:
                                from .mtproto import collect_history

                                start(lambda: collect_history(store), "last_poll_error", "telegram", "Telegram 采集")
                yield
            finally:
                stop.set()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    app = FastAPI(title="拾藏 · 个人多媒体收藏与知识库", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.store = store
    app.state.csrf = csrf

    @app.middleware("http")
    async def security(request: Request, call_next):
        host = request.headers.get("host", "").split(":")[0]
        if host not in ("127.0.0.1", "localhost", "testserver"):
            return JSONResponse({"detail": "仅允许本机访问"}, 403)
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
                return JSONResponse({"detail": "拒绝跨站写操作"}, 403)
            if int(request.headers.get("content-length", 0)) > max_bytes() + 1024 * 1024:
                return JSONResponse({"detail": "文件超过大小限制"}, 413)
            token = request.headers.get("x-collectkb-token")
            if not token:
                try:
                    form = await request.form()
                    token = str(form.get("csrf") or "")
                except Exception:
                    token = ""
            if token != csrf:
                return JSONResponse({"detail": "页面会话已更新，请刷新页面后重试"}, 403)
        response = await call_next(request)
        response.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": (
                    "default-src 'self'; img-src 'self' data:; media-src 'self'; "
                    "style-src 'self'; script-src 'self'; frame-ancestors 'none'; "
                    "object-src 'none'; base-uri 'self'; form-action 'self'"
                ),
                "Cache-Control": "no-store",
            }
        )
        return response

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail": "资料不存在"}, 404)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)[:300]}, 400)

    @app.exception_handler(FileNotFoundError)
    async def missing_file(request, exc):
        return JSONResponse({"detail": "媒体文件缺失，请尝试重新下载或从备份恢复"}, 404)

    templates = Jinja2Templates(directory=str(ASSETS))
    templates.env.filters["clock"] = lambda s: f"{int(float(s or 0))//60:02d}:{int(float(s or 0))%60:02d}"
    templates.env.filters["date"] = lambda s: datetime.datetime.fromtimestamp(float(s)).strftime("%Y-%m-%d") if s else ""
    templates.env.filters["moment"] = lambda s: datetime.datetime.fromtimestamp(float(s)).strftime("%m-%d %H:%M") if s else "—"
    templates.env.filters["safe_link"] = lambda u: u if urlsplit(u or "").scheme in ("http", "https") else "#"
    templates.env.filters["type_label"] = lambda t: CONTENT_TYPES.get(t or "reference", "综合资料")
    templates.env.filters["source_label"] = lambda s: {
        "x": "X",
        "douyin": "抖音",
        "telegram": "Telegram",
        "external": "网页",
        "note": "笔记",
        "upload": "本机",
    }.get(s or "", "收藏")

    def render(request: Request, name: str, **context):
        from .scout import inbox_count as get_inbox_count

        return templates.TemplateResponse(
            request=request,
            name=name,
            context=dict(csrf=csrf, inbox_count=get_inbox_count(store), **context),
        )

    # ==================== 页面路由 ====================

    @app.get("/", response_class=HTMLResponse)
    def library(
        request: Request,
        q: str = "",
        type: str = "",
        tag: str = "",
        source: str = "",
        media: str = "",
        state: str = "",
        ai: str = "",
        page: int = 1,
    ):
        page = max(1, page)
        per_page = 24
        ai_scope = ai if ai in ("ai", "personal") else ""
        res = hybrid_search(
            store,
            query=q,
            content_type=type or None,
            tag=tag or None,
            source=source or None,
            media_type=media or None,
            note_state=state or None,
            ai_scope=ai_scope or None,
            limit=per_page,
            offset=(page - 1) * per_page,
        )
        fc = facet_counts(store)
        return_to = request.url.path + ("?" + request.url.query if request.url.query else "")
        return render(
            request,
            "library.html",
            nav="library",
            q=q,
            content_type=type,
            tag=tag,
            source=source,
            media=media,
            note_state=state,
            ai_scope=ai_scope,
            page=page,
            search=res,
            rows=res["results"],
            facets=fc,
            content_types=CONTENT_TYPES,
            return_to=return_to,
        )

    @app.get("/discover", response_class=HTMLResponse)
    def discover_page(request: Request, state: str = "inbox", source: str = ""):
        from .scout import ensure_default_topics, list_scout_items, list_topics

        ensure_default_topics(store)
        st = state if state in ("inbox", "saved", "ignored") else "inbox"
        src = source if source in ("github", "hn") else ""
        data = list_scout_items(store, state=st, source=src, limit=40)
        return render(
            request,
            "discover.html",
            nav="discover",
            scout_state=st,
            scout_source=src,
            data=data,
            topics=list_topics(store),
            last_summary=data.get("last_summary"),
        )

    @app.get("/api/scout/items")
    def scout_items_api(state: str = "inbox", source: str = "", limit: int = 30, offset: int = 0):
        from .scout import ensure_default_topics, list_scout_items

        ensure_default_topics(store)
        return list_scout_items(store, state=state, source=source, limit=limit, offset=offset)

    @app.post("/api/scout/run")
    async def scout_run_api(body: ScoutRunBody | None = None):
        from .scout import run_scout

        opts = body or ScoutRunBody()
        return await asyncio.to_thread(
            run_scout,
            store,
            manual=True,
            use_llm=opts.use_llm,
            max_items=opts.max_items,
        )

    @app.post("/api/scout/items/{item_id}/save")
    def scout_save_api(item_id: int):
        from .scout import decide_scout_item

        return decide_scout_item(store, item_id, "save")

    @app.post("/api/scout/items/{item_id}/ignore")
    def scout_ignore_api(item_id: int):
        from .scout import decide_scout_item

        return decide_scout_item(store, item_id, "ignore")

    @app.post("/api/scout/topics")
    def scout_topic_add_api(body: ScoutTopicBody):
        from .scout import upsert_topic

        return upsert_topic(store, body.name, body.queries, weight=body.weight)

    @app.post("/api/scout/topics/{topic_id}/toggle")
    def scout_topic_toggle_api(topic_id: int, body: ScoutToggleBody):
        from .scout import toggle_topic

        ok = toggle_topic(store, topic_id, body.enabled)
        if not ok:
            raise HTTPException(404, "主题不存在")
        return {"ok": True, "enabled": body.enabled}

    @app.post("/api/scout/topics/{topic_id}/delete")
    def scout_topic_delete_api(topic_id: int):
        from .scout import delete_topic

        ok = delete_topic(store, topic_id)
        if not ok:
            raise HTTPException(404, "主题不存在")
        return {"deleted": True}

    @app.get("/knowledge")
    @app.get("/knowledge/{rest:path}")
    def legacy_knowledge_redirect(rest: str = ""):
        return RedirectResponse("/", status_code=302)

    @app.get("/collection/{pid}", response_class=HTMLResponse)
    def detail(request: Request, pid: str, back: str = "/", t: float | None = None):
        entry = store.get(pid)
        parts = urlsplit(back)
        if not back.startswith("/") or back.startswith("//") or parts.netloc or parts.path != "/" or len(back) > 3000:
            back = "/"

        # 确定可播放的主本地视频 SHA（用于 Markdown 时间戳按钮直达跳转）
        primary_video_sha = None
        has_missing_video = False
        for m in entry.get("media") or []:
            mime = m.get("mime") or ""
            meta = m.get("metadata") or {}
            if mime.startswith("video/"):
                if meta.get("cache_removed"):
                    has_missing_video = True
                elif m.get("state") == "ready" and not primary_video_sha:
                    primary_video_sha = m.get("sha256")

        note = entry.get("note")
        note_html = ""
        if note and note.get("markdown"):
            note_html = render_markdown(note["markdown"], video_sha=primary_video_sha)

        # 按阶段整理证据（字幕、画面观察、OCR）
        evidence = entry.get("evidence") or []
        transcripts = [e for e in evidence if e.get("stage") == "transcribe" and (e.get("text") or "").strip()]
        visuals = [e for e in evidence if e.get("stage") == "vision" and (e.get("text") or "").strip()]
        ocrs = [e for e in evidence if e.get("stage") == "ocr" and (e.get("text") or "").strip()]

        # 读取个人批注（annotations.notes）供详情页展示
        user_annotation = ""
        with store.connect() as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='annotations'").fetchone():
                arow = db.execute("SELECT notes FROM annotations WHERE entry_id=?", (entry["id"],)).fetchone()
                user_annotation = (arow[0] or "").strip() if arow else ""
        can_refetch_body = bool(entry.get("url") and not entry["id"].startswith(("tg:", "upload:", "note:")))
        is_ai_visible = (
            bool(1 if (not note or note.get("ai_visible") is None) else note.get("ai_visible"))
            and not (note and note.get("privacy") == "local_only")
        )
        return render(
            request,
            "detail.html",
            nav="library",
            entry=entry,
            note=note,
            note_html=note_html,
            is_ai_visible=is_ai_visible,
            primary_video_sha=primary_video_sha,
            has_missing_video=has_missing_video,
            transcripts=transcripts,
            visuals=visuals,
            ocrs=ocrs,
            start_time=t,
            back_url=back,
            user_annotation=user_annotation,
            can_refetch_body=can_refetch_body,
        )

    @app.get("/collection/{pid}/export.md")
    def export_entry_md(pid: str):
        entry = store.get(pid)
        note = entry.get("note")
        if note and note.get("markdown"):
            md_text = render_note_markdown(entry, note)
            title = note.get("title_zh") or entry.get("title") or pid
        else:
            title = entry.get("title") or pid
            body = (entry.get("content") or {}).get("text") or ""
            md_text = f"# {title}\n\n- 来源：{entry.get('url') or ''}\n\n{body}\n"
        slug = "".join(ch for ch in str(title)[:48] if ch.isalnum() or ch in " _-").strip() or pid
        ascii_name = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "-_.") else "_" for ch in slug)[:50].strip("_.") or "shicang-note"
        disposition = f"attachment; filename=\"{ascii_name}.md\"; filename*=UTF-8''{quote(slug + '.md')}"
        return Response(md_text, media_type="text/markdown; charset=utf-8", headers={"Content-Disposition": disposition})

    probe_lock = threading.Lock()
    probe_cache = None
    probe_refreshing = False

    def _probe_key() -> int:
        # 只保留进程内指纹，不在缓存键中保留凭证明文。
        return hash((json.dumps(llm_client.settings(), sort_keys=True),
                     os.getenv("SHICANG_LLM_PROVIDER"), os.getenv("SHICANG_LLM_BASE_URL"),
                     os.getenv("SHICANG_LLM_API_KEY"), os.getenv("SHICANG_LLM_MODEL"),
                     os.getenv("OPENAI_BASE_URL"), os.getenv("OPENAI_API_KEY"),
                     os.getenv("OPENAI_MODEL"),
                     os.getenv("SHICANG_OPENCODE_REPO"), os.getenv("OPENCODE_API_KEY"),
                     os.getenv("DEEPSEEK_API_KEY")))

    def _run_probes() -> dict:
        from .worker import health

        # 并行执行 OpenCode 与 Ollama 探测，避免耗时叠加。
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_cloud = pool.submit(opencode_configured)
            f_health = pool.submit(health)
            return {"opencode": f_cloud.result(), "health": f_health.result()}

    def _refresh_probes_bg(expected_key: int):
        nonlocal probe_cache, probe_refreshing
        try:
            probes = _run_probes()
            with probe_lock:
                # 若刷新期间配置指纹已变更，丢弃旧配置结果避免覆盖新状态。
                if _probe_key() == expected_key:
                    probe_cache = (expected_key, time.monotonic() + PROBE_CACHE_TTL, probes)
        except Exception as exc:
            log.warning("后台刷新状态探针失败：%s", type(exc).__name__)
        finally:
            with probe_lock:
                probe_refreshing = False

    def status_probes(refresh: bool = False, *, async_stale: bool | None = None):
        """缓存外部探测结果；后台模式下过期时先返回旧值再异步刷新（SWR）。"""
        nonlocal probe_cache, probe_refreshing
        use_async = background if async_stale is None else bool(async_stale)
        key = _probe_key()
        now = time.monotonic()
        with probe_lock:
            cached_valid = not refresh and probe_cache and probe_cache[0] == key
            if cached_valid and now < probe_cache[1]:
                return probe_cache[2]
            if cached_valid and use_async:
                if not probe_refreshing:
                    probe_refreshing = True
                    threading.Thread(
                        target=_refresh_probes_bg,
                        args=(key,),
                        name="status-probe-refresh",
                        daemon=True,
                    ).start()
                return probe_cache[2]

        # 无缓存、配置变更、显式刷新或同步模式时，在锁外执行探测避免阻塞并发读取。
        probes = _run_probes()
        with probe_lock:
            if _probe_key() == key:
                probe_cache = (key, time.monotonic() + PROBE_CACHE_TTL, probes)
        return probes

    app.state._status_probes = status_probes

    @app.get("/status", response_class=HTMLResponse)
    def status_page(request: Request, refresh: bool = False):
        return render(
            request,
            "status.html",
            nav="status",
            archive=store.status(),
            media=store.multimedia_status(),
            compile=compile_status(store),
            index=index_stats(store),
            usage=usage_summary(store),
            **status_probes(refresh),
        )

    # ==================== 媒体静态流 ====================

    @app.get("/media/{sha}")
    def media_file(sha: str):
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise HTTPException(404)
        path = file_path(store, sha)
        with store.connect() as db:
            row = db.execute("SELECT mime FROM media_files WHERE sha256=?", (sha,)).fetchone()
            if not row:
                raise HTTPException(404)
            mime = row[0]
        return FileResponse(path, media_type=mime, headers={"Content-Disposition": "inline", "Accept-Ranges": "bytes"})

    @app.get("/frames/{sha}/{filename}")
    def frame_file(sha: str, filename: str):
        if not re.fullmatch(r"[a-f0-9]{64}", sha) or not re.fullmatch(r"frame-(?:[0-9]+-)?[0-9]+-[0-9]{4}\.jpg", filename):
            raise HTTPException(404)
        with store.connect() as db:
            if not db.execute("SELECT 1 FROM media_files WHERE sha256=?", (sha,)).fetchone():
                raise HTTPException(404)
        path = (media_root() / "derived" / sha / filename).resolve()
        if not path.is_relative_to(media_root()) or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/jpeg")

    # ==================== API 端点 ====================

    @app.get("/api/health")
    def health_api():
        return {"app": "collectkb", "version": "5.0.0", "engine": "v5-hybrid"}

    @app.get("/api/search")
    def search_api(
        q: str = "",
        type: str | None = None,
        tag: str | None = None,
        source: str | None = None,
        media: str | None = None,
        state: str | None = None,
        ai: str | None = None,
        limit: int = 24,
        offset: int = 0,
    ):
        ai_scope = ai if ai in ("ai", "personal") else None
        return hybrid_search(
            store,
            query=q,
            content_type=type,
            tag=tag,
            source=source,
            media_type=media,
            note_state=state,
            ai_scope=ai_scope,
            limit=limit,
            offset=offset,
        )

    @app.get("/api/collection/{pid}")
    def collection_api(pid: str):
        return store.get(pid)

    @app.get("/api/status")
    def status_api(refresh: bool = False):
        return {
            "archive": store.status(),
            "media": store.multimedia_status(),
            "compile": compile_status(store),
            "index": index_stats(store),
            "usage": usage_summary(store),
            **status_probes(refresh),
        }

    @app.post("/api/collection/{pid}/compile")
    def trigger_compile(pid: str):
        entry = store.get(pid)
        canonical_id = entry["id"]
        with store.connect() as db:
            if is_entry_hidden_or_alias(db, canonical_id)[0] == "hidden":
                raise HTTPException(400, "该收藏为已隐藏的纯文字或冗余记录，不生成知识卡片")
        queue_entry_compile(store, canonical_id, priority=True)
        return {"queued": True, "entry_id": canonical_id}

    @app.post("/api/collection/{pid}/privacy")
    def update_privacy(pid: str, body: PrivacyBody):
        store.get(pid)
        set_entry_privacy(store, pid, body.privacy)
        return {"saved": True, "privacy": body.privacy}

    @app.post("/api/collection/{pid}/ai-visible")
    def update_ai_visible(pid: str, body: AiVisibleBody):
        store.get(pid)
        res = set_entry_ai_visible(store, pid, body.ai_visible)
        return {"saved": True, "ai_visible": res["ai_visible"], "ai_visible_manual": res["ai_visible_manual"]}

    @app.post("/api/collection/{pid}/redownload")
    def redownload_video(pid: str):
        store.get(pid)
        queued = store.redownload_missing_media(pid)
        return {"queued": queued}

    @app.post("/api/capture")
    async def capture_item(body: CaptureBody):
        if body.mode == "note":
            pid = await asyncio.to_thread(
                store.add_note,
                body.title,
                body.text,
                source="web_capture",
                privacy=body.privacy,
            )
            return {"id": pid, "state": "ready", "kind": "note"}

        from .extract import post_url
        from .fetch import FetchError, fetch_url_content
        from .media import NeedsInput, public_url
        from .web_fetch import WebFetchError, canonicalize_url, is_douyin_url

        raw_url = (body.url or "").strip()
        if not raw_url:
            raise HTTPException(400, "请输入要收录的网页链接")
        # 校验 URL 格式与公网合法性（X 与抖音交由原有适配器处理）
        canonical = canonicalize_url(raw_url)
        if not post_url(raw_url) and not is_douyin_url(canonical):
            try:
                await asyncio.to_thread(public_url, canonical)
            except NeedsInput as exc:
                raise HTTPException(400, str(exc)) from None
            except RuntimeError as exc:
                # DNS 暂时失败也允许先入队，交后台重试
                pass

        pid = await asyncio.to_thread(
            store.add_url,
            raw_url,
            note=body.note,
            title=body.title,
            source="web_capture",
            privacy=body.privacy,
        )
        if is_douyin_url(canonical):
            return {"id": pid, "state": "pending", "kind": "douyin", "queued": True}

        # 限时即时抓取一次，提升交互响应；超时或失败无缝交后台 body_worker_loop。
        def _try_fetch_now():
            job = store.claim(pid)
            if not job:
                row = store.get(pid)
                return {"id": pid, "state": row["state"], "queued": row["state"] != "ready"}
            try:
                content, attempts = fetch_url_content(job["url"])
                store.finish(job["id"], content, attempts)
                row = store.get(pid)
                return {"id": pid, "state": row["state"], "queued": False}
            except FetchError as exc:
                store.finish(job["id"], None, exc.attempts, str(exc), retryable=True)
                return {"id": pid, "state": "pending", "queued": True, "error": str(exc)[:200]}
            except WebFetchError as exc:
                store.finish(job["id"], None, exc.attempts, str(exc), retryable=exc.retryable)
                return {"id": pid, "state": "failed" if not exc.retryable else "pending", "queued": exc.retryable, "error": str(exc)[:200]}
            except Exception as exc:
                store.finish(job["id"], None, [], f"Processing failed: {type(exc).__name__}", retryable=True)
                return {"id": pid, "state": "pending", "queued": True}

        try:
            return await asyncio.wait_for(asyncio.to_thread(_try_fetch_now), timeout=12.0)
        except TimeoutError:
            return {"id": pid, "state": "pending", "queued": True}

    @app.post("/api/collection/{pid}/retry")
    def retry_entry(pid: str, reanalyze: bool = False):
        entry = store.get(pid)
        eid = entry["id"]
        from .web_fetch import is_douyin_url

        if reanalyze:
            store.retry_media(eid, True)
            return {"queued": True, "kind": "media"}
        if eid.startswith("note:"):
            queue_entry_compile(store, eid, priority=True)
            return {"queued": True, "kind": "compile"}
        url = entry.get("url") or ""
        if url and not eid.startswith(("tg:", "upload:")) and not is_douyin_url(url):
            store.add_url(url, refresh=True)
            return {"queued": True, "kind": "body"}
        store.retry_media(eid, reanalyze)
        return {"queued": True, "kind": "media"}

    @app.post("/api/upload")
    async def upload(file: UploadFile, pid: str | None = None):
        if pid:
            store.get(pid)
        path = temp_file()
        total = 0
        try:
            with path.open("wb") as output:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > max_bytes():
                        raise HTTPException(413, "文件超过大小限制")
                    output.write(chunk)
            return await asyncio.to_thread(supplement, store, path, file.filename or "补充文件", pid)
        finally:
            path.unlink(missing_ok=True)
            await file.close()

    @app.post("/api/compile/{action}")
    def compile_action(action: str):
        if action == "pause":
            store.set_meta("compile_paused", "1")
            return {"paused": True}
        if action == "resume":
            store.set_meta("compile_paused", "0")
            return {"paused": False}
        if action == "retry_failed":
            with store.connect() as db:
                cur = db.execute(
                    f"""UPDATE notes SET state='pending', attempts=0, next_at=0, last_error=''
                        WHERE (state='failed' OR (state='pending' AND last_error!=''))
                          AND entry_id IN (SELECT e.id FROM entries e WHERE {VISIBLE_ENTRY_SQL})"""
                )
                return {"queued": cur.rowcount}
        raise HTTPException(404)

    @app.post("/api/tasks/{action}")
    def task_action(action: str):
        if action == "pause":
            store.set_meta("media_paused", "1")
        elif action == "resume":
            store.set_meta("media_paused", "0")
        elif action == "retry":
            store.retry_media()
        else:
            raise HTTPException(404)
        return {"saved": True}

    @app.post("/api/index/rebuild")
    async def rebuild_index(missing_only: bool = True):
        res = await asyncio.to_thread(index_all, store, compute_embeddings=True, only_missing=missing_only)
        return res

    app.mount("/assets", StaticFiles(directory=str(ASSETS)), name="assets")
    return app


def serve(store, open_browser=True, collector=True, *, port: int = 8765, background: bool = True, title: str = "拾藏 个人知识库"):
    import httpx
    import uvicorn
    import webbrowser
    from .collector import CollectorLock

    url = f"http://127.0.0.1:{int(port)}"
    if background:
        try:
            with httpx.Client(timeout=2, trust_env=False) as client:
                existing = client.get(url + "/api/health").json()
            if existing.get("app") == "collectkb":
                if open_browser:
                    webbrowser.open(url)
                print("拾藏已在运行：" + url)
                return
        except Exception:
            pass
    with CollectorLock(store.path.parent, "web.lock"):
        app = create_app(store, background=background, collector=collector)
        if open_browser:
            import threading

            threading.Timer(2, lambda: webbrowser.open(url)).start()
        print(f"{title}：{url}", flush=True)
        uvicorn.run(app, host="127.0.0.1", port=int(port), access_log=False, log_level="warning")
