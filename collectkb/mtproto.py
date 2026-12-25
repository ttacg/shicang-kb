"""One read-only Telegram input: ordered history polling, not Bot updates.

Full reconciliation on startup and every 15 minutes also discovers offline edits.
No event handler can advance the durable history cursor ahead of missing messages.
"""
from __future__ import annotations

import asyncio
import getpass
import json
import logging
import os
import sys
import time
from urllib.parse import unquote, urlsplit

from .config import ROOT, api_credentials, channel, read_encrypted, save_encrypted, settings
from .collector import CollectorLock
from .fetch import process_one
from .worker import fetch_worker

log = logging.getLogger("collectkb")
logging.getLogger("telethon").setLevel(logging.CRITICAL)


def _safe_print(text: str, *, flush: bool = False) -> None:
    """在 cp1252 等非 UTF-8 控制台下安全输出中文，避免抛出 UnicodeEncodeError。"""
    try:
        print(text, flush=flush)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        safe = text.encode(enc, errors="replace").decode(enc, errors="replace")
        print(safe, flush=flush)


def proxy_config(value: str):
    if not value:
        return None
    try:
        from python_socks import ProxyType
        u = urlsplit(value)
        kind = {"http": ProxyType.HTTP, "socks5": ProxyType.SOCKS5, "socks4": ProxyType.SOCKS4}[u.scheme]
        if not u.hostname or not u.port:
            raise ValueError
        return {"proxy_type": kind, "addr": u.hostname, "port": u.port, "rdns": True,
                "username": unquote(u.username) if u.username else None,
                "password": unquote(u.password) if u.password else None}
    except (ValueError, KeyError):
        raise RuntimeError("代理格式错误，请使用 http:// 或 socks5://主机:端口（不输出代理凭证）") from None


def _system_proxy() -> str:
    """The Windows browser proxy, used only when Telegram has no proxy of its own.

    Telegram's servers are unreachable by a direct connection on this kind of network.
    The machine already carries a loopback proxy for the browser, so following that
    setting keeps channel sync alive after the proxy tool restarts or moves port.
    Only a loopback proxy is trusted implicitly: a LAN proxy may need credentials that
    this setting cannot carry, and guessing one could silently break every request.
    """
    if os.name != "nt":
        return ""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings") as key:
            if not winreg.QueryValueEx(key, "ProxyEnable")[0]:
                return ""
            server = str(winreg.QueryValueEx(key, "ProxyServer")[0] or "")
    except (OSError, ValueError):
        return ""
    # "host:port" as well as "http=host:port;https=host:port"; prefer the https entry.
    value = server.strip()
    if "=" in value:
        parts = dict(item.split("=", 1) for item in value.split(";") if "=" in item)
        value = (parts.get("https") or parts.get("http") or "").strip()
    if not value:
        return ""
    if "://" not in value:
        value = "http://" + value
    host = (urlsplit(value).hostname or "").lower()
    return value if host in ("127.0.0.1", "localhost", "::1") else ""


def telegram_proxy() -> tuple[str, str]:
    """Explicit configuration wins, then the machine's own browser proxy, then direct."""
    explicit = os.environ.get("COLLECTKB_TELEGRAM_PROXY", "").strip() or str(
        settings().get("telegram_proxy", "")).strip()
    if explicit:
        return explicit, "configured"
    system = _system_proxy()
    return (system, "system") if system else ("", "direct")


def make_client(session_string: str | None = None):
    from telethon import TelegramClient
    from telethon.sessions import StringSession
    for name in ("telethon", "httpx", "httpcore", "telegram"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    api_id, api_hash = api_credentials()
    # None reads the saved session; "" deliberately starts from an empty one.
    stored = read_encrypted("mtproto-session.dpapi") if session_string is None else session_string
    session = StringSession(stored or "")
    proxy, source = telegram_proxy()
    if source == "system":
        # The URL is not logged: it may contain credentials on other machines.
        log.info("未配置 Telegram 代理，沿用 Windows 系统代理")
    return TelegramClient(session, api_id, api_hash, proxy=proxy_config(proxy),
                          receive_updates=False, request_retries=3, connection_retries=3,
                          flood_sleep_threshold=0, timeout=15, device_model="CollectKB Windows",
                          app_version="1.1", system_lang_code="zh", lang_code="zh")


async def resolve_channel(client):
    from telethon.tl.types import Channel
    from telethon.utils import get_peer_id
    configured = channel()
    entity = None
    if configured.lstrip("-").isdigit():
        # StringSession deliberately does not keep a plaintext entity database.
        # Dialog resolution obtains access_hash without guessing it or joining anything.
        async for dialog in client.iter_dialogs():
            if str(dialog.id) == configured:
                entity = dialog.entity
                break
    else:
        entity = await client.get_entity(configured)
    if not isinstance(entity, Channel) or not entity.broadcast or entity.left:
        raise RuntimeError("当前账号未加入指定广播频道，或频道 ID 不正确；请在 Telegram 本人确认后重试")
    return entity, str(get_peer_id(entity))


async def login():
    """Explicit local entry point; verification codes never leave the user's terminal."""
    from telethon.errors import SessionPasswordNeededError
    (ROOT / "config").mkdir(exist_ok=True)
    with CollectorLock(ROOT / "config"):
        client = make_client()
        try:
            await client.connect()
            if not await client.is_user_authorized():
                # A revoked session (another device ended it) still carries the dead auth
                # key, and signing in with it fails at auth.sendCode. Start over from an
                # empty session so Telegram issues a new key; saved collections are untouched.
                await client.disconnect()
                client = make_client("")
                await client.connect()
                phone = getpass.getpass("Telegram 手机号（含国家区号，隐藏）：").strip()
                await client.send_code_request(phone)
                code = getpass.getpass("Telegram 验证码（仅在本机输入，隐藏）：").strip()
                try:
                    await client.sign_in(phone=phone, code=code)
                except SessionPasswordNeededError:
                    await client.sign_in(password=getpass.getpass("两步验证密码（隐藏）："))
            me = await client.get_me()
            if me.bot:
                raise RuntimeError("需要本人用户账号授权，不能使用 Bot 会话")
            save_encrypted("mtproto-session.dpapi", client.session.save())
            await resolve_channel(client)
            _safe_print("账号已授权，收藏频道可访问。会话已加密保存。现在双击 start.cmd 自动补采。")
        finally:
            await client.disconnect()


def normalize_message(message, entity, chat_id: str) -> tuple[dict, dict]:
    """Actual Telethon objects: text includes captions; URL entities retain UTF-16 offsets."""
    raw = json.loads(message.to_json())
    entities = [{"type": type(e).__name__, "offset": e.offset, "length": e.length,
                 **({"url": e.url} if getattr(e, "url", None) else {})}
                for e in (getattr(message, "entities", None) or [])]
    stamp = lambda value: value.timestamp() if value else None
    normalized = {"message_id": message.id, "chat": {"id": chat_id, "username": getattr(entity, "username", None)},
                  "date": stamp(message.date), "edit_date": stamp(getattr(message, "edit_date", None)),
                  "text": getattr(message, "message", None) or "", "entities": entities,
                  "media_present": getattr(message, "media", None) is not None,
                  "grouped_id": getattr(message, "grouped_id", None)}
    # A shared web page can carry the canonical URL even if the text is just a short link.
    web = getattr(getattr(message, "media", None), "webpage", None)
    if web and getattr(web, "url", None):
        normalized["entities"].append({"url": web.url, "type": "webpage"})
    from .media import telegram_descriptor
    normalized['media_descriptor'] = telegram_descriptor(normalized, raw)
    return normalized, raw


async def sync_pass(client, store, entity, chat_id: str, reconcile: bool = False, progress=None) -> dict:
    started = time.monotonic()
    if reconcile:
        # Every store call waits on the SQLite write lock; run it off the event loop so the
        # status page keeps answering while a reconcile pass or a translation batch writes.
        await asyncio.to_thread(store.begin_reconcile, chat_id)
    state = await asyncio.to_thread(store.sync_state, chat_id)
    cursor = state["reconcile_cursor"] if reconcile else state["history_cursor"]
    # Bound this pass to a snapshot head. New arrivals are covered by the next pass.
    latest = await client.get_messages(entity, limit=1)
    head = latest[0].id if latest else 0
    totals = {"messages": 0, "new": 0, "duplicates": 0}
    changes = processed = 0
    if head > cursor:
        async for message in client.iter_messages(entity, limit=None, min_id=cursor, max_id=head + 1,
                                                   reverse=True, wait_time=1):
            normalized, raw = normalize_message(message, entity, chat_id)
            result = await asyncio.to_thread(store.ingest_history, normalized, raw, chat_id, reconcile)
            totals["messages"] += 1
            changes += result['version_changed']
            processed += result['processed']
            for key in ("new", "duplicates"):
                totals[key] += result[key]
            if progress:
                progress(result)
    metrics = dict(messages=totals['messages'], versions=changes, processed=processed,
                   new=totals['new'], seconds=round(time.monotonic()-started, 2))
    await asyncio.to_thread(store.complete_sync, chat_id, reconcile, metrics)
    return totals


def show_status(store, new: int, duplicates: int, phase: str):
    status = store.status()
    text = f"{phase} | 新增收藏 {new} | 跳过重复 {duplicates} | 正文获取失败 {status['body_failures']} | 内容待补充 {status['partial_contents']} | 待补全任务 {status['pending_tasks']}"
    _safe_print(text, flush=True)
    logging.getLogger("collectkb.status").info(text)


async def fetch_worker(store, stop):
    from .worker import _remember, report_worker
    next_heartbeat = 0
    while not stop.is_set():
        try:
            processed = await asyncio.to_thread(process_one, store)
            if time.monotonic() >= next_heartbeat:
                await report_worker(store, 'body')
                await asyncio.to_thread(store.set_meta, "worker_last_error", "")
                next_heartbeat = time.monotonic() + 30
        except Exception as exc:
            processed = False
            await report_worker(store, 'body', type(exc).__name__)
            next_heartbeat = 0
            await asyncio.to_thread(_remember, store, "worker_last_error", type(exc).__name__)
            log.warning("正文处理暂时失败（%s），任务已保留", type(exc).__name__)
        if not processed:
            try:
                await asyncio.wait_for(stop.wait(), 2)
            except TimeoutError:
                pass


# Rebuild the client after this many consecutive failures even if the proxy looks the
# same: a half-dead connection (sleep/wake, TUN toggled, proxy restarted) is not
# distinguishable from a working one until a request fails, and the old socket stays.
CLIENT_REBUILD_AFTER = 2
# A single sync pass that cannot finish in this long is treated as a dead connection.
SYNC_TIMEOUT_SECONDS = 300
# Normal polling interval; the value the status page treats as the healthy cadence.
POLL_SECONDS = 15
# Full history reconciliation (edits and repairs). Cheap now: an unchanged message is
# detected by its stored digest and skipped without touching the task queue.
RECONCILE_SECONDS = float(os.environ.get("COLLECTKB_RECONCILE_SECONDS") or 900)


def _mark_state(store, state, error=None):
    """Record sync state for the status page; a failed report must not stop the loop."""
    try:
        store.set_meta("last_poll_state", state)
        if error is not None:
            store.set_meta("last_poll_error", error)
    except Exception:
        pass


class _ChannelSession:
    """One Telegram client and the media task bound to it.

    A long-running collector cannot keep the client it opened at startup: the proxy
    tool may move port, switch between TUN and system-proxy modes, or restart, and a
    client built earlier keeps dialling the old address. The client is replaced as a
    unit together with its media task, so no media download outlives the client it was
    started with.
    """

    def __init__(self, store, stop, factory=None):
        self.store = store
        self.stop = stop
        self.factory = factory or make_client
        self.client = None
        self.entity = None
        self.chat_id = None
        self.media_task = None
        self.proxy = None

    async def open(self):
        """Release any old client, then read the proxy again and connect through it."""
        from .worker import media_worker, recover_media
        await self.close()
        self.proxy = telegram_proxy()[0]
        client = self.factory()
        try:
            if not client.is_connected():
                await asyncio.wait_for(client.connect(), 60)
            if not await client.is_user_authorized():
                _mark_state(self.store, "auth_required", "尚未登录或授权已失效，请双击 login.cmd")
                raise RuntimeError("尚未登录或授权已失效，请双击 login.cmd，由本人在本机完成验证")
            me = await client.get_me()
            if me.bot:
                _mark_state(self.store, "auth_required", "历史同步需要用户账号，请运行 login.cmd")
                raise RuntimeError("历史同步需要用户账号，请运行 login.cmd")
            entity, chat_id = await resolve_channel(client)
            self.store.bind_channel(chat_id, str(me.id))
            # A cancelled media task may have left its stage marked running.
            recover_media(self.store, telegram=True)
            self.client, self.entity, self.chat_id = client, entity, chat_id
            self.media_task = asyncio.create_task(media_worker(self.store, self.stop, client, entity))
            return me
        except BaseException:
            try:
                await client.disconnect()
            except Exception:
                pass
            raise

    async def close(self):
        task, self.media_task = self.media_task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        client, self.client = self.client, None
        self.entity = self.chat_id = None
        if client is not None:
            try:
                await client.disconnect()
            except Exception:
                pass

    def proxy_changed(self) -> bool:
        try:
            return telegram_proxy()[0] != self.proxy
        except Exception:
            return False


async def collect_history(store, once=False, *, client_factory=None, stop=None, with_body_worker=False):
    from .worker import report_worker
    from telethon.errors import AuthKeyError, FloodWaitError, RPCError, UnauthorizedError
    (ROOT / "config").mkdir(exist_ok=True)
    with CollectorLock(store.path.parent), CollectorLock(ROOT / "config"):
        stop = stop or asyncio.Event()
        worker = None
        body_lock = None
        if with_body_worker:
            # 仅在独立运行 `kb.cmd collect` 且 Web 未持有正文锁时启动本地正文 worker。
            try:
                body_lock = CollectorLock(store.path.parent, "body-worker.lock")
                body_lock.__enter__()
                store.recover_jobs()
                worker = asyncio.create_task(fetch_worker(store, stop))
            except RuntimeError:
                body_lock = None
                worker = None
        session = _ChannelSession(store, stop, client_factory)
        new = duplicates = 0
        def progress(result):
            nonlocal new, duplicates
            new += result["new"]
            duplicates += result["duplicates"]
            if result["new"]:
                show_status(store, new, duplicates, "已保存原始消息，正在补全正文")
        next_reconcile = 0
        failures = 0
        last_display = None
        last_display_time = 0
        try:
            while not stop.is_set():
                try:
                    if session.client is None:
                        await session.open()
                    else:
                        if not session.client.is_connected():
                            await session.client.connect()
                        if not await session.client.is_user_authorized():
                            _mark_state(store, "auth_required", "尚未登录或授权已失效，请双击 login.cmd")
                            raise RuntimeError("尚未登录或授权已失效，请双击 login.cmd，由本人在本机完成验证")
                        me = await session.client.get_me()
                        if me.bot:
                            raise RuntimeError("历史同步需要用户账号，请运行 login.cmd")
                    full = time.monotonic() >= next_reconcile
                    if full and last_display is None:
                        show_status(store, new, duplicates, "正在核对频道历史")
                    # A half-open socket can otherwise block a pass forever after sleep/wake.
                    await asyncio.wait_for(
                        sync_pass(session.client, store, session.entity, session.chat_id, full, progress),
                        SYNC_TIMEOUT_SECONDS)
                    if full:
                        next_reconcile = time.monotonic() + RECONCILE_SECONDS
                    store.set_meta("last_poll", str(time.time()))
                    store.set_meta("last_poll_error", "")
                    store.set_meta("last_poll_state", "ok")
                    await report_worker(store, 'telegram')
                    if failures:
                        try:
                            store.set_meta("last_poll_recovered", str(time.time()))
                        except Exception:
                            pass
                    save_encrypted("mtproto-session.dpapi", session.client.session.save())
                    failures = 0
                    status = store.status()
                    # Re-reading known links is routine reconciliation, not new user activity.
                    display = (new, status["body_failures"], status["partial_contents"], status["pending_tasks"])
                    if display != last_display or time.monotonic() - last_display_time >= 1800:
                        show_status(store, new, duplicates, "历史核对完成，等待新收藏")
                        last_display, last_display_time = display, time.monotonic()
                    if once:
                        return
                    try:
                        await asyncio.wait_for(stop.wait(), POLL_SECONDS)
                    except TimeoutError:
                        pass
                except (AuthKeyError, UnauthorizedError):
                    _mark_state(store, "auth_required", "Telegram 授权已失效，请双击 login.cmd 重新登录")
                    raise RuntimeError("Telegram 授权已失效，请双击 login.cmd 重新登录") from None
                except (OSError, ConnectionError, TimeoutError, RPCError) as exc:
                    failures += 1
                    await report_worker(store, 'telegram', type(exc).__name__)
                    delay = exc.seconds + 1 if isinstance(exc, FloodWaitError) else min(60, 2 ** min(failures, 6))
                    # A bare type name left the user unable to tell a network problem from
                    # an expired session, so record why sync is paused without the proxy URL.
                    hint = "Telegram 限流，等待后自动重试" if isinstance(exc, FloodWaitError) else "请检查网络或代理设置"
                    _mark_state(store, "retrying", f"{type(exc).__name__}：{hint}，进度已保留")
                    log.warning("频道同步暂时失败（%s），进度已保留，等待 %s 秒", type(exc).__name__, delay)
                    _safe_print(f"Telegram 暂时不可用（{type(exc).__name__}），保留进度，{delay} 秒后重试", flush=True)
                    # Rebuild only when the proxy setting moved or the same client keeps
                    # failing; a healthy connection is never replaced by a health check.
                    if session.client is not None and (session.proxy_changed() or failures >= CLIENT_REBUILD_AFTER):
                        _mark_state(store, "reconnecting", f"{type(exc).__name__}：正在重建 Telegram 连接，进度已保留")
                        log.warning("重建 Telegram 客户端（连续失败 %s 次）", failures)
                        await session.close()
                    # Respect the complete server flood wait; remain cancellable while waiting.
                    while delay > 0 and not stop.is_set():
                        try:
                            await asyncio.wait_for(stop.wait(), min(delay, 30))
                        except TimeoutError:
                            pass
                        delay -= min(delay, 30)
        finally:
            stop.set()
            # A body worker that already failed must not skip media cancellation and
            # disconnection: a supervisor restart relies on the old client being gone.
            if worker is not None:
                try:
                    await worker
                except Exception:
                    pass
            if body_lock is not None:
                body_lock.__exit__(None, None, None)
            await session.close()
