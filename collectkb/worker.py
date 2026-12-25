"""One resumable multimedia worker; Telegram keeps its own existing sync loop."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from .config import data_dir, ROOT
from .media import NeedsInput, download_one, telegram_download_one

log = logging.getLogger("collectkb")


def _remember(store, key, value):
    """A failure report must never take the supervisor down with it."""
    try:
        store.set_meta(key, value)
        return True
    except Exception:
        return False


async def report_worker(store, name, error=None):
    try:
        await asyncio.to_thread(store.record_worker_health, name, error)
    except Exception:
        # Health reporting must not interrupt the work it describes.
        pass


async def supervise(store, factory, stop, *, error_key, label, retryable=(),
                    delays=(15, 30, 60, 120, 300), worker_name=None, repeat_on_return=False):
    """Run one long-lived loop and restart it after a transient failure.

    A network or database hiccup used to end channel sync until the whole service
    was restarted, and `start.cmd` only reopens the existing page, so the archive
    could silently stop. Transient errors are retried with backoff; configuration
    and authorisation errors are recorded and retried slowly, because a fresh login
    only takes effect when the client is rebuilt. Cancellation from a shutting-down
    service is re-raised, never swallowed.
    """
    attempt = 0
    while not stop.is_set():
        started = time.monotonic()
        try:
            await factory()
            if not repeat_on_return or stop.is_set():
                return
            raise RuntimeError('后台循环已提前退出')
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if time.monotonic() - started >= 300:
                attempt = 0
            transient = isinstance(exc, (OSError, ConnectionError, TimeoutError, sqlite3.OperationalError) + tuple(retryable))
            await asyncio.to_thread(_remember, store, error_key, f"{label}中断（{type(exc).__name__}）：{str(exc)[:200]}")
            if worker_name:
                await report_worker(store, worker_name, type(exc).__name__)
            if transient:
                delay = delays[min(attempt, len(delays) - 1)]
                attempt += 1
                log.warning("%s interrupted (%s), retrying in %ss", label, type(exc).__name__, delay)
            else:
                # Authorisation and configuration errors need the user to act, but every
                # restart rebuilds the client from the saved session, so retrying slowly
                # lets a fresh login resume sync without restarting the whole service.
                delay = delays[-1] if delays else 300
                log.warning("%s stopped after %s; retrying in %ss in case it is fixed",
                            label, type(exc).__name__, delay)
            try:
                await asyncio.wait_for(stop.wait(), delay)
            except TimeoutError:
                pass


def _repair_mojibake(text: str) -> str:
    """Undo UTF-8 bytes that were decoded as GBK/latin-1 into Chinese-looking garbage."""
    for encoding in ('gbk', 'latin-1'):
        try:
            repaired = text.encode(encoding).decode('utf-8')
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if repaired and repaired != text:
            return repaired
    return text


def decode_diagnostic(data: bytes) -> str:
    """Decode a child's diagnostic without assuming the console code page.

    ``analysis.py`` writes UTF-8 bytes. Older child builds, FFmpeg and third-party tools can
    still emit the locale code page, so try UTF-8 first, then GBK, then a lossless byte view,
    and repair text that was already stored as mojibake by an earlier version.
    """
    raw = bytes(data or b'')
    for encoding in ('utf-8', 'gbk', 'latin-1'):
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        if '\ufffd' not in text:
            return _repair_mojibake(text)
    return _repair_mojibake(raw.decode('utf-8', 'replace'))


async def media_worker(store, stop, client=None, entity=None):
    from .multistore import MediaLeaseLost, media_task_scope
    child = None
    next_heartbeat = 0
    had_claim_error = False
    name = 'telegram_download' if client else 'media'
    try:
        while not stop.is_set():
            try:
                task = await asyncio.to_thread(store.claim_media_task, None, client is not None)
                if had_claim_error and not client:
                    await asyncio.to_thread(_remember, store, 'media_worker_error', '')
                    had_claim_error = False
                if time.monotonic() >= next_heartbeat:
                    await report_worker(store, name)
                    next_heartbeat = time.monotonic() + 30
            except Exception as exc:
                # A transient database lock used to end this coroutine for the rest of the
                # service, silently stopping all media work. Report it and keep the loop alive.
                await report_worker(store, name, type(exc).__name__)
                if not client and not had_claim_error:
                    await asyncio.to_thread(_remember, store, 'media_worker_error', type(exc).__name__)
                    had_claim_error = True
                next_heartbeat = 0
                try:
                    await asyncio.wait_for(stop.wait(), 1)
                except TimeoutError:
                    pass
                continue
            if not task:
                try:
                    await asyncio.wait_for(stop.wait(), 2)
                except TimeoutError:
                    pass
                continue
            try:
                if task['stage'] == 'download':
                    with media_task_scope(task['id'], task.get('lease_token')):
                        if client:
                            await asyncio.wait_for(telegram_download_one(client, entity, store, task), 1800)
                        else:
                            await asyncio.to_thread(download_one, store, task)
                else:
                    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', HF_HOME=str(data_dir() / 'models' / 'huggingface'),
                               XDG_CACHE_HOME=str(data_dir() / 'cache'), TEMP=str(data_dir() / 'tmp'), TMP=str(data_dir() / 'tmp'),
                               COLLECTKB_TASK_INPUT_KEY=str(task.get('input_key') or ''),
                               COLLECTKB_TASK_ID=str(task['id']), COLLECTKB_TASK_LEASE=task['lease_token'])
                    (data_dir() / 'tmp').mkdir(parents=True, exist_ok=True)
                    kwargs = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == 'nt' else {}
                    child = await asyncio.create_subprocess_exec(sys.executable, '-m', 'collectkb.analysis', task['stage'], task['object_key'], str(store.path),
                              cwd=ROOT, env=env, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE, **kwargs)
                    try:
                        _, errors = await asyncio.wait_for(child.communicate(), 7000)
                    except TimeoutError:
                        child.kill()
                        await child.wait()
                        raise RuntimeError('解析达到两小时时限，已保存的分段结果将在重试时复用') from None
                    if child.returncode:
                        # Keep only the subprocess's bounded final diagnostic, rather than model download logs.
                        message = decode_diagnostic(errors).strip().splitlines()[-1:]
                        error = message[0][-600:] if message else '本地解析进程退出'
                        if child.returncode == 20:
                            raise NeedsInput(error)
                        if child.returncode == 21:
                            raise MediaLeaseLost()
                        raise RuntimeError(error)
                    child = None
                # Every task write can wait for the SQLite write lock; keep it off the event
                # loop or the status page stops answering while a card finishes.
                state = await asyncio.to_thread(store.finish_media_task, task)
                await report_worker(store, name)
            except NeedsInput as exc:
                await asyncio.to_thread(store.finish_media_task, task, str(exc), True)
            except MediaLeaseLost:
                continue
            except asyncio.CancelledError:
                await asyncio.to_thread(store.finish_media_task, task, '服务停止，已保留阶段结果等待恢复')
                raise
            except Exception as exc:
                # HTTP request exceptions may contain URLs; report only a safe type for downloads.
                error = str(exc)[:600] if isinstance(exc, (RuntimeError, ValueError)) else type(exc).__name__
                await report_worker(store, name, type(exc).__name__)
                await asyncio.to_thread(store.finish_media_task, task, error)
    finally:
        if child and child.returncode is None:
            child.kill()
            await child.wait()


def start_local_ollama(executable):
    env = dict(os.environ, OLLAMA_MODELS=str(data_dir() / 'models' / 'ollama'), OLLAMA_HOST='127.0.0.1:11434',
               OLLAMA_MAX_LOADED_MODELS='1', OLLAMA_NUM_PARALLEL='1', OLLAMA_NO_CLOUD='1')
    kwargs = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == 'nt' else {}
    with (data_dir() / 'ollama.log').open('ab') as output:
        return subprocess.Popen([str(executable), 'serve'], env=env, stdout=output, stderr=output, **kwargs)


def stop_local_ollama(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(5)


async def watch_local_ollama(store, stop, executable, interval=10):
    """Watch the configured local endpoint, restarting only our child process."""
    import httpx
    process, offline_since = None, None
    try:
        async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
            while not stop.is_set():
                if process is not None and process.poll() is not None:
                    raise RuntimeError('本机 Ollama 进程已退出')
                try:
                    (await client.get('http://127.0.0.1:11434/api/tags')).raise_for_status()
                except httpx.HTTPError as exc:
                    await report_worker(store, 'ollama', type(exc).__name__)
                    if process is None:
                        process = start_local_ollama(executable)
                    if offline_since is None:
                        offline_since = time.monotonic()
                    elif time.monotonic() - offline_since >= 60:
                        raise RuntimeError('本机 Ollama 端口长时间不可用') from exc
                else:
                    offline_since = None
                    await report_worker(store, 'ollama')
                try:
                    await asyncio.wait_for(stop.wait(), interval)
                except TimeoutError:
                    pass
    finally:
        if process is not None:
            await asyncio.to_thread(stop_local_ollama, process)


def recover_media(store, telegram=False):
    # Call only while owning the corresponding singleton lock.
    with store.connect() as db:
        condition = "stage='download' AND object_key IN (SELECT cast(id AS TEXT) FROM media_sources WHERE json_extract(descriptor,'$.transport')='telegram')" if telegram else "(stage!='download' OR object_key IN (SELECT cast(id AS TEXT) FROM media_sources WHERE json_extract(descriptor,'$.transport')!='telegram'))"
        db.execute("UPDATE media_tasks SET state='pending',lease_until=0,lease_token='',next_at=0 "
                   "WHERE state='running' AND " + condition)
        if not telegram:
            # One-time retry of precisely the legacy Douyin adapter failures.
            if not db.execute("SELECT 1 FROM meta WHERE key='douyin_playback_adapter_v1'").fetchone():
                db.execute("UPDATE media_tasks SET state='pending',attempts=0,next_at=0,last_error=NULL WHERE stage='download' AND state='blocked' AND last_error LIKE '抖音公开下载不可用%' AND NOT EXISTS(SELECT 1 FROM meta a WHERE a.key='alias:'||media_tasks.entry_id) AND object_key IN (SELECT cast(id AS TEXT) FROM media_sources WHERE json_extract(descriptor,'$.transport')='external')")
                db.execute("INSERT INTO meta VALUES ('douyin_playback_adapter_v1','1')")
            # V5 不再清理已下载的在线视频原件，确保本地永久可播放


async def fetch_worker(store, stop):
    """消费持久化正文抓取队列（X / GitHub / 通用网页）。"""
    from .fetch import process_one
    next_heartbeat = 0
    while not stop.is_set():
        try:
            processed = await asyncio.to_thread(process_one, store)
            if time.monotonic() >= next_heartbeat:
                await report_worker(store, 'body')
                await asyncio.to_thread(_remember, store, "worker_last_error", "")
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


async def body_worker_loop(store, stop):
    """持有独立 body-worker.lock 的正文抓取主循环，避免与 CLI/Telegram 互相重置任务。"""
    from .collector import CollectorLock
    with CollectorLock(store.path.parent, 'body-worker.lock'):
        await asyncio.to_thread(store.recover_jobs)
        await fetch_worker(store, stop)


def health():
    from importlib.util import find_spec
    import httpx
    result = {name: find_spec(name) is not None for name in ('rapidocr', 'faster_whisper', 'av', 'imageio_ffmpeg')}
    try:
        result['ollama_models'] = [m['name'] for m in httpx.get('http://127.0.0.1:11434/api/tags', timeout=2, trust_env=False).json()['models']]
    except Exception:
        result['ollama_models'] = []
    return result
