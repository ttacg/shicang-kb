"""One cross-process Ollama slot; media may finish between translation batches."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import sqlite3
import time

from .collector import CollectorLock
from .config import data_dir

CURRENT = ContextVar('collectkb_inference', default=None)


class ModelBusy(RuntimeError):
    pass


@contextmanager
def inference_slot(kind, store=None, wait=False):
    folder = data_dir() / 'tmp'
    reservation = None
    lock = None
    started = time.monotonic()
    deadline = started + (600 if wait else 0)
    try:
        # A media reservation remains locked while waiting and during inference.
        # Translation probes it briefly, so a waiting media request gets the next turn.
        while True:
            try:
                reservation = CollectorLock(folder, 'inference-media.lock')
                reservation.__enter__()
                break
            except RuntimeError:
                reservation = None
                if not wait or time.monotonic() >= deadline:
                    raise ModelBusy('media') from None
                time.sleep(.1)
        if kind == 'translation':
            reservation.__exit__()
            reservation = None
        while True:
            try:
                lock = CollectorLock(folder, 'inference.lock')
                lock.__enter__()
                break
            except RuntimeError:
                lock = None
                if not wait or time.monotonic() >= deadline:
                    raise ModelBusy('model') from None
                time.sleep(.1)
        active = dict(kind=kind, pid=os.getpid(), started=time.time(),
                      wait_seconds=round(time.monotonic()-started, 3))
        token = CURRENT.set((store, active))
        try:
            if store:
                store.set_meta('inference_active', json.dumps(active))
            yield
        finally:
            try:
                if store:
                    store.set_meta('inference_active', '')
            finally:
                CURRENT.reset(token)
    finally:
        if lock:
            lock.__exit__()
        if reservation:
            reservation.__exit__()


def chat_request(body, timeout):
    """Fixed local endpoint, with bounded credential-free performance history."""
    import httpx
    started = time.monotonic()
    with httpx.Client(timeout=timeout, trust_env=False) as client:
        response = client.post('http://127.0.0.1:11434/api/chat', json=body)
    response.raise_for_status()
    data = response.json()
    current = CURRENT.get()
    if current and current[0]:
        store, active = current
        event = dict(kind=active['kind'], at=time.time(), model=body['model'],
                     seconds=round(time.monotonic()-started, 3),
                     input_tokens=data.get('prompt_eval_count', 0),
                     output_tokens=data.get('eval_count', 0),
                     load_seconds=round(data.get('load_duration', 0)/1e9, 3),
                     done_reason=data.get('done_reason'))
        try:
            with store.connect() as db:
                db.execute('PRAGMA busy_timeout=200')
                db.execute('BEGIN IMMEDIATE')
                row = db.execute("SELECT value FROM meta WHERE key='inference_recent'").fetchone()
                recent = json.loads(row[0]) if row else []
                recent.append(event)
                db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',
                           ('inference_recent', json.dumps(recent[-40:])))
        except (sqlite3.OperationalError, json.JSONDecodeError):
            # A counter must never discard valid model output or consume a retry.
            pass
    return data


def active_job(store):
    active = json.loads(store.meta('inference_active') or 'null')
    # A killed process cannot leave an indefinitely "running" indicator.
    if active and time.time()-active['started'] > 720:
        return None
    return active


def runtime_status(store):
    return dict(active=active_job(store), recent=json.loads(store.meta('inference_recent', '[]')),
                policy='media_between_translation_batches')
