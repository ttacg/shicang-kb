"""Content-addressed files, bounded public downloads and Telegram originals."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
from urllib.parse import urlsplit

import httpx

from .config import data_dir, settings


class NeedsInput(RuntimeError):
    """Public access or a local dependency is missing; do not spin automatic retries."""


def media_root() -> Path:
    return Path(os.environ.get('COLLECTKB_MEDIA_DIR') or settings().get('media_dir') or data_dir() / 'media').resolve()


def cache_root() -> Path:
    p = data_dir() / 'models'
    p.mkdir(parents=True, exist_ok=True)
    return p


def max_bytes():
    return int(settings().get('max_media_bytes', 2 * 1024 ** 3))


def public_url(url):
    u = urlsplit(url)
    if u.scheme not in ('https', 'http') or not u.hostname or u.username or u.password or (u.port and u.port not in (80, 443)):
        raise NeedsInput('只允许公开 HTTP/HTTPS 媒体链接')
    try:
        addresses = socket.getaddrinfo(u.hostname, u.port or (443 if u.scheme == 'https' else 80), type=socket.SOCK_STREAM)
    except OSError:
        raise RuntimeError('媒体域名解析失败') from None
    if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
        raise NeedsInput('拒绝访问本机或内网地址')
    return url


def telegram_descriptor(message, raw=None):
    media = (raw or {}).get('media') or {}
    # A webpage's photo/document is only a preview, never a Telegram original.
    if media.get('_') == 'MessageMediaWebPage':
        return None
    photo = media.get('photo') or {}
    document = media.get('document') or {}
    if photo.get('id'):
        return dict(transport='telegram', expected='image', media_id=str(photo['id']))
    if document.get('id'):
        mime = document.get('mime_type', '')
        if mime.startswith(('video/', 'image/', 'audio/')):
            return dict(transport='telegram', expected=mime.split('/')[0], media_id=str(document['id']))
    if message.get('photo'):
        p = max(message['photo'], key=lambda p: (p.get('width', 0) * p.get('height', 0), p.get('file_size', 0)))
        return dict(transport='telegram', expected='image', file_id=p['file_id'], file_unique_id=p.get('file_unique_id'))
    for kind in ('video', 'animation', 'audio', 'document'):
        p = message.get(kind)
        if p and (kind != 'document' or p.get('mime_type', '').startswith(('image/', 'video/', 'audio/'))):
            return dict(transport='telegram', expected='video' if kind == 'animation' else kind,
                        file_id=p['file_id'], file_unique_id=p.get('file_unique_id'))
    return message.get('media_descriptor')


def temp_file() -> Path:
    folder = media_root() / '.incoming'
    folder.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=folder, suffix='.part')
    os.close(fd)
    return Path(name)


def sniff(path):
    from PIL import Image
    with path.open('rb') as stream:
        head = stream.read(32)
    if head.startswith((b'\x89PNG', b'\xff\xd8\xff', b'GIF8', b'BM', b'RIFF')):
        try:
            with Image.open(path) as image:
                image.verify()
                fmt = image.format.lower()
            return {'jpeg': ('image/jpeg', '.jpg'), 'png': ('image/png', '.png'), 'webp': ('image/webp', '.webp'),
                    'gif': ('image/gif', '.gif'), 'bmp': ('image/bmp', '.bmp')}[fmt]
        except (OSError, ValueError, KeyError):
            if head.startswith(b'RIFF') and head[8:12] == b'WAVE':
                return 'audio/wav', '.wav'
            raise ValueError('图片文件损坏或格式不支持') from None
    if head[4:8] == b'ftyp':
        return 'video/mp4', '.mp4'
    if head.startswith(b'\x1aE\xdf\xa3'):
        return 'video/webm', '.webm'
    if head.startswith(b'ID3') or head[:2] in (b'\xff\xfb', b'\xff\xf3', b'\xff\xf2'):
        return 'audio/mpeg', '.mp3'
    if head.startswith(b'OggS'):
        return 'audio/ogg', '.ogg'
    raise ValueError('只接受真实图片、MP4/WebM 视频或音频文件；不接受网页和可执行文件')


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def commit_file(store, path, source_id, expected=None):
    from .multistore import guard_media_write
    path = Path(path)
    size = path.stat().st_size
    if not 0 < size <= max_bytes():
        raise ValueError('媒体为空或超过单文件大小限制')
    mime, ext = sniff(path)
    if expected in ('image', 'video', 'audio') and not mime.startswith(expected + '/'):
        raise ValueError('下载内容与原始媒体类型不符，可能是预览图')
    sha = digest_file(path)
    relative = f'objects/{sha[:2]}/{sha}{ext}'
    dest = media_root() / relative
    with path.open('r+b') as f:
        os.fsync(f.fileno())
    with store.connect() as db:
        import time
        guard_media_write(db)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if digest_file(dest) != sha:
                raise RuntimeError('现有媒体校验失败，保留原文件等待检查')
            path.unlink()
        else:
            # The durable file precedes its database reference.
            path.replace(dest)
        db.execute('INSERT OR IGNORE INTO media_files(sha256,relative_path,mime,size,created) VALUES (?,?,?,?,?)', (sha, relative, mime, size, time.time()))
        db.execute("UPDATE media_files SET metadata=json_remove(metadata,'$.cache_removed') WHERE sha256=?", (sha,))
        db.execute("UPDATE media_sources SET sha256=?,state='ready',last_error=NULL WHERE id=?", (sha, source_id))
        pid = db.execute('SELECT entry_id FROM entry_media WHERE source_id=? LIMIT 1', (source_id,)).fetchone()[0]
        store.queue_stage(db, 'probe', sha, pid)
        store.queue_cards(db, sha)
    return sha


def file_path(store, sha):
    with store.connect() as db:
        row = db.execute('SELECT relative_path FROM media_files WHERE sha256=?', (sha,)).fetchone()
    if not row:
        raise KeyError('媒体文件不存在')
    path = (media_root() / row[0]).resolve()
    if not path.is_relative_to(media_root()) or not path.is_file():
        raise FileNotFoundError('媒体文件缺失，请从备份恢复')
    return path


def covered_seconds(spans):
    """Total time covered by possibly overlapping (start, end) spans."""
    total, end = 0.0, None
    for start, stop in sorted((float(s), float(e if e is not None else s)) for s, e in spans
                              if s is not None):
        start, stop = max(0.0, start), max(float(start), stop)
        if end is None or start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


def cleanup_online_cache(store, pid):
    """V5 资产保护策略：永久保留已下载的抖音/X 原视频，不再自动清理播放缓存。"""
    return None


def download_http(url, path):
    public_url(url)
    with httpx.Client(timeout=httpx.Timeout(90, connect=20), follow_redirects=False) as client:
        for _ in range(6):
            public_url(url)
            with client.stream('GET', url, headers={'User-Agent': 'CollectKB/2.0 personal archive'}) as response:
                if response.is_redirect:
                    from urllib.parse import urljoin
                    url = urljoin(url, response.headers['location'])
                    continue
                if response.status_code in (401, 403, 429):
                    raise NeedsInput(f'媒体访问受限（HTTP {response.status_code}），可补传原文件')
                response.raise_for_status()
                if int(response.headers.get('content-length', 0)) > max_bytes():
                    raise ValueError('媒体超过单文件大小限制')
                total = 0
                with path.open('wb') as f:
                    for chunk in response.iter_bytes(1024 * 1024):
                        total += len(chunk)
                        if total > max_bytes():
                            raise ValueError('媒体超过单文件大小限制')
                        f.write(chunk)
                return
    raise NeedsInput('媒体重定向次数过多，保留原链接')


def download_external(url, path):
    public_url(url)
    host = (urlsplit(url).hostname or '').lower()
    if host not in {'v.douyin.com', 'www.douyin.com', 'douyin.com'}:
        return download_http(url, path)
    from .online_video import acquire
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        items, _ = acquire(url, folder)
        if len(items) != 1:
            raise NeedsInput('[ordered_images] 此作品为多图，请通过媒体队列读取完整图片组')
        shutil.copyfile(items[0]['path'], path)


def download_one(store, task):
    with store.connect() as db:
        source = dict(db.execute('SELECT * FROM media_sources WHERE id=?', (task['object_key'],)).fetchone())
    descriptor = json.loads(source['descriptor'])
    from .online_video import is_douyin, download_work
    online = descriptor['transport'] == 'external' and is_douyin(descriptor.get('url', ''))
    if online:
        if not source['sha256'] or not descriptor.get('acquisition', {}).get('complete'):
            return download_work(store, source, descriptor)
        try:
            file_path(store, source['sha256'])
            return
        except FileNotFoundError:
            return download_work(store, source, descriptor)
    if source['sha256']:
        file_path(store, source['sha256'])
        return
    if descriptor['transport'] == 'telegram':
        raise NeedsInput('等待 Telegram 账号连接下载原件')
    path = temp_file()
    try:
        (download_external if descriptor['transport'] == 'external' else download_http)(descriptor['url'], path)
        commit_file(store, path, source['id'], descriptor.get('expected'))
    finally:
        path.unlink(missing_ok=True)


async def telegram_download_one(client, entity, store, task):
    from .mtproto import normalize_message
    from telethon.utils import get_peer_id
    with store.connect() as db:
        source = dict(db.execute('SELECT * FROM media_sources WHERE id=?', (task['object_key'],)).fetchone())
    desc = json.loads(source['descriptor'])
    if str(get_peer_id(entity)) != str(desc['chat_id']):
        raise NeedsInput('媒体来自其他 Telegram 频道，请切换到对应频道后下载或手动补传')
    if source['sha256']:
        file_path(store, source['sha256'])
        return
    message = await client.get_messages(entity, ids=int(desc['message_id']))
    if not message or not message.media:
        raise NeedsInput('Telegram 原始媒体已删除或不可访问，可手动补传')
    normalized, raw = normalize_message(message, entity, desc['chat_id'])
    current = telegram_descriptor(normalized, raw)
    if not current or (desc.get('media_id') and current.get('media_id') != desc['media_id']):
        raise NeedsInput('Telegram 消息原件已改变，等待同步新版本或手动补传')
    if getattr(getattr(message, 'document', None), 'size', 0) > max_bytes():
        raise NeedsInput('Telegram 文件超过单文件大小限制')
    path = temp_file()
    try:
        async def progress(received, total):
            if received > max_bytes():
                raise ValueError('媒体超过单文件大小限制')
        with path.open('wb') as output:
            await client.download_media(message, file=output, progress_callback=progress)
        import asyncio
        await asyncio.to_thread(commit_file, store, path, source['id'], desc.get('expected'))
    finally:
        path.unlink(missing_ok=True)


def supplement(store, path, filename, pid=None):
    import time
    import uuid
    path = Path(path)
    # Verify before creating an entry, preventing empty collections on rejected uploads.
    sniff(path)
    if pid:
        store.get(pid)
    with store.connect() as db:
        if not pid:
            pid = 'upload:' + uuid.uuid4().hex
            store.create_local(db, pid, '', Path(filename).name, 'upload')
        sid = store.attach_source(db, pid, 'upload:' + uuid.uuid4().hex,
                                  dict(transport='upload', filename=Path(filename).name), position=int(time.time() * 1000))
    sha = commit_file(store, path, sid)
    with store.connect() as db:
        db.execute("UPDATE media_tasks SET state='done',last_error=NULL WHERE stage='download' AND object_key=?", (str(sid),))
    store.reindex(pid)
    return dict(id=pid, sha256=sha)
