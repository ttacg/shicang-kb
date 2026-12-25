"""Small anonymous Douyin playback adapter. No login profile or download endpoint."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.parse import unquote, urljoin, urlsplit

import httpx

from .config import settings
from .media import NeedsInput, max_bytes, public_url, sniff

HOSTS = {'v.douyin.com', 'www.douyin.com', 'douyin.com'}


def is_douyin(url):
    return (urlsplit(url).hostname or '').lower() in HOSTS


class VideoAccessError(RuntimeError):
    def __init__(self, status, reason, **facts):
        self.facts = dict(status=status, reason=reason, **facts)
        super().__init__(f'[{status}] {reason}')


def find_work(value, work_id):
    """Reject recommendations, covers and background music by exact work identity."""
    if isinstance(value, dict):
        identity = value.get('aweme_id', value.get('awemeId'))
        if str(identity) == work_id and ('video' in value or 'images' in value):
            return value
        for child in value.values():
            if result := find_work(child, work_id):
                return result
    elif isinstance(value, list):
        for child in value:
            if result := find_work(child, work_id):
                return result
    return None


def rendered_work(state, work_id):
    """Read public hydration data, including the current React Flight envelope."""
    if result := find_work(state.get('router'), work_id):
        return result
    try:
        if result := find_work(json.loads(unquote(state.get('render') or '{}')), work_id):
            return result
    except (ValueError, TypeError):
        pass
    # Flight records can be split between chunks. Join before decoding records.
    payload = ''.join(c[1] for c in state.get('flight', []) if isinstance(c, list) and len(c) > 1 and isinstance(c[1], str))
    for line in payload.splitlines():
        if work_id not in line or ':' not in line:
            continue
        try:
            if result := find_work(json.loads(line.split(':', 1)[1]), work_id):
                return result
        except (ValueError, TypeError):
            continue
    return None


def playback_items(work):
    images = work.get('images')
    if isinstance(images, list) and images:
        if len(images) > 60:
            raise VideoAccessError('media_unavailable', '图文超过60张，停止自动处理')
        items = [(im.get('url_list') or im.get('urlList') or [], 'image') for im in images]
    else:
        video = work.get('video') or {}
        # Playback addresses only. Never substitute download_addr, a cover, or a music URL.
        address = video.get('play_addr_h264') or video.get('playAddrH264') or video.get('play_addr') or video.get('playAddr') or {}
        if isinstance(address, list):
            address = {'urlList': address}
        items = [(address.get('url_list') or address.get('urlList') or [], 'video')]
    if any(not urls for urls, _ in items):
        raise VideoAccessError('media_unavailable', '网页已访问，但目标作品未提供可处理的播放媒体')
    return items


def stream_playback(client, url, path, headers, budget, deadline):
    """Stream to F:, verify a complete response rather than caching a 206 fragment."""
    for _ in range(6):
        public_url(url)
        with client.stream('GET', url, headers=headers) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers['location'])
                continue
            if response.status_code not in (200, 206):
                raise VideoAccessError('media_unavailable', f'播放媒体返回HTTP {response.status_code}')
            length = int(response.headers.get('content-length') or 0)
            if length > budget:
                raise VideoAccessError('media_unavailable', '播放媒体超过本次大小限制')
            count = 0
            with path.open('wb') as output:
                for chunk in response.iter_bytes(256 * 1024):
                    count += len(chunk)
                    if count > budget or time.monotonic() > deadline:
                        raise VideoAccessError('media_unavailable', '播放媒体超过大小或时间限制')
                    output.write(chunk)
            if not count or (length and count != length):
                raise VideoAccessError('media_unavailable', '播放媒体响应不完整')
            if response.status_code == 206:
                match = re.fullmatch(r'bytes 0-(\d+)/(\d+)', response.headers.get('content-range', ''))
                if not match or count != int(match[2]) or int(match[1]) + 1 != count:
                    raise VideoAccessError('media_unavailable', '仅取得局部播放片段，未取得完整媒体')
            return count
    raise VideoAccessError('media_unavailable', '播放媒体重定向次数过多')


def acquire(url, folder):
    """Return verified media paths and credential-free acquisition facts."""
    public_url(url)
    if not is_douyin(url):
        raise ValueError('此适配器仅处理抖音')
    try:
        from playwright.sync_api import sync_playwright, Error as BrowserError
    except ImportError:
        raise NeedsInput('[browser_unavailable] 缺少Playwright，请安装项目media依赖') from None
    folder = Path(folder)
    started = time.monotonic()
    found = []
    work_id = None
    with sync_playwright() as pw:
        try:
            # Temporary anonymous profile, distinct from the user's regular browser.
            with tempfile.TemporaryDirectory(prefix='browser-', dir=folder) as profile:
                context = pw.chromium.launch_persistent_context(profile, channel=settings().get('video_browser_channel', 'msedge'),
                    headless=True, locale='zh-CN', accept_downloads=False,
                    args=['--autoplay-policy=no-user-gesture-required'],
                    env={**os.environ, 'TEMP': str(folder), 'TMP': str(folder)})
                try:
                    page = context.pages[0] if context.pages else context.new_page()
                    def guard(route):
                        if route.request.is_navigation_request():
                            try:
                                public_url(route.request.url)
                                if not is_douyin(route.request.url):
                                    return route.abort()
                            except (ValueError, RuntimeError):
                                return route.abort()
                        route.continue_()
                    context.route('**/*', guard)
                    def observe(response):
                        if '/aweme/' in response.url and 'json' in response.headers.get('content-type', '') and response.status == 200:
                            try:
                                if work_id and (item := find_work(response.json(), work_id)):
                                    found.append(item)
                            except (ValueError, BrowserError):
                                pass
                    page.on('response', observe)
                    try:
                        response = page.goto(url, wait_until='domcontentloaded', timeout=45000)
                    except BrowserError:
                        raise VideoAccessError('webpage_unavailable', '无头浏览器导航失败或超时') from None
                    match = re.search(r'/(?:video|note)/(\d+)', page.url)
                    if not response or response.status >= 400 or not match:
                        raise VideoAccessError('webpage_unavailable', f'网页未到达目标作品（HTTP {response.status if response else 0}）')
                    work_id = match[1]
                    work = None
                    for _ in range(30):
                        state = page.evaluate('() => ({router:window._ROUTER_DATA,render:document.getElementById("RENDER_DATA")?.textContent,flight:window.__pace_f||[]})')
                        work = next((w for w in found if str(w.get('aweme_id', w.get('awemeId'))) == work_id), None) or rendered_work(state, work_id)
                        if work:
                            break
                        page.wait_for_timeout(1000)
                    playing = page.locator('video').evaluate_all('(vs)=>vs.some(v=>v.readyState>=2 && v.currentTime>0)')
                    facts = dict(adapter='playwright_anonymous_playback', work_id=work_id,
                                 resolved_url='https://www.douyin.com/' + ('note/' if '/note/' in page.url else 'video/') + work_id,
                                 webpage_accessible=True, playback_observed=playing)
                    if not work:
                        raise VideoAccessError('media_unavailable', '网页可访问，但未识别到对应作品的播放媒体结构', **facts)
                    items = playback_items(work)
                    headers = {'User-Agent': page.evaluate('navigator.userAgent'), 'Referer': page.url}
                    cookies = httpx.Cookies()
                    for cookie in context.cookies():
                        cookies.set(cookie['name'], cookie['value'], domain=cookie['domain'], path=cookie['path'])
                    results, total = [], 0
                    limit = min(max_bytes(), int(settings().get('max_online_video_bytes', 512 * 1024 ** 2)))
                    with httpx.Client(cookies=cookies, timeout=httpx.Timeout(30, connect=15), follow_redirects=False, trust_env=False) as client:
                        for i, (urls, kind) in enumerate(items):
                            path = folder / f'playback-{i:03d}.part'
                            last_failure = ''
                            # Two advertised CDN alternatives, no unlimited extraction retries.
                            for media_url in urls[:2]:
                                try:
                                    size = stream_playback(client, media_url, path, headers, limit - total, started + 180)
                                    mime, _ = sniff(path)
                                    if not mime.startswith(kind + '/'):
                                        raise VideoAccessError('media_unavailable', '播放响应不是目标媒体类型')
                                    break
                                except (httpx.HTTPError, ValueError, VideoAccessError) as exc:
                                    last_failure = str(exc)[:250] if isinstance(exc, VideoAccessError) else type(exc).__name__
                                    path.unlink(missing_ok=True)
                            else:
                                raise VideoAccessError('media_unavailable', '目标播放媒体获取失败：' + last_failure, **facts)
                            total += size
                            results.append(dict(path=path, expected=kind, position=i))
                    facts.update(status='media_acquired', media_count=len(results), bytes=total,
                                 media_kind='ordered_images' if items[0][1] == 'image' else 'video',
                                 seconds=round(time.monotonic() - started, 2))
                    return results, facts
                finally:
                    context.close()
        except BrowserError:
            raise NeedsInput('[browser_unavailable] 无头浏览器启动或运行失败，请检查本机Edge和运行权限') from None


def download_work(store, source, descriptor):
    from .media import commit_file, temp_file
    from .multistore import guard_media_write
    anchor = temp_file()
    try:
        with tempfile.TemporaryDirectory(prefix='online-', dir=anchor.parent) as folder:
            items, facts = acquire(descriptor['url'], folder)
            image_index = descriptor.get('image_index')
            if image_index is not None:
                if not 0 <= int(image_index) < len(items):
                    raise VideoAccessError('media_unavailable', '目标图文图片序号已改变')
                items = [items[int(image_index)]]
            descriptor['acquisition'] = {**facts, 'complete': False}
            with store.connect() as db:
                guard_media_write(db)
                db.execute('UPDATE media_sources SET descriptor=? WHERE id=?', (json.dumps(descriptor, ensure_ascii=False), source['id']))
                targets = [r[0] for r in db.execute('SELECT entry_id FROM entry_media WHERE source_id=?', (source['id'],))]
            for item in items:
                sid = source['id']
                if item['position'] and image_index is None:
                    with store.connect() as db:
                        guard_media_write(db)
                        for pid in targets:
                            sid = store.attach_source(db, pid, f"douyin:{facts['work_id']}:image:{item['position']}",
                                {**descriptor, 'image_index': item['position']}, album=facts['work_id'], position=item['position'])
                sha = commit_file(store, item['path'], sid, item['expected'])
                with store.connect() as db:
                    guard_media_write(db)
                    if sid != source['id']:
                        db.execute("UPDATE media_tasks SET state='done',attempts=0,last_error=NULL,lease_token='',"
                                   "lease_until=0 WHERE stage='download' AND object_key=? AND state!='running'", (str(sid),))
                    meta = json.loads(db.execute('SELECT metadata FROM media_files WHERE sha256=?', (sha,)).fetchone()[0])
                    # V5 资产保护：已下载原视频永久保留本地，不再标记为临时可清理缓存
                    meta['online_playback'] = dict(work_id=facts['work_id'], ephemeral=False, image_index=item['position'])
                    meta.pop('cache_removed', None)
                    db.execute('UPDATE media_files SET metadata=? WHERE sha256=?', (json.dumps(meta), sha))
            descriptor['acquisition']['complete'] = True
            with store.connect() as db:
                guard_media_write(db)
                db.execute('UPDATE media_sources SET descriptor=?,state=\'ready\',last_error=NULL WHERE id=?', (json.dumps(descriptor, ensure_ascii=False), source['id']))
    except (VideoAccessError, NeedsInput) as exc:
        descriptor['acquisition'] = {**(exc.facts if isinstance(exc, VideoAccessError) else dict(status='browser_unavailable',reason=str(exc)[:300])), 'complete': False}
        with store.connect() as db:
            guard_media_write(db)
            db.execute('UPDATE media_sources SET descriptor=? WHERE id=?', (json.dumps(descriptor, ensure_ascii=False), source['id']))
        raise
    finally:
        anchor.unlink(missing_ok=True)
