from __future__ import annotations

import httpx

from .extract import normalize, post_url


class FetchError(Exception):
    def __init__(self, message: str, attempts: list[dict]):
        super().__init__(message)
        self.attempts = attempts


class FxClient:
    def __init__(self, base_url: str = "https://api.fxtwitter.com", transport=None):
        self.base = base_url.rstrip("/")
        self.transport = transport

    def fetch(self, pid: str, url: str, conversation: bool = False) -> tuple[dict, list[dict]]:
        attempts: list[dict] = []
        found = None
        with httpx.Client(timeout=httpx.Timeout(35, connect=15), follow_redirects=True,
                          transport=self.transport, headers={"User-Agent": "CollectKB/1.0 (personal archive)", "Accept": "application/json"}) as client:
            endpoints = [f"/2/thread/{pid}", f"/2/status/{pid}"]
            handle = (post_url(url) or (None, ""))[1].split("/")[3] if post_url(url) else "i"
            endpoints.append(f"/{handle}/status/{pid}")
            for endpoint in endpoints:
                record = {"endpoint": self.base + endpoint}
                attempts.append(record)
                try:
                    response = client.get(self.base + endpoint)
                    record["http_status"] = response.status_code
                    if len(response.content) > 12_000_000:
                        raise ValueError("API response exceeded 12 MB")
                    try:
                        payload = response.json()
                    except ValueError:
                        record["payload"] = {"non_json_excerpt": response.text[:4000]}
                        raise ValueError("API returned non-JSON data") from None
                    record["payload"] = payload
                    response.raise_for_status()
                    if not isinstance(payload, dict) or payload.get("code", response.status_code) != 200:
                        raise ValueError(f"API payload failure code {payload.get('code') if isinstance(payload, dict) else 'not-object'}")
                    found = normalize(payload, pid)
                    if endpoint != endpoints[0]:
                        found["warnings"].append("Thread endpoint failed; only fallback post/quote content is available")
                        found["completeness"] = "partial"
                    found["thread_scope"] = "API returned thread, completeness not independently guaranteed" if endpoint == endpoints[0] else "thread unavailable"
                    if conversation:
                        self._conversation(client, pid, attempts, found)
                    break
                except (httpx.HTTPStatusError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
                    # These URLs have no secrets; store bounded structured failures, never request objects.
                    record["error"] = str(exc)[:500]
                except httpx.RequestError as exc:
                    record["error"] = type(exc).__name__
        if not found:
            raise FetchError("; ".join(f"{a['endpoint'].split(self.base)[-1]}: {a.get('error','failed')}" for a in attempts), attempts)
        found["provider"] = "FxEmbed"
        return found, attempts

    def _conversation(self, client, pid, attempts, found):
        endpoint = self.base + f"/2/conversation/{pid}"
        record = {"endpoint": endpoint}
        attempts.append(record)
        try:
            r = client.get(endpoint)
            record["http_status"] = r.status_code
            record["payload"] = r.json()
            r.raise_for_status()
            payload = record["payload"]
            if payload.get("code") != 200:
                raise ValueError("Conversation API failure")
            found["conversation"] = {"replies": payload.get("replies") or [], "cursor": payload.get("cursor"),
                                     "scope": "first page; replies are separate evidence and not indexed as author statements"}
        except (httpx.HTTPError, ValueError, AttributeError):
            record["error"] = "Conversation fetch failed; saved post remains available"
            found["warnings"].append(record["error"])
            found["completeness"] = "partial"


def fetch_url_content(
    url: str,
    *,
    client: FxClient | None = None,
    conversation: bool = False,
    transport=None,
) -> tuple[dict, list[dict]]:
    """按 URL 类型统一分发抓取：X 帖子走 FxClient，GitHub 仓库走 API，其余公开网页走轻量提取。"""
    from .web_fetch import WebFetchError, fetch_github_repo, fetch_webpage, is_douyin_url, parse_github_repo

    x_match = post_url(url)
    if x_match:
        pid, canonical = x_match
        return (client or FxClient(transport=transport)).fetch(pid, canonical, conversation)
    if is_douyin_url(url):
        raise WebFetchError("抖音视频由媒体队列处理，无需抓取网页正文", retryable=False)
    if parse_github_repo(url):
        return fetch_github_repo(url, transport=transport)
    return fetch_webpage(url, transport=transport)


def process_one(store, client: FxClient | None = None, conversation: bool = False, pid: str | None = None, transport=None) -> bool:
    from .web_fetch import WebFetchError, is_douyin_url

    job = store.claim(pid)
    if not job:
        return False
    url = job["url"]
    try:
        if is_douyin_url(url):
            # 抖音正文由 Telegram 附注与媒体转写提供，此处直接结束正文任务。
            with store.connect() as db:
                db.execute("UPDATE jobs SET state='done', lease_until=0, last_error=NULL WHERE entry_id=?", (job["id"],))
            return True
        content, attempts = fetch_url_content(url, client=client, conversation=conversation, transport=transport)
        store.finish(job["id"], content, attempts)
    except FetchError as exc:
        store.finish(job["id"], None, exc.attempts, str(exc), retryable=True)
    except WebFetchError as exc:
        store.finish(job["id"], None, exc.attempts, str(exc), retryable=exc.retryable)
    except Exception as exc:
        # 未预期的解析异常保持可重试，避免单个链接拖垮后台 worker。
        store.finish(job["id"], None, [], f"Processing failed: {type(exc).__name__}", retryable=True)
    return True
