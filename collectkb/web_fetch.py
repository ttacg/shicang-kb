"""拾藏 V5 通用网页与 GitHub 仓库抓取模块（零新增第三方依赖）。

安全与轻量化边界：
- 所有外部 HTTP 请求（含手动重定向的每一跳）均通过 `collectkb.media.public_url()` 校验；
- 禁用 `follow_redirects=True` 自动盲跳，限制最多 5 跳、流式读取 ≤ 4 MB、总超时截止；
- GitHub 认证头仅发送给精确匹配的 `api.github.com`，跨主机跳转或 HTML 降级绝不携带；
- 不保存完整原始 HTML，`attempts` 与错误信息仅记录剥离 query/fragment 后的安全 URL。
"""
from __future__ import annotations

import html
import os
import re
import time
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import httpx

from .config import settings
from .extract import classify
from .media import NeedsInput, public_url

MAX_WEB_BYTES = 4 * 1024 * 1024
MAX_REDIRECTS = 5
MAX_TEXT_CHARS = 18000
MAX_PARSE_CHARS = 250_000
MIN_BODY_CHARS = 120

DOUYIN_HOSTS = frozenset({"v.douyin.com", "www.douyin.com", "douyin.com"})
GITHUB_HOSTS = frozenset({"github.com", "www.github.com"})
GITHUB_RESERVED_OWNERS = frozenset({
    "about", "account", "apps", "blog", "business", "collections", "contact",
    "customer-stories", "dashboard", "enterprise", "events", "explore", "features",
    "issues", "login", "logout", "marketplace", "new", "notifications", "orgs",
    "organizations", "pricing", "pulls", "readme", "search", "security", "settings",
    "signup", "site", "sponsors", "stars", "team", "topics", "trending", "users",
})
TRACKING_PARAMS = frozenset({
    "fbclid", "gclid", "igshid", "mc_cid", "mc_eid", "spm", "from",
    "ref", "ref_src", "s", "si", "vd_source",
})
_TEXT_MIME_PREFIXES = ("text/html", "application/xhtml+xml", "text/plain", "text/markdown", "text/x-markdown")


class WebFetchError(RuntimeError):
    """通用网页或 GitHub 抓取异常，携带是否可自动重试及脱敏诊断记录。"""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = True,
        http_status: int | None = None,
        attempts: list[dict] | None = None,
    ):
        super().__init__(message)
        self.retryable = bool(retryable)
        self.http_status = http_status
        self.attempts = list(attempts or [])


def is_douyin_url(url: str) -> bool:
    """按精确主机名判定是否为抖音链接（避免查询参数误匹配）。"""
    try:
        parts = urlsplit((url or "").strip())
        return parts.scheme.lower() in ("http", "https") and (parts.hostname or "").lower() in DOUYIN_HOSTS
    except ValueError:
        return False


def parse_github_repo(url: str) -> tuple[str, str] | None:
    """识别 GitHub 仓库主页 URL（如 `github.com/owner/repo`），子路径返回 None。"""
    try:
        parts = urlsplit((url or "").strip())
        if parts.scheme.lower() not in ("http", "https"):
            return None
        if (parts.hostname or "").lower() not in GITHUB_HOSTS:
            return None
        segs = [s for s in parts.path.split("/") if s]
        if len(segs) != 2:
            return None
        owner, repo = segs[0], segs[1]
        if repo.lower().endswith(".git"):
            repo = repo[:-4]
        if not owner or not repo or owner.lower() in GITHUB_RESERVED_OWNERS:
            return None
        if not re.fullmatch(r"[A-Za-z0-9._-]+", owner) or not re.fullmatch(r"[A-Za-z0-9._-]+", repo):
            return None
        return owner, repo
    except ValueError:
        return None


def sanitize_url_for_log(url: str) -> str:
    """仅保留 `scheme://host/path`，防止签名参数或临时凭据写入日志与 attempts。"""
    try:
        parts = urlsplit((url or "").strip())
        if not parts.scheme or not parts.hostname:
            return "<invalid-url>"
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, "", ""))[:300]
    except ValueError:
        return "<invalid-url>"


def canonicalize_url(url: str) -> str:
    """保守规范化 URL 作为去重键，兼容历史抖音与 GitHub 仓库链接规则。"""
    raw = (url or "").strip()
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("请输入有效的公开 http/https 链接")
    if parts.username or parts.password:
        raise ValueError("不支持包含账号密码的链接")

    netloc = parts.netloc.lower()
    if scheme == "http" and netloc.endswith(":80"):
        netloc = netloc[:-3]
    elif scheme == "https" and netloc.endswith(":443"):
        netloc = netloc[:-4]

    gh = parse_github_repo(raw)
    if gh:
        owner, repo = gh
        return f"https://github.com/{owner}/{repo}"

    if is_douyin_url(raw):
        return urlunsplit((scheme, netloc, parts.path.rstrip("/"), parts.query, ""))

    filtered_qs = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not (k.lower().startswith("utm_") or k.lower() in TRACKING_PARAMS)
    ]
    query = urlencode(filtered_qs, doseq=True)
    # 保留可能用于 SPA 路由的 #! / #/ 片段，仅丢弃普通页内锚点。
    frag = parts.fragment if parts.fragment.startswith(("!", "/")) else ""
    return urlunsplit((scheme, netloc, parts.path, query, frag))


def _trust_env() -> bool:
    return bool(settings().get("web_fetch_trust_env", True))


def _github_token() -> str:
    env_tok = (os.environ.get("GITHUB_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    return str(settings().get("github_token") or "").strip()


def _safe_get(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    max_bytes: int = MAX_WEB_BYTES,
    timeout: float = 20.0,
    allow_auth_host: str | None = None,
    auth_header: str | None = None,
    accept_mime_prefixes: tuple[str, ...] = _TEXT_MIME_PREFIXES,
    transport=None,
) -> tuple[int, str, str, bytes, dict]:
    """手动逐跳校验 `public_url()` 并流式限长读取响应体。

    返回 `(status_code, final_url, content_type, body_bytes, attempt_record)`。
    """
    current = (url or "").strip()
    deadline = time.monotonic() + max(3.0, float(timeout))
    base_headers = {"User-Agent": "Shicang/5.0 (personal knowledge archive)"}
    if headers:
        base_headers.update(headers)
    attempt: dict = {"endpoint": sanitize_url_for_log(current)}

    with httpx.Client(
        timeout=httpx.Timeout(min(timeout, 20.0), connect=12.0),
        follow_redirects=False,
        trust_env=_trust_env(),
        transport=transport,
    ) as client:
        for _ in range(MAX_REDIRECTS + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                attempt["error"] = "抓取总耗时超出限制"
                raise WebFetchError("抓取超时，请稍后重试", retryable=True, attempts=[attempt])
            try:
                public_url(current)
            except NeedsInput as exc:
                attempt["error"] = str(exc)[:200]
                raise WebFetchError(str(exc), retryable=False, attempts=[attempt]) from None
            except RuntimeError as exc:
                attempt["error"] = str(exc)[:200]
                raise WebFetchError(str(exc), retryable=True, attempts=[attempt]) from None

            host = (urlsplit(current).hostname or "").lower()
            req_headers = dict(base_headers)
            if auth_header and allow_auth_host and host == allow_auth_host.lower():
                req_headers["Authorization"] = auth_header

            try:
                with client.stream("GET", current, headers=req_headers, timeout=max(3.0, min(remaining, 20.0))) as resp:
                    attempt["endpoint"] = sanitize_url_for_log(current)
                    attempt["http_status"] = resp.status_code
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = (resp.headers.get("location") or "").strip()
                        if not loc:
                            attempt["error"] = "重定向缺少目标地址"
                            raise WebFetchError("重定向响应缺少 Location", retryable=False, http_status=resp.status_code, attempts=[attempt])
                        current = urljoin(current, loc)
                        continue

                    ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                    if resp.status_code == 200 and ctype and accept_mime_prefixes:
                        if not any(ctype.startswith(p) for p in accept_mime_prefixes):
                            attempt["error"] = f"不支持的内容类型: {ctype[:60]}"
                            raise WebFetchError(
                                f"目标返回非文本内容（{ctype[:40]}），仅支持网页与文本",
                                retryable=False,
                                http_status=resp.status_code,
                                attempts=[attempt],
                            )

                    length_hdr = resp.headers.get("content-length")
                    if length_hdr and length_hdr.isdigit() and int(length_hdr) > max_bytes:
                        attempt["error"] = "响应体积超过 4MB 限制"
                        raise WebFetchError("页面内容过大（超过 4 MB 限制）", retryable=False, http_status=resp.status_code, attempts=[attempt])

                    buf = bytearray()
                    for chunk in resp.iter_bytes(65536):
                        if time.monotonic() > deadline:
                            attempt["error"] = "下载正文超时"
                            raise WebFetchError("下载网页正文超时", retryable=True, attempts=[attempt])
                        buf.extend(chunk)
                        if len(buf) > max_bytes:
                            attempt["error"] = "解压后响应超过 4MB 限制"
                            raise WebFetchError("页面内容过大（超过 4 MB 限制）", retryable=False, http_status=resp.status_code, attempts=[attempt])
                    return resp.status_code, current, ctype, bytes(buf), attempt
            except WebFetchError:
                raise
            except httpx.HTTPError as exc:
                # 严禁将包含原始查询串的异常全文写入日志或 attempts。
                msg = f"网络请求失败（{type(exc).__name__}）"
                attempt["error"] = msg
                raise WebFetchError(msg, retryable=True, attempts=[attempt]) from None

    attempt["error"] = "重定向次数过多"
    raise WebFetchError("网页重定向次数过多", retryable=False, attempts=[attempt])


def _decode_bytes(raw: bytes, content_type: str = "") -> str:
    m = re.search(r"charset=([A-Za-z0-9._-]+)", content_type or "", re.I)
    candidates = [m.group(1)] if m else []
    candidates.extend(["utf-8", "gb18030", "latin-1"])
    for enc in candidates:
        try:
            return raw.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_meta_charset(raw: bytes) -> str:
    head = raw[:4096].decode("ascii", errors="ignore")
    m = re.search(r"<meta[^>]+charset=[\"']?([A-Za-z0-9._-]+)", head, re.I)
    return f"charset={m.group(1)}" if m else ""


class _ArticleExtractor(HTMLParser):
    """基于标准库 HTMLParser 的轻量正文与元数据提取器。"""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template", "iframe", "nav", "footer", "aside"})
    _BLOCK_TAGS = frozenset({"p", "div", "section", "article", "main", "blockquote", "header", "tr", "br", "hr"})
    _HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.og_title = ""
        self.description = ""
        self.published_at = ""
        self._in_title = False
        self._skip_depth = 0
        self._main_depth = 0
        self._pre_depth = 0
        self._in_body = False
        self._heading_level = 0
        self._main_parts: list[str] = []
        self._body_parts: list[str] = []
        self._text_budget = MAX_PARSE_CHARS

    def _emit(self, text: str) -> None:
        if not text or self._text_budget <= 0:
            return
        chunk = text[: self._text_budget]
        self._text_budget -= len(chunk)
        if self._in_body or self._main_depth > 0:
            self._body_parts.append(chunk)
        if self._main_depth > 0:
            self._main_parts.append(chunk)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if t == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or "").strip().lower()
            val = attr_map.get("content", "").strip()
            if val:
                if key == "og:title" and not self.og_title:
                    self.og_title = val
                elif key in ("description", "og:description") and not self.description:
                    self.description = val
                elif key in ("article:published_time", "publish_date") and not self.published_at:
                    self.published_at = val
            return

        if t == "body":
            self._in_body = True
            return
        if t == "title" and self._skip_depth == 0:
            self._in_title = True
            return

        if self._skip_depth > 0:
            if t in self._SKIP_TAGS:
                self._skip_depth += 1
            return
        if t in self._SKIP_TAGS or "hidden" in attr_map or attr_map.get("aria-hidden") == "true":
            self._skip_depth += 1
            return

        if t in ("article", "main"):
            self._main_depth += 1
        elif t == "pre":
            self._emit("\n```\n")
            self._pre_depth += 1
        elif t in self._HEADING_TAGS:
            self._heading_level = min(3, int(t[1]))
            self._emit("\n\n" + "#" * self._heading_level + " ")
        elif t == "li":
            self._emit("\n- ")
        elif t in self._BLOCK_TAGS:
            self._emit("\n\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
            return
        if self._skip_depth > 0:
            if t in self._SKIP_TAGS:
                self._skip_depth -= 1
            return
        if t in ("article", "main") and self._main_depth > 0:
            self._main_depth -= 1
        elif t == "pre" and self._pre_depth > 0:
            self._pre_depth -= 1
            self._emit("\n```\n")
        elif t in self._HEADING_TAGS:
            self._heading_level = 0
            self._emit("\n")
        elif t in self._BLOCK_TAGS:
            self._emit("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
            return
        if self._skip_depth > 0:
            return
        if self._pre_depth > 0:
            self._emit(data)
        else:
            collapsed = re.sub(r"[ \t\r\n\f]+", " ", data)
            if collapsed:
                self._emit(collapsed)

    @staticmethod
    def _clean(parts: list[str]) -> str:
        text = "".join(parts)
        text = html.unescape(text)
        lines: list[str] = []
        in_code = False
        for raw_line in text.splitlines():
            if raw_line.strip().startswith("```"):
                in_code = not in_code
                lines.append("```")
                continue
            if in_code:
                lines.append(raw_line.rstrip())
            else:
                line = re.sub(r"[ \t]+", " ", raw_line).strip()
                if line or (lines and lines[-1] != ""):
                    lines.append(line)
        return "\n".join(lines).strip()

    def build(self) -> tuple[str, str, str, str]:
        title = re.sub(r"\s+", " ", (self.og_title or self.title)).strip()[:180]
        desc = re.sub(r"\s+", " ", self.description).strip()[:500]
        main_text = self._clean(self._main_parts)
        body_text = self._clean(self._body_parts)
        chosen = main_text if len(main_text) >= MIN_BODY_CHARS else (body_text if len(body_text) > len(main_text) else main_text)
        return title, desc, chosen, self.published_at


def _truncate_text(text: str, label: str = "正文") -> tuple[str, bool]:
    if len(text) <= MAX_TEXT_CHARS:
        return text, False
    return text[:MAX_TEXT_CHARS].rstrip() + f"\n\n[{label}过长，已保留前 {MAX_TEXT_CHARS} 字符]", True


def fetch_webpage(url: str, *, transport=None) -> tuple[dict, list[dict]]:
    """抓取并提取通用网页的标题、简介与主要正文（不保存原始 HTML）。"""
    canonical = canonicalize_url(url)
    status, final_url, ctype, raw, attempt = _safe_get(
        canonical,
        headers={"Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1"},
        transport=transport,
    )
    attempts = [attempt]
    if status in (404, 410):
        raise WebFetchError(f"页面不存在（HTTP {status}）", retryable=False, http_status=status, attempts=attempts)
    if status in (401, 403):
        raise WebFetchError(f"页面拒绝访问或需要登录（HTTP {status}）", retryable=False, http_status=status, attempts=attempts)
    if status == 429 or status >= 500:
        raise WebFetchError(f"站点暂时不可用（HTTP {status}）", retryable=True, http_status=status, attempts=attempts)
    if status != 200:
        raise WebFetchError(f"网页返回异常状态（HTTP {status}）", retryable=False, http_status=status, attempts=attempts)

    charset_hint = _extract_meta_charset(raw) if "charset=" not in ctype else ""
    decoded = _decode_bytes(raw, ctype + (";" + charset_hint if charset_hint else ""))
    if ctype.startswith("text/plain") or ctype.startswith("text/markdown"):
        title = (decoded.strip().splitlines()[0] if decoded.strip() else urlsplit(final_url).netloc)[:180]
        body, truncated = _truncate_text(decoded.strip(), "正文")
        desc = body[:300]
        published_at = ""
    else:
        parser = _ArticleExtractor()
        parser.feed(decoded[:MAX_PARSE_CHARS])
        parser.close()
        title, desc, body, published_at = parser.build()
        body, truncated = _truncate_text(body, "正文")

    warnings: list[str] = []
    completeness = "api_text_available"
    if not body and not title and not desc:
        raise WebFetchError("网页返回空内容", retryable=False, http_status=status, attempts=attempts)
    if len(body) < MIN_BODY_CHARS:
        # JS 渲染或短页直接落 ready + warnings，避免 jobs 指数退避无限死循环。
        completeness = "metadata_only"
        warnings.append("网页正文较短或依赖前端渲染，已保留标题与简介")
        if desc and desc not in body:
            body = f"{desc}\n\n{body}".strip() if body else desc
    if truncated:
        warnings.append("原文较长，已截断保存")

    title = title or urlsplit(final_url).hostname or canonical
    cats, tags = classify(f"{title}\n{body}\n{canonical}")
    content = {
        "id": canonical,
        "url": canonical,
        "final_url": sanitize_url_for_log(final_url),
        "title": title[:180],
        "text": body,
        "summary": (desc or body)[:400],
        "published_at": published_at or None,
        "posts": [],
        "projects": [],
        "categories": cats,
        "tags": tags,
        "warnings": warnings,
        "completeness": completeness,
        "truncated": truncated,
        "provider": "WebFetch",
    }
    return content, attempts


def fetch_github_repo(url: str, *, transport=None) -> tuple[dict, list[dict]]:
    """抓取 GitHub 公开仓库元数据与 README（支持可选 token，严禁收录私有仓库）。"""
    parsed = parse_github_repo(url)
    if not parsed:
        return fetch_webpage(url, transport=transport)
    owner, repo = parsed
    canonical = f"https://github.com/{owner}/{repo}"
    token = _github_token()
    auth_header = f"Bearer {token}" if token else None
    attempts: list[dict] = []

    api_url = f"https://api.github.com/repos/{owner}/{repo}"
    status, _final, _ctype, raw, meta_attempt = _safe_get(
        api_url,
        headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"},
        allow_auth_host="api.github.com",
        auth_header=auth_header,
        accept_mime_prefixes=("application/json",),
        transport=transport,
    )
    attempts.append(meta_attempt)

    if status == 404:
        raise WebFetchError("GitHub 仓库不存在或为私有仓库", retryable=False, http_status=status, attempts=attempts)
    if status in (403, 429):
        # 匿名触发限流时降级一次公开 HTML 元信息提取（绝不携带 token）
        if not token:
            try:
                content, html_attempts = fetch_webpage(canonical, transport=transport)
                content["provider"] = "GitHub-HTML"
                content["warnings"].append("GitHub API 暂时限流，已改用公开网页元信息")
                return content, attempts + html_attempts
            except WebFetchError:
                pass
        raise WebFetchError(f"GitHub API 限流或无权限（HTTP {status}）", retryable=True, http_status=status, attempts=attempts)
    if status >= 500:
        raise WebFetchError(f"GitHub API 暂时不可用（HTTP {status}）", retryable=True, http_status=status, attempts=attempts)
    if status != 200:
        raise WebFetchError(f"GitHub API 返回异常（HTTP {status}）", retryable=False, http_status=status, attempts=attempts)

    try:
        import json
        meta = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        raise WebFetchError("GitHub API 返回无法解析的 JSON", retryable=True, http_status=status, attempts=attempts) from None

    if not isinstance(meta, dict):
        raise WebFetchError("GitHub API 数据格式异常", retryable=False, http_status=status, attempts=attempts)
    if meta.get("private"):
        raise WebFetchError("暂不支持自动收录私有 GitHub 仓库", retryable=False, http_status=status, attempts=attempts)

    full_name = str(meta.get("full_name") or f"{owner}/{repo}")
    desc = str(meta.get("description") or "").strip()
    stars = int(meta.get("stargazers_count") or 0)
    forks = int(meta.get("forks_count") or 0)
    language = str(meta.get("language") or "").strip()
    topics = [str(t).strip() for t in (meta.get("topics") or []) if str(t).strip()]
    homepage = str(meta.get("homepage") or "").strip()
    license_name = str((meta.get("license") or {}).get("spdx_id") or "").strip()
    pushed_at = str(meta.get("pushed_at") or "").strip()

    warnings: list[str] = []
    readme_text = ""
    readme_truncated = False
    readme_url = f"https://api.github.com/repos/{owner}/{repo}/readme"
    try:
        r_status, _rf, _rc, r_raw, r_attempt = _safe_get(
            readme_url,
            headers={"Accept": "application/vnd.github.raw+json", "X-GitHub-Api-Version": "2022-11-28"},
            allow_auth_host="api.github.com",
            auth_header=auth_header,
            accept_mime_prefixes=(),
            transport=transport,
        )
        attempts.append(r_attempt)
        if r_status == 200:
            readme_text, readme_truncated = _truncate_text(r_raw.decode("utf-8", errors="replace").strip(), "README")
        elif r_status == 404:
            warnings.append("该仓库暂无 README")
        else:
            warnings.append(f"README 获取失败（HTTP {r_status}），已保留仓库元信息")
    except WebFetchError as exc:
        attempts.extend(exc.attempts)
        warnings.append("README 获取失败，已保留仓库元信息")

    header_lines = [f"# {full_name}"]
    if desc:
        header_lines.append(desc)
    meta_facts = [f"Stars: {stars}", f"Forks: {forks}"]
    if language:
        meta_facts.append(f"Language: {language}")
    if license_name and license_name != "NOASSERTION":
        meta_facts.append(f"License: {license_name}")
    if pushed_at:
        meta_facts.append(f"Updated: {pushed_at[:10]}")
    header_lines.append(" | ".join(meta_facts))
    if topics:
        header_lines.append("Topics: " + ", ".join(topics))
    if homepage:
        header_lines.append(f"Homepage: {homepage}")

    meta_block = "\n\n".join(header_lines)
    full_text = f"{meta_block}\n\n---\n\n{readme_text}" if readme_text else meta_block
    full_text, text_truncated = _truncate_text(full_text, "README")
    truncated = readme_truncated or text_truncated
    if truncated:
        warnings.append("README 较长，已截断保存")

    title = f"{full_name}：{desc}" if desc else full_name
    cats, tags = classify(f"{title}\n{' '.join(topics)}\n{full_text}\n{canonical}")
    if "开源项目" not in cats:
        cats.append("开源项目")
    for t in topics[:6]:
        if t not in tags:
            tags.append(t)

    content = {
        "id": canonical,
        "url": canonical,
        "final_url": canonical,
        "title": title[:180],
        "text": full_text,
        "summary": (desc or full_text)[:400],
        "published_at": meta.get("pushed_at"),
        "github": {
            "full_name": full_name,
            "owner": owner,
            "repo": repo,
            "stars": stars,
            "forks": forks,
            "language": language,
            "topics": topics,
            "homepage": homepage,
            "license": license_name,
            "pushed_at": pushed_at,
        },
        "posts": [],
        "projects": [],
        "categories": cats,
        "tags": tags[:12],
        "warnings": warnings,
        "completeness": "api_text_available",
        "truncated": truncated,
        "provider": "GitHub",
    }
    return content, attempts
