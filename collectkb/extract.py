from __future__ import annotations

import html
import re
from urllib.parse import urlsplit, urlunsplit

URL_RE = re.compile(r"https?://[^\s<>\"'\u3000]+", re.I)
POST_RE = re.compile(r"^/(?:i/(?:web/)?status|([A-Za-z0-9_]{1,30})/status)/(\d{2,20})(?:/|$)", re.I)
X_HOSTS = {"x.com", "twitter.com", "www.x.com", "www.twitter.com", "mobile.twitter.com", "m.twitter.com", "fxtwitter.com", "vxtwitter.com", "fixupx.com"}


def urls(text: str) -> list[str]:
    return list(dict.fromkeys(html.unescape(u).rstrip(".,;:!?)]}，。；：！？）】》、") for u in URL_RE.findall(text or "")))


def post_url(url: str) -> tuple[str, str] | None:
    try:
        parts = urlsplit(url.strip())
        if parts.scheme.lower() not in {"http", "https"} or (parts.hostname or "").lower() not in X_HOSTS:
            return None
        match = POST_RE.match(parts.path)
        if match:
            handle, post_id = match.groups()
            return post_id, f"https://x.com/{handle or 'i'}/status/{post_id}"
    except ValueError:
        pass
    return None


def message_links(message: dict) -> dict[str, str]:
    text = (message.get("text") or "") + "\n" + (message.get("caption") or "")
    candidates = urls(text)
    for entity in message.get("entities", []) + message.get("caption_entities", []):
        if entity.get("url"):
            candidates.append(entity["url"])
    return dict(found for u in candidates if (found := post_url(u)))


def external(url: str) -> bool:
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        return parts.scheme in {"http", "https"} and bool(host) and host not in X_HOSTS | {"t.co", "pic.x.com", "pic.twitter.com", "pbs.twimg.com", "video.twimg.com"}
    except ValueError:
        return False


def expand_text(post: dict) -> str:
    text = str(post.get("text") or "")
    for facet in (post.get("raw_text") or {}).get("facets", []):
        if facet.get("type") == "url" and facet.get("original") and facet.get("replacement"):
            text = text.replace(facet["original"], facet["replacement"])
    article = post.get("article") or {}
    if isinstance(article, dict):
        # Keep article structure in raw data. Only accept explicit text fields here.
        extra = article.get("text") or article.get("plain_text") or article.get("content")
        if isinstance(extra, dict):
            # X Articles use Draft-style content blocks, including when status.text is empty.
            blocks = extra.get("blocks") or []
            paragraphs = [b["text"].strip() for b in blocks if isinstance(b, dict) and isinstance(b.get("text"), str) and b["text"].strip()]
            extra = "\n\n".join(paragraphs)
            if extra and isinstance(article.get("title"), str):
                extra = article["title"].strip() + "\n\n" + extra
        if isinstance(extra, str) and extra not in text:
            text += "\n\n" + extra
    return html.unescape(text).strip()


def links_from_post(post: dict) -> list[str]:
    result = urls(expand_text(post))
    for facet in (post.get("raw_text") or {}).get("facets", []):
        if facet.get("type") == "url":
            result.append(facet.get("replacement") or facet.get("original") or "")
    for entity in (post.get("entities") or {}).get("urls", []):
        result.append(entity.get("expanded_url") or entity.get("url") or "")
    return list(dict.fromkeys(u for u in result if external(u)))


CATEGORIES = {
    "前端 / UI 设计": ["组件库", "界面", "前端", "ui", "ux", "react", "css", "shadcn", "design system", "手绘", "网页"],
    "AI Coding / Agent / MCP": ["agent", "mcp", "codex", "claude code", "cursor", "ai coding", "vibe coding"],
    "AI 工具": ["ai", "人工智能", "大模型", "llm", "chatgpt", "生成式", "模型"],
    "开源项目": ["开源", "open source", "github.com", "gitlab.com"],
    "游戏开发": ["游戏", "game", "godot", "unity", "unreal", "shader", "像素"],
    "Three.js / 3D / Blender": ["three.js", "threejs", "3d", "blender", "webgl", "r3f", "三维"],
    "自动化工作流": ["自动化", "工作流", "workflow", "n8n", "automation", "comfyui"],
}


def contains(text: str, word: str) -> bool:
    if re.fullmatch(r"[a-z0-9 ]+", word):
        return bool(re.search(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", text))
    return word in text


def classify(text: str) -> tuple[list[str], list[str]]:
    lowered = text.casefold()
    categories = [name for name, terms in CATEGORIES.items() if any(contains(lowered, x) for x in terms)]
    tags = [x for terms in CATEGORIES.values() for x in terms if contains(lowered, x)]
    if "组件库" in text or "component" in lowered or "ui" in tags:
        tags.extend(["UI", "组件库"])
    return categories or ["其他创意"], sorted(set(tags))


def projects(post: dict) -> list[dict]:
    """Only derive names/descriptions from explicit source text, never from a domain guess."""
    text = expand_text(post)
    links = links_from_post(post)
    headings = list(re.finditer(r"(?m)^[ \t]*(?:\d{1,2}[.、)）]?|[-*•])[ \t]+([^\n]+)", text))
    result = []
    used: set[str] = set()
    for i, match in enumerate(headings):
        block = text[match.end():headings[i + 1].start() if i + 1 < len(headings) else len(text)].strip()
        heading = match.group(1).strip()
        block_urls = [u for u in urls(heading + "\n" + block) if external(u)]
        if not block_urls:
            continue
        name = URL_RE.sub("", heading).strip(" :：-—")
        parts = re.split(r"\s*→\s*|：|:\s+", name, maxsplit=1)
        name = parts[0].strip()
        # Long sentence headings are preserved as evidence, flagged for manual organization.
        confident = bool(name) and len(name) <= 90 and not re.match(r"^(项目地址|项目链接|源码地址|动态预览|预览地址|官方网站)[：:（(]?$", name)
        description = "\n".join(x for x in [(parts[1].strip() if len(parts) > 1 else ""), URL_RE.sub("", block).strip()] if x)
        for url in block_urls:
            used.add(url)
            result.append({"name": name if confident else None, "description": description,
                           "url": url, "evidence": heading + "\n" + block,
                           "status": "extracted" if confident else "pending_review", "post_id": str(post["id"])})
    for url in links:
        if url not in used:
            # An unstructured URL remains searchable; its domain is not asserted to be a project name.
            lines = text.splitlines()
            index = next((i for i, line in enumerate(lines) if url in line), 0)
            evidence = "\n".join(lines[max(0, index - 2):index + 2])
            result.append({"name": None, "description": "", "url": url, "evidence": evidence,
                           "status": "pending_review", "post_id": str(post["id"])})
    return result


def normalize(payload: dict, requested_id: str) -> dict:
    focal = payload.get("status") if isinstance(payload.get("status"), dict) else payload.get("tweet")
    if not isinstance(focal, dict) or str(focal.get("id")) != requested_id:
        raise ValueError("API schema mismatch: missing requested status")
    if focal.get("type") == "tombstone" or not expand_text(focal):
        raise ValueError("Post unavailable or empty; original URL retained")
    nodes: list[dict] = []
    seen: set[str] = set()
    warnings: list[str] = []

    def add(node: dict, role: str, depth: int = 0):
        if not isinstance(node, dict) or depth > 4:
            return
        if node.get("type") == "tombstone":
            warnings.append(f"{role}: {node.get('reason', 'unavailable')}")
            return
        pid = str(node.get("id") or "")
        if not pid or pid in seen:
            return
        seen.add(pid)
        body = expand_text(node)
        if not body:
            warnings.append(f"{role} {pid}: empty text")
        nodes.append({"id": pid, "url": node.get("url") or f"https://x.com/i/status/{pid}",
                      "role": role, "text": body, "author": node.get("author") or {},
                      "published_at": node.get("created_at"), "media": node.get("media") or {},
                      "links": links_from_post(node), "projects": projects(node)})
        add(node.get("quote"), "quote", depth + 1)

    add(focal, "focal")
    for node in payload.get("thread") or []:
        add(node, "thread")
    text = "\n\n".join(n["text"] for n in nodes)
    categories, tags = classify(text + "\n" + "\n".join(u for n in nodes for u in n["links"]))
    if any(n.get("is_truncated") or n.get("truncated") for n in [focal] + list(payload.get("thread") or [])):
        warnings.append("API marked content truncated")
    return {"id": requested_id, "url": focal.get("url") or f"https://x.com/i/status/{requested_id}",
            "title": expand_text(focal).splitlines()[0][:180], "text": text,
            "summary": expand_text(focal)[:400], "posts": nodes,
            "projects": [p for n in nodes for p in n["projects"]],
            "categories": categories, "tags": tags, "warnings": warnings,
            "completeness": "partial" if warnings else "api_text_available"}
