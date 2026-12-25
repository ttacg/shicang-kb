"""拾藏 V5 安全 Markdown 渲染器（零外部依赖，兼容严格 CSP，支持 [MM:SS] 视频时间戳跳转芯片）。"""
from __future__ import annotations

import html
import re
from urllib.parse import urlsplit

_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_BARE_URL_RE = re.compile(r"(?<![\"'=(])(https?://[^\s<>)\"']+)")
_BOLD_RE = re.compile(r"\*\*([^*\n]+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")
_TS_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?:\s*[-–]\s*(\d{1,2}):(\d{2}))?\]")


def _safe_url(url: str) -> str:
    u = (url or "").strip()
    if urlsplit(u).scheme in ("http", "https"):
        return html.escape(u, quote=True)
    return "#"


def _render_inline(text: str, video_sha: str | None = None) -> str:
    """渲染行内语法：代码、链接、加粗、斜体与 [MM:SS] 时间戳按钮。"""
    # 先用占位符保护行内代码，避免内部字符被二次替换
    code_slots: list[str] = []

    def _stash_code(m: re.Match) -> str:
        idx = len(code_slots)
        code_slots.append(f"<code>{m.group(1)}</code>")
        return f"\x00CODE{idx}\x00"

    escaped = html.escape(text)
    escaped = _INLINE_CODE_RE.sub(_stash_code, escaped)

    # [MM:SS] 或 [MM:SS-MM:SS] 渲染为可点击时间戳芯片
    def _ts_repl(m: re.Match) -> str:
        mins, secs = int(m.group(1)), int(m.group(2))
        total = mins * 60 + secs
        label = f"{mins:02d}:{secs:02d}"
        if m.group(3) is not None:
            label += f"–{int(m.group(3)):02d}:{int(m.group(4)):02d}"
        if video_sha:
            return (
                f'<button type="button" class="ts-chip timestamp" '
                f'data-sha="{html.escape(video_sha, quote=True)}" data-time="{total}" '
                f'title="跳转到视频 {label}">▶ {label}</button>'
            )
        return f'<span class="ts-chip ts-static">{label}</span>'

    escaped = _TS_RE.sub(_ts_repl, escaped)

    # Markdown 链接（先保护再处理裸 URL）
    link_slots: list[str] = []

    def _stash_link(m: re.Match) -> str:
        idx = len(link_slots)
        label = m.group(1)
        href = _safe_url(html.unescape(m.group(2)))
        link_slots.append(f'<a href="{href}" target="_blank" rel="noopener noreferrer">{label}</a>')
        return f"\x00LINK{idx}\x00"

    escaped = _LINK_RE.sub(_stash_link, escaped)

    def _bare_url(m: re.Match) -> str:
        raw = m.group(1)
        trail = ""
        while raw and raw[-1] in ".,;:!?。，；：！？）】":
            trail = raw[-1] + trail
            raw = raw[:-1]
        href = _safe_url(html.unescape(raw))
        return f'<a href="{href}" target="_blank" rel="noopener noreferrer">{raw}</a>{trail}'

    escaped = _BARE_URL_RE.sub(_bare_url, escaped)
    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    escaped = _ITALIC_RE.sub(r"<em>\1</em>", escaped)

    for idx, frag in enumerate(link_slots):
        escaped = escaped.replace(f"\x00LINK{idx}\x00", frag)
    for idx, frag in enumerate(code_slots):
        escaped = escaped.replace(f"\x00CODE{idx}\x00", frag)
    return escaped


def _is_table_sep(line: str) -> bool:
    s = line.strip()
    return "|" in s and bool(re.fullmatch(r"[\s|:\-]+", s)) and "-" in s


def _split_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [cell.strip() for cell in s.split("|")]


def render_markdown(md_text: str, video_sha: str | None = None) -> str:
    """将标准 Markdown 安全渲染为语义化 HTML。"""
    lines = (md_text or "").replace("\r\n", "\n").split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # 代码块 ```
        if stripped.startswith("```"):
            lang = html.escape(stripped[3:].strip()[:30])
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            cls = f' class="lang-{lang}"' if lang else ""
            out.append(f"<pre><code{cls}>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # 水平分割线
        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped):
            out.append("<hr>")
            i += 1
            continue

        # 标题 # ~ ####
        hm = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if hm:
            lvl = min(4, len(hm.group(1)) + 1)  # 页面已有 h1，正文从 h2 起步
            out.append(f"<h{lvl}>{_render_inline(hm.group(2).strip(), video_sha)}</h{lvl}>")
            i += 1
            continue

        # 表格
        if "|" in stripped and i + 1 < n and _is_table_sep(lines[i + 1]):
            headers = _split_table_row(line)
            i += 2
            rows: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(_split_table_row(lines[i]))
                i += 1
            th = "".join(f"<th>{_render_inline(h, video_sha)}</th>" for h in headers)
            body_html = []
            for row in rows:
                padded = row + [""] * max(0, len(headers) - len(row))
                tds = "".join(f"<td>{_render_inline(c, video_sha)}</td>" for c in padded[: len(headers)])
                body_html.append(f"<tr>{tds}</tr>")
            out.append(
                f'<div class="md-table-wrap"><table class="md-table"><thead><tr>{th}</tr></thead>'
                f"<tbody>{''.join(body_html)}</tbody></table></div>"
            )
            continue

        # 引用块 >
        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f"<blockquote><p>{'<br>'.join(_render_inline(x, video_sha) for x in q_lines)}</p></blockquote>")
            continue

        # 无序列表
        if re.match(r"^[-*+]\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*[-*+]\s+", lines[i]):
                item_text = re.sub(r"^\s*[-*+]\s+", "", lines[i]).strip()
                items.append(f"<li>{_render_inline(item_text, video_sha)}</li>")
                i += 1
            out.append(f"<ul>{''.join(items)}</ul>")
            continue

        # 有序列表
        if re.match(r"^\d+[.)]\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*\d+[.)]\s+", lines[i]):
                item_text = re.sub(r"^\s*\d+[.)]\s+", "", lines[i]).strip()
                items.append(f"<li>{_render_inline(item_text, video_sha)}</li>")
                i += 1
            out.append(f"<ol>{''.join(items)}</ol>")
            continue

        # 普通段落
        p_lines = []
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("```", "#", ">"))
            and not re.match(r"^\s*([-*+]|\d+[.)])\s+", lines[i])
            and not ("|" in lines[i] and i + 1 < n and _is_table_sep(lines[i + 1]))
        ):
            p_lines.append(lines[i].strip())
            i += 1
        out.append(f"<p>{'<br>'.join(_render_inline(x, video_sha) for x in p_lines)}</p>")

    return "\n".join(out)
