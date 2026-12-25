"""拾藏雷达 v1（Scout）：GitHub + Hacker News 主动发现收件箱。

核心原则：
1. 物理隔离：候选只写入 `scout_items`，绝不自动污染 `entries / notes / search_chunks / jobs`；
   只有用户显式点击「收入拾藏」时，才在同一短事务内原子转交 Phase B `Store._add_url()`。
2. 零云端浪费与严格隐私边界：
   - 阶段 1 完全本地免费完成（规范化 URL 硬去重 + 临时 summary 向量相似度打分，Ollama 不可用自动降级）；
   - 阶段 2 仅在开启云端且当前通道为 `opencode-go` 时执行**单次**请求，只发送公开候选元信息，
     绝不发送私人收藏正文、个人附注或 `local_only` 内容；
   - 通过 `kind="scout"` 统一记入 `llm_usage` 并受共享每日软上限保护。
"""
from __future__ import annotations

import datetime
import hashlib
import json
import logging
import math
import re
import time
from typing import Literal
from urllib.parse import urlencode

import numpy as np

from .config import settings
from .hybrid_search import _embed_texts, embed_model_name
from .llm_client import active_llm_provider, call_cloud_llm, call_opencode_deepseek, opencode_configured
from .v5_schema import VISIBLE_ENTRY_SQL, has_scout_decision_columns, has_scout_tables
from .web_fetch import WebFetchError, _github_token, _safe_get, canonicalize_url, parse_github_repo

log = logging.getLogger("collectkb.scout")

SCOUT_LEASE_SECONDS = 300
DEFAULT_AUTO_INTERVAL_SECONDS = 86400

DEFAULT_SEED_TOPICS = [
    {"name": "AI Agent 与 MCP", "queries": ["mcp server", "ai agent"], "weight": 1.2},
    {"name": "AI 编程工具", "queries": ["claude code", "coding agent"], "weight": 1.2},
    {"name": "提示词与上下文工程", "queries": ["context engineering", "llm workflow"], "weight": 1.0},
    {"name": "开源效率工具", "queries": ["cli tool", "local-first"], "weight": 1.0},
    {"name": "游戏开发 / 3D / Blender", "queries": ["godot", "three.js"], "weight": 1.1},
]

SCOUT_MATURITY_LABELS = ("成熟工具", "早期实验", "教程合集", "重算力模型", "行业讨论")

SCOUT_MATURITY_CLASS_MAP = {
    "成熟工具": "mature",
    "早期实验": "experiment",
    "教程合集": "guide",
    "重算力模型": "heavy",
    "行业讨论": "discussion",
}

SCOUT_SYSTEM_PROMPT = """你是「拾藏雷达」的冷静技术评审编辑。下面给你一组来自 GitHub 或 Hacker News 的**公开**开源项目/技术文章候选列表。
你的任务是帮开发者克制筛选、快速排雷，而不是当推销员吹嘘项目。

严格要求：
1. 只根据候选列表提供的公开信息判断，绝不编造仓库不存在的功能、数字、跑分或链接。
2. 禁止空洞营销词（如“神器”“必备”“强烈推荐”“惊艳”“彻底改变”）。
3. 每条必须直说局限、门槛或劝退点（例如：建仓仅几天属于早期实验、star 少缺乏验证、无开源协议、偏文档/提示词合集、仅限特定生态、可能依赖高显存/复杂环境、或仅为社区讨论缺乏落地工具）。
4. 只输出严格 JSON 数组，不要包裹额外解释文字。
5. 每个对象必须只包含这些字段：
   - `idx`: 整数（必须严格来自输入列表中的编号，禁止编造新编号）
   - `keep`: 布尔值（true 表示值得放进收件箱审阅，false 表示营销感重/信息太少/重复跳过）
   - `title_zh`: 简体中文短标题（不超过 60 字，保留核心英文项目名）
   - `maturity`: 字符串，必须严格五选一："成熟工具" | "早期实验" | "教程合集" | "重算力模型" | "行业讨论"
   - `reason_zh`: 1 句客观核心价值，只说它实际能干嘛（不超过 90 字）
   - `caveat_zh`: 1 句必填的门槛/局限/劝退点（不超过 110 字）
"""


def format_repo_age(created_at: str, today: datetime.date | None = None) -> str:
    """将 YYYY-MM-DD 建仓日期格式化为简短中文龄期。"""
    raw = str(created_at or "").strip()[:10]
    if not raw:
        return ""
    try:
        dt = datetime.date.fromisoformat(raw)
    except ValueError:
        return ""
    ref = today or datetime.date.today()
    days = max(0, (ref - dt).days)
    if days == 0:
        return "今天新建"
    if days < 30:
        return f"新建 {days} 天"
    if days < 365:
        months = max(1, days // 30)
        return f"已建 {months} 个月"
    years = max(1, round(days / 365.0))
    return f"已建 {years} 年"


def _repo_age_days(created_at: str) -> int | None:
    raw = str(created_at or "").strip()[:10]
    if not raw:
        return None
    try:
        dt = datetime.date.fromisoformat(raw)
    except ValueError:
        return None
    return max(0, (datetime.date.today() - dt).days)


def _infer_maturity(candidate: dict) -> str:
    """根据公开元数据启发式推断项目成熟度定性（五选一）。"""
    source = str(candidate.get("source") or "")
    meta = candidate.get("meta") or {}
    text = f"{candidate.get('title') or ''} {candidate.get('raw_summary') or ''}".lower()

    if any(k in text for k in ("awesome-", "awesome ", "guide", "tutorial", "cheatsheet", "prompt", "prompts", "roadmap", "skills", "handbook", "curated list", "配置", "清单", "教程", "合集")):
        return "教程合集"
    if any(k in text for k in ("cuda", "vram", "3dgs", "gaussian splat", "diffusion", "checkpoint", "weights", "local llm", "quantiz", "gguf", "comfyui", "text-to-3d", "image-to-3d", "hunyuan")):
        return "重算力模型"
    if source == "hn" and not meta.get("is_github") and not meta.get("is_show_hn"):
        return "行业讨论"
    stars = int(meta.get("stars") or 0)
    age_days = _repo_age_days(meta.get("created_at") or "")
    if source == "github":
        if (age_days is not None and age_days < 60) or stars < 500:
            return "早期实验"
        return "成熟工具"
    return "早期实验" if meta.get("is_show_hn") else "成熟工具"


def _fallback_caveat(candidate: dict) -> str:
    """基于真实元数据拼出 1 句客观门槛/局限提醒（不超过 110 字）。"""
    source = str(candidate.get("source") or "")
    meta = candidate.get("meta") or {}
    maturity = str(candidate.get("maturity") or _infer_maturity(candidate))
    notes: list[str] = []

    if source == "github":
        age_days = _repo_age_days(meta.get("created_at") or "")
        age_label = format_repo_age(meta.get("created_at") or "")
        stars = int(meta.get("stars") or 0)
        lic = str(meta.get("license") or "").strip()
        if age_days is not None and age_days < 30:
            notes.append(f"{age_label}，属于极早期仓库，接口与稳定性待观察")
        elif age_days is not None and age_days < 90:
            notes.append(f"{age_label}，社区验证时间较短")
        if stars < 300:
            notes.append(f"目前仅 ★{stars}，可能缺乏文档或长期维护")
        if not lic:
            notes.append("未声明开源协议")
        if maturity == "教程合集":
            notes.append("偏文档/配置合集，并非开箱即用软件")
        elif maturity == "重算力模型":
            notes.append("可能涉及本地 GPU/显存与模型依赖配置")
    else:
        if maturity == "行业讨论":
            notes.append("属于社区观点或资讯讨论，无直接可运行工具")
        elif meta.get("is_show_hn"):
            notes.append("Show HN 早期自荐项目，实用性需结合评论核验")
        comments = int(meta.get("comments") or 0)
        if comments == 0:
            notes.append("暂无 HN 讨论反馈")

    if not notes:
        return "建议收入前先核对 README 的安装依赖、平台兼容性与近期维护节奏。"
    return "；".join(notes)[:110] + "。"


def _parse_json_list(raw: str) -> list[str]:
    try:
        val = json.loads(raw or "[]")
        return [str(x).strip() for x in val if str(x).strip()] if isinstance(val, list) else []
    except ValueError:
        return []


def ensure_default_topics(store) -> int:
    """仅当 scout_topics 为空时初始化默认关注主题（后续用户增删不会被覆写）。"""
    with store.connect() as db:
        if not has_scout_tables(db):
            return 0
        count = db.execute("SELECT COUNT(*) FROM scout_topics").fetchone()[0]
        if count > 0:
            return 0
        now = time.time()
        inserted = 0
        for item in DEFAULT_SEED_TOPICS:
            cur = db.execute(
                """INSERT OR IGNORE INTO scout_topics(name, queries, sources, weight, enabled, created, updated)
                   VALUES (?, ?, ?, ?, 1, ?, ?)""",
                (
                    item["name"],
                    json.dumps(item["queries"], ensure_ascii=False),
                    json.dumps(["github", "hn"], ensure_ascii=False),
                    float(item["weight"]),
                    now,
                    now,
                ),
            )
            inserted += cur.rowcount
        return inserted


def list_topics(store) -> list[dict]:
    with store.connect() as db:
        if not has_scout_tables(db):
            return []
        rows = db.execute("SELECT * FROM scout_topics ORDER BY enabled DESC, weight DESC, id ASC").fetchall()
    out = []
    for r in rows:
        out.append({
            "id": int(r["id"]),
            "name": r["name"],
            "queries": _parse_json_list(r["queries"]),
            "sources": _parse_json_list(r["sources"]) or ["github", "hn"],
            "weight": float(r["weight"]),
            "enabled": bool(r["enabled"]),
        })
    return out


def upsert_topic(
    store,
    name: str,
    queries: list[str] | str,
    *,
    sources: list[str] | None = None,
    weight: float = 1.0,
    enabled: bool = True,
) -> dict:
    clean_name = (name or "").strip()[:60]
    if not clean_name:
        raise ValueError("主题名称不能为空")
    if isinstance(queries, str):
        q_list = [x.strip() for x in re.split(r"[,，;\n]+", queries) if x.strip()]
    else:
        q_list = [str(x).strip() for x in queries if str(x).strip()]
    q_list = list(dict.fromkeys(q_list))[:8]
    if not q_list:
        raise ValueError("请至少填写一个英文或技术关键词")
    src_list = [s for s in (sources or ["github", "hn"]) if s in ("github", "hn")] or ["github", "hn"]
    w = max(0.2, min(float(weight or 1.0), 3.0))
    now = time.time()
    with store.connect() as db:
        db.execute(
            """INSERT INTO scout_topics(name, queries, sources, weight, enabled, created, updated)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET
                 queries=excluded.queries, sources=excluded.sources,
                 weight=excluded.weight, enabled=excluded.enabled, updated=excluded.updated""",
            (
                clean_name,
                json.dumps(q_list, ensure_ascii=False),
                json.dumps(src_list, ensure_ascii=False),
                w,
                1 if enabled else 0,
                now,
                now,
            ),
        )
        row = db.execute("SELECT * FROM scout_topics WHERE name=?", (clean_name,)).fetchone()
    return {
        "id": int(row["id"]),
        "name": row["name"],
        "queries": _parse_json_list(row["queries"]),
        "sources": _parse_json_list(row["sources"]),
        "weight": float(row["weight"]),
        "enabled": bool(row["enabled"]),
    }


def toggle_topic(store, topic_id: int, enabled: bool) -> bool:
    with store.connect() as db:
        cur = db.execute(
            "UPDATE scout_topics SET enabled=?, updated=? WHERE id=?",
            (1 if enabled else 0, time.time(), int(topic_id)),
        )
        return cur.rowcount > 0


def delete_topic(store, topic_id: int) -> bool:
    with store.connect() as db:
        cur = db.execute("DELETE FROM scout_topics WHERE id=?", (int(topic_id),))
        return cur.rowcount > 0


def _topic_match(text: str, topics: list[dict], source: str) -> tuple[list[str], float]:
    low = (text or "").lower()
    hits: list[str] = []
    score = 0.0
    for t in topics:
        if not t.get("enabled"):
            continue
        if source not in (t.get("sources") or ["github", "hn"]):
            continue
        if any(q.lower() in low for q in (t.get("queries") or []) if q):
            hits.append(t["name"])
            score += float(t.get("weight") or 1.0)
    return hits, min(1.0, score / 2.0)


def fetch_github_candidates(
    topics: list[dict],
    *,
    days_new: int = 14,
    days_active: int = 7,
    transport=None,
) -> list[dict]:
    """从 GitHub Search Repositories API 拉取近期高星新仓与活跃项目。"""
    active_topics = [t for t in topics if t.get("enabled") and "github" in (t.get("sources") or ["github", "hn"])]
    if not active_topics:
        return []
    token = _github_token()
    auth_header = f"Bearer {token}" if token else None
    since_new = (datetime.date.today() - datetime.timedelta(days=days_new)).isoformat()
    since_active = (datetime.date.today() - datetime.timedelta(days=days_active)).isoformat()

    # 精选最多 4 条查询避免触发匿名速率限制
    queries: list[tuple[str, str]] = []
    for t in active_topics[:3]:
        q_terms = " OR ".join(f'"{q}"' if " " in q else q for q in (t.get("queries") or [])[:2])
        if q_terms:
            queries.append((t["name"], f"({q_terms}) created:>{since_new} stars:>=30"))
    queries.append(("近期活跃热门", f"pushed:>{since_active} stars:>=400"))

    seen: dict[str, dict] = {}
    for i, (label, q_str) in enumerate(queries):
        if i > 0 and transport is None:
            time.sleep(1.2)
        params = urlencode({"q": q_str, "sort": "stars", "order": "desc", "per_page": 15})
        url = f"https://api.github.com/search/repositories?{params}"
        try:
            status, _final, _ct, raw, _att = _safe_get(
                url,
                headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"},
                allow_auth_host="api.github.com",
                auth_header=auth_header,
                accept_mime_prefixes=("application/json",),
                timeout=15.0,
                transport=transport,
            )
        except WebFetchError:
            break
        if status in (403, 429):
            log.warning("GitHub 搜索触发限流（HTTP %s），停止本轮其余查询", status)
            break
        if status != 200:
            continue
        try:
            payload = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        for item in (payload.get("items") or []):
            if not isinstance(item, dict):
                continue
            if item.get("private") or item.get("archived") or item.get("fork"):
                continue
            full_name = str(item.get("full_name") or "").strip()
            html_url = str(item.get("html_url") or "").strip()
            if not full_name or not html_url:
                continue
            key = f"github:{full_name.lower()}"
            if key in seen:
                continue
            desc = str(item.get("description") or "").strip()
            repo_topics = [str(x).strip() for x in (item.get("topics") or []) if str(x).strip()]
            stars = int(item.get("stargazers_count") or 0)
            lang = str(item.get("language") or "").strip()
            lic_obj = item.get("license")
            lic_spdx = str(lic_obj.get("spdx_id") or "").strip() if isinstance(lic_obj, dict) else ""
            if lic_spdx.upper() == "NOASSERTION":
                lic_spdx = ""
            raw_summary = f"{desc} | Topics: {', '.join(repo_topics[:8])}" if repo_topics else desc
            hits, tscore = _topic_match(f"{full_name} {raw_summary} {lang}", active_topics, "github")
            if label != "近期活跃热门" and label not in hits:
                hits.append(label)
                tscore = max(tscore, 0.5)
            seen[key] = {
                "item_key": key,
                "source": "github",
                "title": full_name,
                "url": f"https://github.com/{full_name}",
                "canonical_url": f"https://github.com/{full_name}",
                "discuss_url": "",
                "raw_summary": raw_summary[:600],
                "meta": {
                    "stars": stars,
                    "forks": int(item.get("forks_count") or 0),
                    "open_issues": int(item.get("open_issues_count") or 0),
                    "language": lang,
                    "license": lic_spdx,
                    "created_at": str(item.get("created_at") or "")[:10],
                    "pushed_at": str(item.get("pushed_at") or "")[:10],
                    "homepage": str(item.get("homepage") or "").strip()[:200],
                    "topics": repo_topics[:8],
                },
                "topic_hits": hits,
                "topic_score": tscore,
                "popularity": stars,
            }
    return list(seen.values())


def fetch_hn_candidates(
    topics: list[dict],
    *,
    hours: int = 72,
    transport=None,
) -> list[dict]:
    """从免费的 Hacker News Algolia API 拉取高分 story 与 Show HN 候选。"""
    active_topics = [t for t in topics if t.get("enabled") and "hn" in (t.get("sources") or ["github", "hn"])]
    if not active_topics:
        return []
    now = int(time.time())
    endpoints = [
        f"https://hn.algolia.com/api/v1/search_by_date?tags=story&numericFilters=points>60,created_at_i>{now - hours * 3600}&hitsPerPage=30",
        f"https://hn.algolia.com/api/v1/search_by_date?tags=show_hn&numericFilters=points>25,created_at_i>{now - 7 * 86400}&hitsPerPage=25",
    ]
    seen: dict[str, dict] = {}
    for url in endpoints:
        try:
            status, _final, _ct, raw, _att = _safe_get(
                url,
                headers={"Accept": "application/json"},
                accept_mime_prefixes=("application/json",),
                timeout=15.0,
                transport=transport,
            )
        except WebFetchError:
            continue
        if status != 200:
            continue
        try:
            payload = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        for hit in (payload.get("hits") or []):
            if not isinstance(hit, dict):
                continue
            oid = str(hit.get("objectID") or "").strip()
            title = str(hit.get("title") or "").strip()
            target_url = str(hit.get("url") or "").strip()
            if not oid or not title or not target_url:
                continue
            try:
                canon = canonicalize_url(target_url)
            except ValueError:
                continue
            gh = parse_github_repo(canon)
            if gh:
                key = f"github:{gh[0].lower()}/{gh[1].lower()}"
                canon = f"https://github.com/{gh[0]}/{gh[1]}"
            else:
                key = "url:" + hashlib.sha256(canon.encode("utf-8")).hexdigest()[:24]
            if key in seen:
                continue
            points = int(hit.get("points") or 0)
            comments = int(hit.get("num_comments") or 0)
            tags_list = hit.get("_tags") if isinstance(hit.get("_tags"), list) else []
            is_show_hn = title.lower().startswith("show hn:") or ("show_hn" in tags_list)
            story_text = re.sub(r"<[^>]+>", " ", str(hit.get("story_text") or "")).strip()[:400]
            raw_summary = story_text or f"HN 热议：{points} 分 / {comments} 评论"
            hits, tscore = _topic_match(f"{title} {raw_summary} {target_url}", active_topics, "hn")
            seen[key] = {
                "item_key": key,
                "source": "hn",
                "title": title[:180],
                "url": target_url,
                "canonical_url": canon,
                "discuss_url": f"https://news.ycombinator.com/item?id={oid}",
                "raw_summary": raw_summary,
                "meta": {
                    "points": points,
                    "comments": comments,
                    "hn_id": oid,
                    "is_github": bool(gh),
                    "is_show_hn": is_show_hn,
                    "created_at": str(hit.get("created_at") or "")[:10],
                },
                "topic_hits": hits,
                "topic_score": tscore,
                "popularity": points * 4 + comments,
            }
    return list(seen.values())


def _load_known_keys(db) -> tuple[set[str], set[str]]:
    """加载正式库与收件箱中已存在的 item_key 与 canonical_url 用于硬去重。"""
    known_urls: set[str] = set()
    known_keys: set[str] = set()
    for row in db.execute(f"SELECT e.url FROM entries e WHERE {VISIBLE_ENTRY_SQL} AND e.url != ''"):
        try:
            canon = canonicalize_url(row[0])
            known_urls.add(canon)
            gh = parse_github_repo(canon)
            if gh:
                known_keys.add(f"github:{gh[0].lower()}/{gh[1].lower()}")
        except ValueError:
            continue
    for row in db.execute("SELECT item_key, canonical_url FROM scout_items"):
        known_keys.add(str(row[0]))
        known_urls.add(str(row[1]))
    return known_keys, known_urls


def _load_summary_vectors(store) -> tuple[list[str], list[str], np.ndarray | None]:
    """按需临时读取可见且已编译的 summary 向量（绝不改动全局检索矩阵缓存）。"""
    model = embed_model_name()
    with store.connect() as db:
        rows = db.execute(
            f"""SELECT sc.entry_id, COALESCE(NULLIF(n.title_zh,''), e.title) AS title, sc.embedding
                FROM search_chunks sc
                JOIN entries e ON e.id = sc.entry_id
                JOIN notes n ON n.entry_id = sc.entry_id
                WHERE sc.chunk_kind = 'summary'
                  AND sc.embed_model = ?
                  AND sc.embedding IS NOT NULL
                  AND n.state = 'done'
                  AND {VISIBLE_ENTRY_SQL}
                ORDER BY sc.id""",
            (model,),
        ).fetchall()
    if not rows:
        return [], [], None
    eids: list[str] = []
    titles: list[str] = []
    vecs: list[np.ndarray] = []
    dim: int | None = None
    for r in rows:
        v = np.frombuffer(r[2], dtype=np.float16).astype(np.float32)
        if dim is None:
            dim = len(v)
        if len(v) != dim:
            continue
        eids.append(str(r[0]))
        titles.append(str(r[1] or "")[:100])
        vecs.append(v)
    if not vecs:
        return [], [], None
    mat = np.vstack(vecs)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return eids, titles, mat / norms


def _rank_candidates_locally(store, candidates: list[dict], *, use_embeddings: bool = True) -> list[dict]:
    """结合本地 summary 向量兴趣相似度、主题命中与热度排序（Ollama 不可用自动降级）。"""
    if not candidates:
        return []

    kb_eids: list[str] = []
    kb_titles: list[str] = []
    kb_mat: np.ndarray | None = None
    cand_mat: np.ndarray | None = None

    if use_embeddings:
        kb_eids, kb_titles, kb_mat = _load_summary_vectors(store)
        if kb_mat is not None and len(kb_eids) > 0:
            texts = [f"{c['title']}\n{c['raw_summary']}" for c in candidates]
            cand_mat = _embed_texts(texts, timeout=30.0)

    has_vec = cand_mat is not None and kb_mat is not None and cand_mat.shape[0] == len(candidates)
    sims_mat = (cand_mat @ kb_mat.T) if has_vec else None

    for i, c in enumerate(candidates):
        pop = max(0.0, float(c.get("popularity") or 0.0))
        pop_norm = min(1.0, math.log1p(pop) / math.log1p(5000.0))
        tscore = float(c.get("topic_score") or 0.0)

        if sims_mat is not None:
            row_sims = sims_mat[i]
            top_k = np.sort(row_sims)[-min(5, len(row_sims)):]
            interest_sim = max(0.0, float(np.mean(top_k)))
            best_idx = int(np.argmax(row_sims))
            best_sim = float(row_sims[best_idx])
            c["max_kb_sim"] = round(best_sim, 4)
            if best_sim >= 0.35:
                c["related_entry_id"] = kb_eids[best_idx]
                c["related_title"] = kb_titles[best_idx]
            else:
                c["related_entry_id"] = ""
                c["related_title"] = ""
            c["score"] = round(0.55 * interest_sim + 0.30 * tscore + 0.15 * pop_norm, 4)
        else:
            c["max_kb_sim"] = 0.0
            c["related_entry_id"] = ""
            c["related_title"] = ""
            c["score"] = round(0.65 * tscore + 0.35 * pop_norm, 4)

    candidates.sort(key=lambda x: (x["score"], x.get("popularity") or 0), reverse=True)
    return candidates


def _curate_with_opencode(store, top_candidates: list[dict], *, max_items: int) -> tuple[list[dict] | None, str]:
    """使用单次云端请求精选公开候选（绝不发送私人收藏正文/附注/摘要）。"""
    if settings().get("v5_cloud_enabled", True) is False:
        return None, "cloud_disabled"
    try:
        provider = active_llm_provider()
    except Exception:
        return None, "invalid_provider"
    if provider != "opencode-go" and not bool(settings().get("scout_allow_cloud", False)):
        # 按量付费 API 默认不悄悄调用云端雷达，需显式设置 scout_allow_cloud=true
        return None, "non_opencode_provider"
    if store.meta("compile_paused") == "1":
        return None, "paused"
    if not opencode_configured()["available"]:
        return None, "opencode_unavailable"

    lines = []
    for idx, c in enumerate(top_candidates, 1):
        meta = c.get("meta") or {}
        if c["source"] == "github":
            created = meta.get("created_at") or ""
            age = format_repo_age(created)
            age_part = f"({age})" if age else ""
            lic = meta.get("license") or "未声明"
            metric = (
                f"Stars={meta.get('stars', 0)}, Forks={meta.get('forks', 0)}, "
                f"Issues={meta.get('open_issues', 0)}, 建仓={created or '未知'}{age_part}, 协议={lic}"
            )
        else:
            hn_kind = "Show HN" if meta.get("is_show_hn") else "社区热议"
            created = meta.get("created_at") or "未知"
            metric = (
                f"类型={hn_kind}, Points={meta.get('points', 0)}, "
                f"Comments={meta.get('comments', 0)}, 发布={created}"
            )
        topics = ", ".join(c.get("topic_hits") or []) or "通用热门"
        lines.append(
            f"[{idx}] 来源={c['source']} | 标题={c['title']} | {metric} | 命中主题={topics}\n"
            f"    URL={c['url']}\n"
            f"    公开简介={c['raw_summary'][:300]}"
        )
    user_prompt = f"最多精选 {max_items} 条（keep=true）。公开候选列表：\n\n" + "\n\n".join(lines)

    try:
        sid = f"shicang-scout-{int(time.time())}"
        if provider == "opencode-go":
            res = call_opencode_deepseek(
                SCOUT_SYSTEM_PROMPT,
                user_prompt,
                session_id=sid,
                store=store,
                max_tokens=2500,
                temperature=0.2,
                kind="scout",
            )
        else:
            res = call_cloud_llm(
                SCOUT_SYSTEM_PROMPT,
                user_prompt,
                session_id=sid,
                store=store,
                max_tokens=2500,
                temperature=0.2,
                kind="scout",
            )
    except Exception as exc:
        log.warning("雷达 AI 精选降级（%s）", type(exc).__name__)
        return None, f"llm_fallback:{type(exc).__name__}"

    raw = (res.text or "").strip()
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return None, "llm_parse_failed"
    try:
        arr = json.loads(m.group(0))
    except ValueError:
        return None, "llm_parse_failed"
    if not isinstance(arr, list):
        return None, "llm_parse_failed"

    selected: list[dict] = []
    used_idx: set[int] = set()
    for item in arr:
        if not isinstance(item, dict) or not item.get("keep"):
            continue
        try:
            idx = int(item.get("idx"))
        except (TypeError, ValueError):
            continue
        # 严格校验索引，拒绝模型幻觉编号或伪造 URL
        if idx < 1 or idx > len(top_candidates) or idx in used_idx:
            continue
        used_idx.add(idx)
        base = dict(top_candidates[idx - 1])
        base["title_zh"] = str(item.get("title_zh") or base["title"]).strip()[:120]
        base["reason_zh"] = str(item.get("reason_zh") or base["raw_summary"]).strip()[:240]
        raw_maturity = str(item.get("maturity") or "").strip()
        base["maturity"] = raw_maturity if raw_maturity in SCOUT_MATURITY_LABELS else _infer_maturity(base)
        raw_caveat = str(item.get("caveat_zh") or "").strip()
        base["caveat_zh"] = raw_caveat[:220] if raw_caveat else _fallback_caveat(base)
        selected.append(base)
        if len(selected) >= max_items:
            break
    return selected, "ok"


def _fallback_reason(c: dict) -> str:
    meta = c.get("meta") or {}
    if c["source"] == "github":
        stars = meta.get("stars", 0)
        lang = meta.get("language") or ""
        prefix = f"GitHub ★{stars}" + (f" · {lang}" if lang else "")
        desc = c.get("raw_summary") or "近期活跃开源项目"
        return f"{prefix}：{desc}"[:240]
    pts = meta.get("points", 0)
    return f"HN ▲{pts}：{c.get('raw_summary') or c['title']}"[:240]


def _acquire_scout_lease(store) -> float | None:
    now = time.time()
    until = now + SCOUT_LEASE_SECONDS
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT value FROM meta WHERE key='scout_lease_until'").fetchone()
        if row and float(row[0] or 0) > now:
            return None
        db.execute("INSERT OR REPLACE INTO meta VALUES ('scout_lease_until', ?)", (str(until),))
    return until


def _release_scout_lease(store) -> None:
    try:
        with store.connect() as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES ('scout_lease_until', '0')")
    except Exception:
        pass


def run_scout(
    store,
    *,
    manual: bool = False,
    use_llm: bool = True,
    use_embeddings: bool = True,
    max_items: int = 8,
    transport=None,
) -> dict:
    """执行一轮完整的雷达巡检：拉取 → 硬去重 → 本地打分 → 可选单次 OpenCode Go 精选 → 写入收件箱。"""
    ensure_default_topics(store)
    lease = _acquire_scout_lease(store)
    if lease is None:
        return {"skipped": True, "reason": "already_running", "added": 0}

    max_items = max(1, min(int(max_items or 8), 20))
    batch_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    warnings: list[str] = []
    source_counts = {"github": 0, "hn": 0}
    used_llm = False
    llm_note = "disabled"

    try:
        topics = list_topics(store)
        raw_candidates: dict[str, dict] = {}

        try:
            gh_list = fetch_github_candidates(topics, transport=transport)
            source_counts["github"] = len(gh_list)
            for c in gh_list:
                raw_candidates.setdefault(c["item_key"], c)
        except Exception as exc:
            warnings.append(f"GitHub 拉取异常（{type(exc).__name__}）")

        try:
            hn_list = fetch_hn_candidates(topics, transport=transport)
            source_counts["hn"] = len(hn_list)
            for c in hn_list:
                # 若 HN 指向同一 GitHub 仓库，保留已有 GitHub 元数据并补充讨论链接
                if c["item_key"] in raw_candidates:
                    raw_candidates[c["item_key"]]["discuss_url"] = c["discuss_url"]
                    continue
                raw_candidates[c["item_key"]] = c
        except Exception as exc:
            warnings.append(f"Hacker News 拉取异常（{type(exc).__name__}）")

        fetched = len(raw_candidates)
        with store.connect() as db:
            known_keys, known_urls = _load_known_keys(db)

        fresh = [
            c for c in raw_candidates.values()
            if c["item_key"] not in known_keys and c["canonical_url"] not in known_urls
        ]
        deduped = fetched - len(fresh)

        ranked = _rank_candidates_locally(store, fresh, use_embeddings=use_embeddings)
        shortlist = ranked[:12]

        final_items: list[dict] = []
        if shortlist and use_llm:
            curated, llm_note = _curate_with_opencode(store, shortlist, max_items=max_items)
            if curated is not None:
                used_llm = True
                final_items = curated
            else:
                warnings.append(f"已降级使用本地排序（{llm_note}）")
        if not final_items and shortlist:
            for c in shortlist[:max_items]:
                item = dict(c)
                item["title_zh"] = item["title"][:120]
                item["maturity"] = _infer_maturity(item)
                item["reason_zh"] = _fallback_reason(item)
                item["caveat_zh"] = _fallback_caveat(item)
                final_items.append(item)

        now = time.time()
        added = 0
        with store.connect() as db:
            for c in final_items:
                cur = db.execute(
                    """INSERT OR IGNORE INTO scout_items(
                           item_key, source, title, title_zh, url, canonical_url, discuss_url,
                           raw_summary, meta_json, topic_hits, score, max_kb_sim,
                           related_entry_id, related_title, reason_zh, maturity, caveat_zh,
                           state, batch_id, discovered_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'inbox', ?, ?)""",
                    (
                        c["item_key"],
                        c["source"],
                        c["title"][:180],
                        (c.get("title_zh") or c["title"])[:180],
                        c["url"],
                        c["canonical_url"],
                        c.get("discuss_url") or "",
                        (c.get("raw_summary") or "")[:600],
                        json.dumps(c.get("meta") or {}, ensure_ascii=False),
                        json.dumps(c.get("topic_hits") or [], ensure_ascii=False),
                        float(c.get("score") or 0.0),
                        float(c.get("max_kb_sim") or 0.0),
                        c.get("related_entry_id") or "",
                        c.get("related_title") or "",
                        (c.get("reason_zh") or "")[:300],
                        (c.get("maturity") or _infer_maturity(c))[:24],
                        (c.get("caveat_zh") or _fallback_caveat(c))[:240],
                        batch_id,
                        now,
                    ),
                )
                added += cur.rowcount

        report = {
            "batch_id": batch_id,
            "manual": manual,
            "fetched": fetched,
            "deduped": deduped,
            "added": added,
            "used_llm": used_llm,
            "llm_note": llm_note,
            "sources": source_counts,
            "warnings": warnings,
            "finished_at": now,
        }
        store.set_meta("scout_last_run_at", str(now))
        store.set_meta("scout_last_summary", json.dumps(report, ensure_ascii=False))
        return report
    finally:
        _release_scout_lease(store)


def inbox_count(store) -> int:
    try:
        with store.connect() as db:
            if not has_scout_tables(db):
                return 0
            return int(db.execute("SELECT COUNT(*) FROM scout_items WHERE state='inbox'").fetchone()[0])
    except Exception:
        return 0


def list_scout_items(
    store,
    *,
    state: str = "inbox",
    source: str = "",
    limit: int = 30,
    offset: int = 0,
) -> dict:
    st = state if state in ("inbox", "saved", "ignored") else "inbox"
    limit = max(1, min(int(limit or 30), 60))
    offset = max(0, int(offset or 0))
    clauses = ["state = ?"]
    params: list = [st]
    if source in ("github", "hn"):
        clauses.append("source = ?")
        params.append(source)
    where = " AND ".join(clauses)

    with store.connect() as db:
        if not has_scout_tables(db):
            return {"items": [], "total": 0, "inbox_count": 0, "last_summary": None}
        has_decision_cols = has_scout_decision_columns(db)
        total = int(db.execute(f"SELECT COUNT(*) FROM scout_items WHERE {where}", params).fetchone()[0])
        unread = int(db.execute("SELECT COUNT(*) FROM scout_items WHERE state='inbox'").fetchone()[0])
        rows = db.execute(
            f"SELECT * FROM scout_items WHERE {where} ORDER BY discovered_at DESC, score DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()
        last_raw = db.execute("SELECT value FROM meta WHERE key='scout_last_summary'").fetchone()

    items = []
    for r in rows:
        try:
            meta = json.loads(r["meta_json"] or "{}")
        except ValueError:
            meta = {}
        maturity_val = (r["maturity"] if has_decision_cols else "") or ""
        caveat_val = (r["caveat_zh"] if has_decision_cols else "") or ""
        base_item = {
            "id": int(r["id"]),
            "item_key": r["item_key"],
            "source": r["source"],
            "title": r["title"],
            "title_zh": r["title_zh"] or r["title"],
            "url": r["url"],
            "discuss_url": r["discuss_url"],
            "raw_summary": r["raw_summary"],
            "meta": meta,
            "topic_hits": _parse_json_list(r["topic_hits"]),
            "score": float(r["score"] or 0.0),
            "max_kb_sim": float(r["max_kb_sim"] or 0.0),
            "related_entry_id": r["related_entry_id"],
            "related_title": r["related_title"],
            "reason_zh": r["reason_zh"],
            "state": r["state"],
            "saved_entry_id": r["saved_entry_id"],
            "discovered_at": r["discovered_at"],
            "decided_at": r["decided_at"],
        }
        resolved_maturity = maturity_val if maturity_val in SCOUT_MATURITY_LABELS else _infer_maturity(base_item)
        base_item["maturity"] = resolved_maturity
        base_item["maturity_class"] = SCOUT_MATURITY_CLASS_MAP.get(resolved_maturity, "experiment")
        base_item["caveat_zh"] = caveat_val
        base_item["repo_age"] = format_repo_age(meta.get("created_at") or "")
        base_item["license_label"] = str(meta.get("license") or "").strip()
        items.append(base_item)
    last_summary = json.loads(last_raw[0]) if last_raw and last_raw[0] else None
    return {"items": items, "total": total, "inbox_count": unread, "last_summary": last_summary}


def decide_scout_item(store, item_id: int, action: Literal["save", "ignore"]) -> dict:
    """对收件箱候选执行原子「收入拾藏」或「忽略」（双击与并发均幂等）。"""
    if action not in ("save", "ignore"):
        raise ValueError("action 必须为 save 或 ignore")
    now = time.time()
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM scout_items WHERE id=?", (int(item_id),)).fetchone()
        if not row:
            raise KeyError("未找到该雷达候选")
        if action == "ignore":
            db.execute(
                "UPDATE scout_items SET state='ignored', decided_at=? WHERE id=?",
                (now, int(item_id)),
            )
            return {"ignored": True, "item_id": int(item_id)}

        # save：若已收入，幂等返回现有 entry_id
        if row["state"] == "saved" and row["saved_entry_id"]:
            return {"saved": True, "entry_id": row["saved_entry_id"], "item_id": int(item_id), "duplicate": True}

        pid, _kind, _created = store._add_url(
            db,
            row["url"],
            title=row["title_zh"] or row["title"],
            source="scout",
            source_key=f"scout:{row['item_key']}",
        )
        db.execute(
            "UPDATE scout_items SET state='saved', saved_entry_id=?, decided_at=? WHERE id=?",
            (pid, now, int(item_id)),
        )
        return {"saved": True, "entry_id": pid, "item_id": int(item_id), "duplicate": False}


async def scout_scheduler_loop(store, stop) -> None:
    """可选后台定时巡检（仅在 config/local.json 设置 scout_auto_enabled=true 时启动）。"""
    import asyncio

    interval = max(3600.0, float(settings().get("scout_interval_seconds") or DEFAULT_AUTO_INTERVAL_SECONDS))
    while not stop.is_set():
        try:
            last_raw = await asyncio.to_thread(store.meta, "scout_last_run_at", "0")
            last_at = float(last_raw or 0)
            if time.time() - last_at >= interval:
                await asyncio.to_thread(run_scout, store, manual=False, use_llm=True)
        except Exception as exc:
            log.warning("后台雷达巡检异常（%s）", type(exc).__name__)
        try:
            await asyncio.wait_for(stop.wait(), 1800)
        except TimeoutError:
            pass
