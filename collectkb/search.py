from __future__ import annotations

import logging
import math
import re
import unicodedata
from functools import lru_cache

STOP = set("的 了 是 我 你 他 它 之前 以前 那个 哪些 什么 帮我 找找 找到 有没有 一个 一些 收藏 过 做 想 用 看 里面 值得 尝试 最近 帮 这条 这个 可以 相关 please find saved collection collections show the a an and or to for of my me".split())
STOP.update('资料 内容 工具 推荐 怎么 如何 哪里 想要 能够 需要 这些 那些 一样 直接 有点 东西 所有 不用 不想 请 请帮 教的 是啥'.split())
STOP.update('存在 主题 关于 这个 那个 这些 那些 什么 怎么 如何 哪些 有没有 可以 需要 使用 进行 问题 方面 情况 不同 主要 一下 看看 想要 希望 推荐 帮我 找找 找到 资料 内容 相关 东西 所有 不用 不想 please show find'.split())
# Broad subject words still carry intent, but on their own they match almost everything.
# They are down-weighted instead of dropped; a query needs one more specific word to rank well.
BROAD = set('ai 工具 项目 教程 方法 视频 设计 系统 网站 资源 学习 开发 技术 模型 开源 工作流 插件 软件 平台 agent app tool tools project projects tutorial design system video resource resources'.split())
ALIASES = {
    "ui": "界面", "组件库": "components component library",
    "手绘": "handdrawn sketch sketchbook handwritten", "纸张": "paper looseleaf",
    "three.js": "threejs webgl r3f 3d 三维", "3d": "three.js threejs blender webgl 三维",
    "游戏开发": "godot unity unreal game gamedev", "开源": "github opensource open source",
    "工作流": "workflow automation n8n", "ai": "人工智能 大模型 llm",
    "动画": "animation motion remotion anime 时间线", "动效": "animation motion shader",
    "像素": "pixel sprite sprites aseprite", "像素画": "pixel sprite aseprite",
    "三维": "3d", "白盒": "白模 blockout greybox graybox", "村子": "村庄 village",
    "配音": "tts voiceover", "解说": "讲解 narration", "标志": "logo", "logo": "标志",
}


def rank_documents(rows, query):
    """Entry-frequency weighting avoids rewarding repeated OCR or broad aliases.

    Work on small indexed rows first; only hydrate the requested result page later.
    Coverage is lexical support, never a semantic confidence score. Broad subject words
    (工具/项目/设计/AI) are down-weighted, and a query with only broad words must clear a
    higher bar, so "不存在的主题" cannot return ten unrelated archives.
    """
    base = terms(query, query=True)[:32]
    groups = [{word, *terms(ALIASES.get(word, ''), query=True)} for word in base]
    if not groups:
        return []
    broad = [word in BROAD or len(word) <= 2 for word in base]
    documents, frequencies = [], [set() for _ in groups]
    entries = {r['entry_id'] for r in rows}
    for row in rows:
        # Translation rows inherit the collection title for FTS, but that title
        # cannot turn an unrelated translated video passage into evidence.
        words = set(((row['title'] if row['kind'] != 'translation' else '') + ' ' + row['body']).split())
        matches = [i for i, group in enumerate(groups) if words & group]
        for i in matches:
            frequencies[i].add(row['entry_id'])
        documents.append((dict(row), matches, words))
    idf = [1 + math.log((len(entries) + 1) / (len(ids) + 1)) for ids in frequencies]
    weights = [idf[i] * (0.35 if broad[i] else 1.0) for i in range(len(groups))]
    total = sum(weights) or 1.0
    ranked = []
    for row, matches, words in documents:
        coverage = sum(weights[i] for i in matches) / total
        # At least one non-broad term must match; otherwise broad words alone rank the archive.
        specific = [i for i in matches if not broad[i]]
        if not specific and coverage < 0.6:
            continue
        # A distinctive long literal can rescue a paraphrase with many absent words.
        # Keep it visibly partial; a two-character generic match cannot rescue an unknown topic.
        distinctive = any(len(base[i]) >= 3 and len(frequencies[i]) == 1 and base[i] in words for i in matches)
        if coverage < 0.3 and not distinctive:
            continue
        # Source text and project descriptions carry topic intent; screen OCR can be an example.
        boost = {'entry': 8, 'project': 10, 'knowledge': 3, 'translation': 3, 'evidence': 0}.get(row['kind'], 0)
        exact = sum(weights[i] for i in matches if base[i] in words) / total
        title = (row['title'] or '').casefold()
        title_hit = sum(weights[i] for i in matches if base[i] in title) / total
        row['score'] = (coverage * 55 + exact * 25 + title_hit * 20 + min(10, -float(row['rank'])) + boost
                        + (6 if row['kind'] in ('project', 'knowledge_project') and specific else 0))
        row['coverage'] = round(coverage, 3)
        row['specific'] = bool(specific)
        # A single leftover token (e.g. "xyz") is a literal match, not a topic match.
        row['low_context'] = len(base) == 1
        row['matched_terms'] = [base[i] for i in matches]
        ranked.append(row)
    return sorted(ranked, key=lambda r: r['score'], reverse=True)


@lru_cache(maxsize=1)
def segmenter():
    import jieba
    jieba.setLogLevel(logging.ERROR)
    tokenizer = jieba.Tokenizer()
    # Keep Chinese queries read-only even on the first call in a fresh MCP process.
    tokenizer.FREQ, tokenizer.total = tokenizer.gen_pfdict(tokenizer.get_dict_file())
    tokenizer.initialized = True
    for word in ["组件库", "游戏开发", "手绘", "纸张", "工作流", "大模型", "开源"]:
        tokenizer.add_word(word)
    return tokenizer


def terms(text: str, query: bool = False) -> list[str]:
    text = normalized(text)
    words = re.findall(r"[a-z0-9]+(?:[._+-][a-z0-9]+)*|[\u3400-\u9fff]+", text)
    result = []
    for word in words:
        if re.search(r"[\u3400-\u9fff]", word):
            chunks = segmenter().cut_for_search(word) if not query else segmenter().cut(word)
            result.extend(w for w in chunks if len(w) > 1 and w not in STOP)
            if not query:
                result.extend(word[i:i + 2] for i in range(len(word) - 1))
        elif word not in STOP:
            result.append(word)
            if "." in word:
                result.extend(word.split("."))
    return list(dict.fromkeys(result))


@lru_cache(maxsize=4096)
def indexed(text: str) -> str:
    return " ".join(terms(text))


@lru_cache(maxsize=1)
def chinese_converter():
    from opencc import OpenCC
    return OpenCC('t2s')


@lru_cache(maxsize=256)
def normalized(text: str) -> str:
    return chinese_converter().convert(unicodedata.normalize('NFKC', text).casefold())


def query_terms(query: str) -> list[str]:
    base = terms(query, query=True)
    # Only bounded, explicit synonyms; no model fabricates missing document content.
    extra = []
    for word in base:
        extra.extend(terms(ALIASES.get(word, ""), query=True))
    return list(dict.fromkeys(base + extra))[:64]


def excerpt(body: str, query: str, size: int = 480) -> str:
    lower = normalized(body)
    hits = [lower.find(t) for t in terms(query, query=True) if t in lower]
    start = max(0, min(hits) - 80) if hits else 0
    return ("…" if start else "") + body[start:start + size] + ("…" if len(body) > start + size else "")
