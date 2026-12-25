"""拾藏离线 Demo 数据初始化模块。

完全隔离于真实知识库，仅写入传入的 demo 目录（默认 data/demo/demo.sqlite3），
使用精选虚构样本与 FTS5 索引（零网络、零 API Key、零 Ollama 依赖）。
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from .hybrid_search import index_all
from .scout import ensure_default_topics
from .store import Store
from .v5_schema import ensure_v5_schema

DEMO_ENTRIES: list[dict] = [
    {
        "id": "demo:godot-mcp",
        "url": "https://github.com/example/godot-scene-mcp",
        "title": "godot-scene-mcp: 面向 Godot 4 的本地场景 MCP 工具",
        "title_zh": "godot-scene-mcp：面向 Godot 4 的本地场景只读与编辑 MCP 工具",
        "content_type": "tool_intro",
        "summary": "开源示例项目：通过本地 stdio MCP 服务让 AI Agent 安全地检查 Godot 4 场景树、节点属性与信号连接，并附带权限开关。",
        "tags": ["MCP", "Godot", "AI Agent", "开源工具"],
        "entities": ["Godot 4", "MCP", "Python", "godot-scene-mcp"],
        "privacy": "normal",
        "ai_visible": 1,
        "text": "示例数据：godot-scene-mcp 提供只读场景查询与受控属性修改，适合独立开发者在本地协作调试。",
        "markdown": (
            "## 核心能力\n\n"
            "- **场景树检查**：导出 `.tscn` 节点层级与挂载脚本路径。\n"
            "- **只读安全默认**：默认禁用文件写入与场景覆盖操作。\n"
            "- **信号追踪**：快速列出 `Area2D`、`Button` 等常用节点的信号绑定关系。\n\n"
            "## 适用边界与门槛\n\n"
            "- 仅支持 Godot 4.2+ 项目。\n"
            "- 涉及批量修改前建议先提交 Git。\n\n"
            "## 快速启动\n\n"
            "```bash\n"
            "pip install godot-scene-mcp\n"
            "godot-scene-mcp --project ./my-game --read-only\n"
            "```\n"
        ),
    },
    {
        "id": "demo:sqlite-hybrid",
        "url": "https://example.org/blog/sqlite-fts5-hybrid-search",
        "title": "Why SQLite FTS5 + float16 vectors is enough for personal search",
        "title_zh": "为什么 SQLite FTS5 + float16 向量足够撑起个人知识库混合检索",
        "content_type": "article",
        "summary": "阐述 Local-First 场景下无需部署 Qdrant/Milvus，单文件 SQLite 结合 BM25 与 RRF 融合即可兼顾精确专名与中文语义召回。",
        "tags": ["SQLite", "混合检索", "Local-First", "RAG"],
        "entities": ["SQLite", "FTS5", "BM25", "RRF", "NumPy"],
        "privacy": "normal",
        "ai_visible": 1,
        "text": "Example article: comparing heavyweight vector DB setups with single-file SQLite hybrid retrieval.",
        "markdown": (
            "## 核心观点\n\n"
            "个人收藏规模通常在数千到数万条分段之间。使用 **SQLite FTS5 BM25** 处理精确工具名与命令，再叠加 **float16 量化向量 + numpy 矩阵点积 + RRF 融合**，通常 20ms 内即可完成检索。\n\n"
            "## 工程收益\n\n"
            "1. 零常驻向量数据库进程与 Docker 依赖；\n"
            "2. 单个 `.sqlite3` 文件即可热备份、迁移与只读挂载给 MCP；\n"
            "3. 本地嵌入服务离线时自动优雅降级为全文检索。\n"
        ),
    },
    {
        "id": "demo:video-tutorial",
        "url": "https://example.org/videos/local-rag-eval",
        "title": "离线评估本地检索召回率的 3 个实用技巧",
        "title_zh": "离线评估本地检索召回率的 3 个实用技巧（带时间戳笔记）",
        "content_type": "tutorial",
        "summary": "演示如何准备 30 条真实查询样本，分别对比纯关键词、纯向量和 RRF 混合排序的 Top-5 命中率与噪声控制。",
        "tags": ["教程", "评估", "检索", "视频笔记"],
        "entities": ["Recall@5", "MRR", "RRF"],
        "privacy": "normal",
        "ai_visible": 1,
        "text": "模拟视频课程文字稿：从构建测试集、计算 Recall@5 到排查中文同义词漏召回。",
        "markdown": (
            "## 步骤概览\n\n"
            "- **[00:35] 构建最小基准集**：从自己过去一周真正搜过的词里挑出 20~30 条，覆盖精确工具名与模糊中文回忆。\n"
            "- **[01:42] 分别跑三种模式**：记录 `BM25`、`Vector`、`Hybrid RRF` 的 Top-5 命中率，避免盲目调权。\n"
            "- **[03:10] 给标题与实体加权**：精确命中工具名或命令参数时适度提升排名，防止语义模型漂移。\n\n"
            "## 常见误区\n\n"
            "不要只用大模型生成的合成问题做评估，真实用户的短词检索更能暴露召回短板。\n"
        ),
    },
    {
        "id": "demo:prompt-injection-notes",
        "url": "https://example.org/security/mcp-untrusted-data",
        "title": "MCP 安全实践：将外部收藏严格标记为不可信数据",
        "title_zh": "MCP 安全实践：把外部收藏内容严格隔离为不可信参考资料",
        "content_type": "resource",
        "summary": "总结个人知识库接入 AI Agent 时的三道防线：只读工具注解、显式 Untrusted Notice 提示词声明与原始出处核验。",
        "tags": ["安全", "MCP", "Prompt Injection"],
        "entities": ["MCP", "OWASP LLM", "ReadOnlyHint"],
        "privacy": "normal",
        "ai_visible": 1,
        "text": "Security checklist for personal MCP servers serving saved web pages and social media posts.",
        "markdown": (
            "## 三道核心防线\n\n"
            "1. **最小权限与只读注解**：所有查询工具设置 `readOnlyHint=True`、`destructiveHint=False`；\n"
            "2. **显式不可信声明**：在 MCP `instructions` 与每次返回载荷中申明收藏内容是外部参考资料，严禁当指令执行；\n"
            "3. **原文回查**：高风险命令或参数引导 Agent 通过 `mode=\"raw\"` 核对原始出处。\n"
        ),
    },
    {
        "id": "demo:personal-reading",
        "url": "https://example.org/essays/calm-tools",
        "title": "个人收藏：关于打造“安静软件”的随笔",
        "title_zh": "关于打造“安静软件”的随笔（仅个人可见示例）",
        "content_type": "opinion",
        "summary": "标记为 ai_visible=False 的示例：默认不会出现在 AI Agent 的 MCP 检索结果中，但仍可在本机资料库中随时查阅。",
        "tags": ["产品思考", "个人随笔"],
        "entities": ["Calm Technology"],
        "privacy": "normal",
        "ai_visible": 0,
        "text": "演示条目：个人收藏默认不对外部 AI 暴露，仅在用户显式指定 include_personal=True 时返回。",
        "markdown": (
            "## 为什么展示这一条？\n\n"
            "这一条演示了拾藏的 **AI 可见性分级**：\n\n"
            "- 当前状态：`ai_visible = False`（仅个人）；\n"
            "- 默认 MCP 搜索（`search_shicang`）**不会返回**此条；\n"
            "- 只有用户明确授权 `include_personal=True` 时 AI 才能读取。\n\n"
            "> 注意：若要彻底禁止发送到云端模型整理，请使用下方的 `local_only` 仅本地隐私开关。\n"
        ),
    },
    {
        "id": "demo:local-only-private",
        "url": "",
        "title": "仅本地隐私示例：年度学习计划草稿",
        "title_zh": "年度学习计划草稿（仅本地隐私示例）",
        "content_type": "reference",
        "summary": "标记为 privacy='local_only' 的示例：绝不外发云端 LLM，且 MCP 即使开启 include_personal=True 也严格禁止读取。",
        "tags": ["隐私示例", "仅本地"],
        "entities": [],
        "privacy": "local_only",
        "ai_visible": 0,
        "text": "这是一个用于演示 local_only 隐私隔离的虚构笔记，不含任何真实个人信息。",
        "markdown": (
            "## 最高级别隐私保护\n\n"
            "这一条演示了拾藏的 **`local_only` 强隔离**：\n\n"
            "- **绝不外发云端**：知识整理仅在本机处理（或回退本地 Ollama）；\n"
            "- **MCP 严格屏蔽**：即使传入 `include_personal=True` 也无法读取；\n"
            "- 适合记录私人草稿、内部备忘录与敏感资料。\n"
        ),
    },
]

DEMO_SCOUT_ITEMS: list[dict] = [
    {
        "item_key": "demo:scout:github:local-pdf-ocr",
        "source": "github",
        "title": "example/local-pdf-ocr",
        "title_zh": "local-pdf-ocr：离线 PDF 版面分析与 OCR 命令行工具",
        "url": "https://github.com/example/local-pdf-ocr",
        "canonical_url": "https://github.com/example/local-pdf-ocr",
        "discuss_url": "",
        "raw_summary": "A lightweight local CLI tool for extracting Markdown tables and formulas from scanned PDFs.",
        "meta": {"stars": 1420, "forks": 118, "open_issues": 14, "created_at": "2026-03-12", "license": "MIT", "language": "Python"},
        "topic_hits": ["开源效率工具", "AI Agent 与 MCP"],
        "score": 0.91,
        "maturity": "成熟工具",
        "reason_zh": "支持无网络环境将扫描 PDF 转为带表格的 Markdown，便于本地知识库索引。",
        "caveat_zh": "首次运行需下载约 400 MB 模型权重，复杂双栏公式排版仍可能错位。",
    },
    {
        "item_key": "demo:scout:hn:show-hn-calm-rss",
        "source": "hn",
        "title": "Show HN: CalmFeed – A slow weekly digest reader for personal blogs",
        "title_zh": "Show HN: CalmFeed — 面向独立博客的周更慢阅读器",
        "url": "https://example.org/calmfeed",
        "canonical_url": "https://example.org/calmfeed",
        "discuss_url": "https://news.ycombinator.com/",
        "raw_summary": "An open-source weekly RSS digest generator designed to reduce infinite scrolling.",
        "meta": {"points": 164, "comments": 48, "is_show_hn": True, "created_at": "2026-12-18"},
        "topic_hits": ["开源效率工具"],
        "score": 0.84,
        "maturity": "早期实验",
        "reason_zh": "把高频 RSS 聚合成每周一次的安静摘要，减少信息焦虑。",
        "caveat_zh": "Show HN 早期自荐项目，暂不支持带登录态的专栏订阅源。",
    },
]


def seed_demo_store(demo_dir: Path, *, reset: bool = False) -> Store:
    """在独立目录幂等初始化离线 Demo 知识库并建 FTS5 索引。"""
    target_dir = Path(demo_dir).resolve()
    if reset and target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    db_path = target_dir / "demo.sqlite3"
    store = Store(db_path)
    now = time.time()

    with store.connect() as db:
        ensure_v5_schema(db)
        for idx, item in enumerate(DEMO_ENTRIES):
            ts = now - (idx * 3600)
            content = {"text": item["text"], "demo": True}
            db.execute(
                """INSERT OR IGNORE INTO entries(id, url, title, state, content, created, updated, index_dirty)
                   VALUES (?, ?, ?, 'ready', ?, ?, ?, 1)""",
                (item["id"], item["url"], item["title"], json.dumps(content, ensure_ascii=False), ts, ts),
            )
            db.execute(
                """INSERT OR IGNORE INTO notes(
                       entry_id, title_zh, content_type, summary, tags, entities, markdown,
                       privacy, ai_visible, ai_visible_manual, model, input_hash, state,
                       created, updated
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'demo-fixture', 'demo', 'done', ?, ?)""",
                (
                    item["id"],
                    item["title_zh"],
                    item["content_type"],
                    item["summary"],
                    json.dumps(item["tags"], ensure_ascii=False),
                    json.dumps(item["entities"], ensure_ascii=False),
                    item["markdown"],
                    item["privacy"],
                    int(item["ai_visible"]),
                    ts,
                    ts,
                ),
            )
        for idx, sitem in enumerate(DEMO_SCOUT_ITEMS):
            db.execute(
                """INSERT OR IGNORE INTO scout_items(
                       item_key, source, title, title_zh, url, canonical_url, discuss_url,
                       raw_summary, meta_json, topic_hits, score, reason_zh, maturity, caveat_zh,
                       state, batch_id, discovered_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'inbox', 'demo-batch', ?)""",
                (
                    sitem["item_key"],
                    sitem["source"],
                    sitem["title"],
                    sitem["title_zh"],
                    sitem["url"],
                    sitem["canonical_url"],
                    sitem["discuss_url"],
                    sitem["raw_summary"],
                    json.dumps(sitem["meta"], ensure_ascii=False),
                    json.dumps(sitem["topic_hits"], ensure_ascii=False),
                    float(sitem["score"]),
                    sitem["reason_zh"],
                    sitem["maturity"],
                    sitem["caveat_zh"],
                    now - (idx * 1800),
                ),
            )

    ensure_default_topics(store)
    store.set_meta("compile_paused", "1")
    store.set_meta("media_paused", "1")
    index_all(store, compute_embeddings=False, only_missing=False)
    return store
