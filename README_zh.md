<div align="center">

# 拾藏（Shicang）

**Local-First 个人多媒体收藏与 AI 知识库：单文件 SQLite、原媒体永久留存、时间戳联动 Markdown 笔记、本地混合检索与安全只读 MCP。**

[English](README.md) · [简体中文](README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-2d5e45.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![CI](https://github.com/ttacg/shicang-kb/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

</div>

拾藏把你收藏的网页文章、GitHub 开源项目、随手笔记、本地音视频以及可选的 Telegram 私人频道转发内容，统一归档进**单个 SQLite 数据库**与 SHA-256 去重的本地原件目录。通过可配置的强模型或本地 Ollama 整理为干净的中文 Markdown 笔记，利用 **SQLite FTS5 + float16 本地向量混合检索**，并以**极简 3 工具只读 MCP** 安全赋能你的日常 AI Agent。

![拾藏资料库 Demo 界面](docs/assets/demo-library.png)

---

## 30 秒离线体验（Demo 模式）

无需任何 API Key、无需安装 Ollama、也无需配置 Telegram：

```bash
git clone https://github.com/ttacg/shicang-kb.git
cd shicang-kb
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -e .
shicang demo
```

浏览器打开 `http://127.0.0.1:8766`。Demo 数据完全隔离在 `data/demo/` 下，绝不会触碰真实资料库。

---

## 与同类工具对比

| 能力 | 拾藏（Shicang） | Karakeep / Hoarder | Obsidian Web Clipper | NotebookLM |
| --- | :---: | :---: | :---: | :---: |
| 单文件 SQLite、无需 Docker | ✅ | ❌ | 仅文件 | 纯云端 |
| 原视频/原图 SHA-256 永久本地留存 | ✅ | 部分支持 | 需手工 | ❌ |
| 离线 ASR + 关键帧 OCR + 本地视觉理解 | ✅ (`[media]`) | ❌ | ❌ | 纯云端 |
| 笔记 `[MM:SS]` 点击直达本地视频进度 | ✅ | ❌ | ❌ | ❌ |
| FTS5 BM25 + 本地 float16 向量混合检索 | ✅ | 可选 | 依赖插件 | 纯云端 |
| 只读 MCP + `ai` / `personal` / `local_only` 三级隔离 | ✅ | 有限 | 依赖插件 | ❌ |
| 冷静技术雷达（GitHub/HN 局限与劝退提醒） | ✅ | ❌ | ❌ | ❌ |

---

## 核心特性

- **低摩擦收录与原件保护**：
  - Web 内置「快速收录」弹窗，支持网页、GitHub 仓库与随手笔记。
  - 支持上传本机图片/视频/音频，原件按 SHA-256 去重永久保存在 `data/media/objects/`。
  - 可选开启 **Telegram 私人频道同步**（`pip install -e ".[telegram]"`），手机端转发即可自动归档。
- **结构化 Markdown 笔记与视频时间轴联动**：
  - 生成标准 YAML Frontmatter + Markdown 笔记写入 SQLite，并单向镜像导出至 `data/notes/*.md`。
  - 在详情页点击笔记中任意 `▶ MM:SS` 芯片，直接跳转并播放对应本地视频片段。
- **显式多通道 LLM 路由（绝不静默上传）**：
  - `openai-compatible`：通吃 OpenAI、OpenRouter、硅基流动、LM Studio、Ollama `/v1` 等任意 Chat Completions 接口。
  - `deepseek-official`：直连 DeepSeek 官方 API，可选工作日高峰/空闲半价调度与月度预算护栏。
  - `opencode-go`：可选复用本机 OpenCode Go 订阅。
  - 标记为 `privacy='local_only'` 的条目**绝不外发云端**，按需回退本地 Ollama。
- **零外部依赖的本地混合语义检索**：
  - 对摘要、Markdown 章节、原文正文、带时间戳转写和画面描述做细粒度分段。
  - SQLite FTS5 BM25 + 可选本地 `qwen3-embedding:0.6b` float16 向量 RRF 融合；Ollama 离线时自动平滑降级为全文检索。
- **拾藏雷达（冷静发现收件箱）**：
  - 定期抓取 GitHub 与 Hacker News 公开候选到独立 `scout_items` 表，绝不污染主知识库。
  - 强调真实门槛与局限性；按量付费通道默认不自动调云端，需显式设置 `scout_allow_cloud: true`。
- **加固的 3 工具只读 MCP 服务**：
  - 提供 `search_shicang`、`read_shicang`、`browse_shicang`，声明只读与不可信外部数据提醒（防御 Prompt Injection）。
  - 默认仅返回 `ai_visible=True` 的可复用条目；`local_only` 条目即使传入 `include_personal=True` 也严格禁止读取。

![拾藏详情页 Demo 界面](docs/assets/demo-detail.png)
![拾藏雷达 Demo 界面](docs/assets/demo-discover.png)

---

## 配置与启动

复制 [`examples/local.example.json`](examples/local.example.json) 到 `config/local.json`（已被 `.gitignore` 忽略），按需修改。环境变量说明见 [`.env.example`](.env.example)。

> **隐私提示**：拾藏绝不会通过自动探测系统里的 `OPENAI_API_KEY` 悄悄上传收藏。请显式设置 `llm_provider`（或 `SHICANG_LLM_PROVIDER`）。

### 示例：接入任意 OpenAI 兼容 API

```json
{
  "llm_provider": "openai-compatible",
  "llm_base_url": "https://api.openai.com/v1",
  "llm_model": "gpt-4o-mini",
  "v5_cloud_enabled": true,
  "scout_allow_cloud": false,
  "v5_local_only_keywords": ["私密", "日记", "账单", "合同"]
}
```

配置密钥并启动：

```powershell
# PowerShell
$env:SHICANG_LLM_API_KEY="sk-your-key"
shicang serve
```

浏览器访问 `http://127.0.0.1:8765`。

### 可选依赖组

| 扩展组 | 安装命令 | 包含能力 |
| --- | --- | --- |
| Telegram 同步 | `pip install -e ".[telegram]"` | `Telethon`、`python-telegram-bot`、SOCKS 代理支持 |
| 本地媒体解析 | `pip install -e ".[media]"` | `faster-whisper`、`rapidocr`、`onnxruntime`、`yt-dlp`、`av`、`playwright` |
| 开发工具 | `pip install -e ".[dev]"` | `ruff` |

如需开启本地视觉理解或向量检索，可运行：

```bash
python scripts/setup-ai.py qwen3-embedding:0.6b
```

---

## 接入 AI 客户端（MCP）

通过 `shicang mcp` 或 `python -m collectkb.mcp_server` 启动只读 stdio MCP 服务。若数据库不在默认 `data/` 目录，请同时传入 `SHICANG_DATA_DIR`。

### Claude Desktop / Cursor

```json
{
  "mcpServers": {
    "shicang": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "collectkb.mcp_server"],
      "env": {
        "SHICANG_DATA_DIR": "/path/to/shicang/data"
      }
    }
  }
}
```

*（Windows 请填写 `C:/path/to/.venv/Scripts/python.exe`。）*

### Claude Code / Codex CLI

```bash
claude mcp add shicang -- /path/to/.venv/bin/python -m collectkb.mcp_server
codex mcp add shicang -- /path/to/.venv/bin/python -m collectkb.mcp_server
```

---

## 常用命令

```bash
shicang demo                         # 在 :8766 启动完全隔离的离线 Demo
shicang serve                        # 在 :8765 启动 Web 与后台服务
shicang add "https://example.com"    # 直接归档网页或 GitHub 仓库
shicang search "SQLite 混合检索"     # 混合语义 + 全文检索
shicang compile --limit 20           # 编译整理一批待处理收藏
shicang embed --missing              # 补齐缺失的本地向量索引
shicang scout --no-llm               # 本地运行 GitHub + HN 雷达巡检
shicang status                       # 查看归档、索引与模型用量状态
shicang backup-media                 # 备份数据库与原媒体（含校验清单）
shicang mcp                          # 启动只读 stdio MCP 服务
```

---

## 文档与协议

- [架构说明](docs/ARCHITECTURE.md)
- [安全策略与凭证边界](SECURITY.md)
- [贡献指南](CONTRIBUTING.md)
- [更新日志](CHANGELOG.md)
- 开源协议：[MIT](LICENSE)
