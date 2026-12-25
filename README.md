<div align="center">

# Shicang (拾藏)

**Local-first personal multimedia knowledge base with hybrid search, timestamped Markdown notes, and a hardened read-only MCP server.**

[English](README.md) · [简体中文](README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-2d5e45.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![CI](https://github.com/ttacg/shicang-kb/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

</div>

Shicang saves web pages, GitHub repositories, personal notes, local media, and optional Telegram channel forwards into **one SQLite database** with SHA-256 deduplicated original asset storage. It turns messy saves into clean Chinese/English Markdown notes, indexes them with **local FTS5 + float16 vector hybrid search**, and exposes them safely to AI agents via a **3-tool read-only MCP server**.

![Shicang Library Demo](docs/assets/demo-library.png)

---

## Quick Start (30-Second Offline Demo)

Try the UI with curated fictional samples—**no API key, no Ollama, no Telegram required**:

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

Open `http://127.0.0.1:8766`. Demo data is isolated under `data/demo/` and never touches your real library.

---

## Why Shicang?

| Capability | Shicang (拾藏) | Karakeep / Hoarder | Obsidian Web Clipper | NotebookLM |
| --- | :---: | :---: | :---: | :---: |
| Single-file SQLite, zero Docker required | Yes | No | Files only | Cloud only |
| Original video/image archive (SHA-256 dedup) | Yes | Partial | Manual | No |
| Offline ASR + Keyframe OCR + Vision pipeline | Yes (`[media]`) | No | No | Cloud only |
| Interactive `[MM:SS]` video-to-note seeking | Yes | No | No | No |
| Hybrid BM25 + local float16 vector search | Yes | Optional | Plugin | Cloud only |
| Read-only MCP with `ai` / `personal` / `local_only` scopes | Yes | Limited | Plugin | No |
| Calm discovery inbox (GitHub & HN caveats) | Yes | No | No | No |

---

## Core Features

- **Zero-friction capture**:
  - Built-in **Quick Capture** modal for web articles, GitHub repos, and quick Markdown notes.
  - Local file upload (images, video, audio) with permanent SHA-256 deduplicated retention under `data/media/objects/`.
  - Optional **Telegram personal channel sync** (`pip install -e ".[telegram]"`) so you can forward posts/videos from your phone.
- **Structured Markdown notes with video seeking**:
  - Compiles saved items into clean YAML Frontmatter + Markdown notes stored in SQLite and one-way mirrored to `data/notes/*.md`.
  - Click any `▶ MM:SS` chip in a note to jump straight to that moment in the archived local video.
- **Explicit multi-provider LLM routing (no silent uploads)**:
  - `openai-compatible` — OpenAI, OpenRouter, SiliconFlow, LM Studio, Ollama `/v1`, or any Chat Completions gateway.
  - `deepseek-official` — Direct DeepSeek API with optional off-peak budget guardrails.
  - `opencode-go` — Optional local OpenCode Go subscription routing.
  - `local_only` privacy mode never calls cloud APIs and falls back to local Ollama when installed.
- **Hybrid semantic search (zero external vector DB)**:
  - Fine-grained chunks across summaries, Markdown headings, raw text, timestamped transcripts, and visual descriptions.
  - SQLite FTS5 BM25 + optional local `qwen3-embedding:0.6b` float16 embeddings fused via RRF. Gracefully falls back to FTS5 when Ollama is offline.
- **Shicang Scout (calm discovery inbox)**:
  - Fetches recent GitHub repos and Hacker News posts into an isolated `scout_items` inbox.
  - Highlights real limitations and trade-offs instead of hype; paid cloud providers require explicit `scout_allow_cloud: true`.
- **Hardened 3-tool read-only MCP server**:
  - `search_shicang`, `read_shicang`, `browse_shicang` with `readOnlyHint=True` and explicit untrusted-data notices to mitigate prompt injection.
  - Default searches expose only `ai_visible=True` items; `local_only` items are strictly excluded even when `include_personal=True`.

![Shicang Detail Demo](docs/assets/demo-detail.png)
![Shicang Scout Demo](docs/assets/demo-discover.png)

---

## Configuration

Copy [`examples/local.example.json`](examples/local.example.json) to `config/local.json` (git-ignored) and adjust what you need. See [`.env.example`](.env.example) for environment variables.

> **Privacy note**: Shicang never auto-detects a global `OPENAI_API_KEY` to upload your saves silently. Set `llm_provider` (or `SHICANG_LLM_PROVIDER`) explicitly.

### Example: OpenAI-Compatible Provider

```json
{
  "llm_provider": "openai-compatible",
  "llm_base_url": "https://api.openai.com/v1",
  "llm_model": "gpt-4o-mini",
  "v5_cloud_enabled": true,
  "scout_allow_cloud": false,
  "v5_local_only_keywords": ["private", "diary", "invoice"]
}
```

Set the API key via environment variable:

```bash
export SHICANG_LLM_API_KEY="sk-your-key"
shicang serve
```

Then visit `http://127.0.0.1:8765`.

### Optional Extras

| Extra | Command | What it adds |
| --- | --- | --- |
| Telegram sync | `pip install -e ".[telegram]"` | `Telethon`, `python-telegram-bot`, SOCKS proxy support |
| Local media AI | `pip install -e ".[media]"` | `faster-whisper`, `rapidocr`, `onnxruntime`, `yt-dlp`, `av`, `playwright` |
| Development | `pip install -e ".[dev]"` | `ruff` |

To prepare local Ollama models for optional vision/embeddings:

```bash
python scripts/setup-ai.py qwen3-embedding:0.6b
```

---

## MCP Integration

Start the read-only stdio MCP server with `shicang mcp` (or `python -m collectkb.mcp_server`). Set `SHICANG_DATA_DIR` if your database lives outside the default `data/` folder.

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

*(On Windows, use `C:/path/to/.venv/Scripts/python.exe`.)*

### Claude Code

```bash
claude mcp add shicang -- /path/to/.venv/bin/python -m collectkb.mcp_server
```

### Codex CLI

```bash
codex mcp add shicang -- /path/to/.venv/bin/python -m collectkb.mcp_server
```

---

## Common CLI Commands

```bash
shicang demo                         # Launch isolated offline demo on :8766
shicang serve                        # Start Web UI + workers on :8765
shicang add "https://example.com"    # Archive a public URL or GitHub repo
shicang search "SQLite hybrid"       # Hybrid semantic + BM25 search
shicang compile --limit 20           # Compile pending notes with configured LLM
shicang embed --missing              # Backfill missing local vector embeddings
shicang scout --no-llm               # Run GitHub + HN discovery locally
shicang status                       # Inspect archive, index, and LLM usage
shicang backup-media                 # Backup SQLite DB + original media with checksums
shicang mcp                          # Start read-only stdio MCP server
```

---

## Security & Architecture

- [Architecture Overview](docs/ARCHITECTURE.md)
- [Security Policy & Credential Boundaries](SECURITY.md)
- [Contributing Guide](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## License

[MIT](LICENSE)
