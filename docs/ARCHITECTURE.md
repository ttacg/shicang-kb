# Shicang Architecture

Shicang (拾藏) is a local-first personal multimedia knowledge base built on a single SQLite database with zero mandatory Docker services.

## Four-Layer Data Flow

```mermaid
flowchart TD
    A["Sources\nWeb / GitHub / Notes / Local Media / Optional Telegram"] --> B["Capture & Asset Archive\nentries · media_files (SHA-256) · evidence"]
    B --> C["Local Media Pipeline (Optional)\nfaster-whisper ASR · FFmpeg Keyframes · RapidOCR · Ollama Vision"]
    C --> D["Knowledge Compiler\nOpenAI-Compatible / DeepSeek / OpenCode Go / Local Ollama"]
    D --> E["Single-Source SQLite + Mirror\nnotes table · data/notes/*.md (one-way export)"]
    E --> F["Hybrid Search Index\nSQLite FTS5 BM25 + float16 NumPy Embeddings (RRF)"]
    F --> G["Web UI\n127.0.0.1:8765 (Library / Detail / Discover / Status)"]
    F --> H["Read-Only MCP Server\nsearch_shicang · read_shicang · browse_shicang"]
```

## Key Design Decisions

1. **Single-file SQLite fact source**: Raw entries, media metadata, ASR/OCR evidence, compiled Markdown notes, search chunks, and LLM usage logs live in one SQLite database (`data/knowledge.sqlite3`), making backups and read-only MCP mounts straightforward.
2. **Original assets preserved**: Uploaded and captured images, audio, and videos are deduplicated by SHA-256 under `data/media/objects/` with no automatic deletion of archived originals.
3. **Explicit LLM routing & graceful local fallback**: Cloud compilation requires explicit provider configuration (`openai-compatible`, `deepseek-official`, or `opencode-go`). Items marked `privacy='local_only'` are never sent to cloud APIs and fall back to local Ollama when available.
4. **Hybrid search without external vector DBs**: Notes, raw bodies, timestamped transcripts, and visual observations are chunked into `search_chunks` with FTS5 BM25 and optional local float16 embeddings (`qwen3-embedding:0.6b`), fused with Reciprocal Rank Fusion (RRF). When Ollama is unavailable, search gracefully degrades to FTS5.
5. **Isolated discovery inbox (Scout)**: Public GitHub and Hacker News candidates are stored separately in `scout_items` and never enter the main knowledge base unless explicitly saved by the user.
6. **Hardened read-only MCP**: Only three read-only tools are exposed with explicit untrusted-data notices and three visibility scopes (`ai`, `personal`, and strictly excluded `local_only`).

## Privacy & Security Boundaries

- Web server listens strictly on loopback (`127.0.0.1`), with CSRF protection on mutations and a strict CSP.
- Remote `openai-compatible` endpoints must use HTTPS (loopback HTTP allowed for local gateways) and cannot embed credentials in the URL.
- Web/GitHub capture defends against SSRF (including redirects), disallowed MIME types, and oversized responses.
- See [SECURITY.md](../SECURITY.md) for credential storage details on Windows, macOS, and Linux.
