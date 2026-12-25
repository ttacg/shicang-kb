# Changelog

## v1.0.0 (2026-12-25)

Initial public open-source release of Shicang (拾藏).

### Highlights

- **Local-first personal multimedia archive**: Capture web pages, GitHub repositories, personal notes, local media uploads, and optional Telegram personal channel sync with SHA-256 deduplicated original asset retention.
- **Offline media pipeline**: Optional local `faster-whisper` transcription, FFmpeg keyframe extraction, CPU RapidOCR, and on-demand local Ollama vision understanding.
- **Structured Markdown notes**: Single-pass compilation into YAML Frontmatter + Markdown notes stored in SQLite and one-way mirrored to `data/notes/*.md`, with interactive `[MM:SS]` video timestamp seeking.
- **Explicit multi-provider LLM routing**: Added `openai-compatible` provider support alongside `deepseek-official` and `opencode-go`, with strict HTTPS enforcement, isolated credential handling, and no silent auto-upload.
- **Hybrid semantic search**: Zero-Docker SQLite FTS5 BM25 + optional local float16 NumPy embeddings fused with RRF, gracefully degrading to FTS5 when Ollama is offline.
- **Hardened 3-tool read-only MCP**: `search_shicang`, `read_shicang`, and `browse_shicang` with `ai` / `personal` / `local_only` privacy scopes and prompt-injection notices.
- **Calm Scout discovery inbox**: Physically isolated GitHub + Hacker News discovery cards with explicit trade-off/caveat summaries; paid cloud providers require `scout_allow_cloud: true`.
- **Isolated offline demo**: `shicang demo` launches a self-contained sample workspace on port `8766` without touching real data or requiring API keys.
- **Cross-platform & CI**: macOS/Linux credential storage fallback, optional `[telegram]` / `[media]` extras, MIT license, security policy, bilingual READMEs, and GitHub Actions CI across Linux, Windows, and macOS.
