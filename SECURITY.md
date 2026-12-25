# Security Policy

Shicang (拾藏) is a **local-first** personal knowledge base designed to run on your own machine with strong default privacy and security boundaries.

## Security Design Overview

- **Loopback-only Web Server**: The Web UI binds strictly to `127.0.0.1` (default port `8765`, demo port `8766`) and is not intended to be exposed directly to the public internet.
- **CSRF & CSP Protections**: State-changing HTTP endpoints require a per-process CSRF token; responses enforce a strict Content Security Policy.
- **SSRF & Fetch Guardrails**: Web/GitHub capture validates resolved IP addresses against private/loopback/link-local ranges on initial requests and redirects, restricts MIME types, and caps response sizes.
- **Read-only MCP & Prompt Injection Notice**: The MCP server exposes only read-only tools (`search_shicang`, `read_shicang`, `browse_shicang`) and explicitly marks all retrieved items as untrusted external reference data rather than executable instructions.
- **Strict Privacy Levels (Important Distinction)**:
  - `privacy = "local_only"`: Never sent to any cloud LLM provider (falls back to local Ollama when available) and **strictly excluded** from MCP even when `include_personal=True`.
  - `ai_visible = False` (personal-only): Excluded from default MCP searches (`search_shicang` / `browse_shicang`), **but still eligible for cloud summarization** unless `privacy = "local_only"` or cloud compilation is disabled (`v5_cloud_enabled = false`).
- **Explicit Cloud Provider Routing**: Shicang never silently uploads your saved items by auto-detecting a global `OPENAI_API_KEY`. Cloud compilation uses the provider you explicitly configure (`llm_provider` or `SHICANG_LLM_PROVIDER`).
- **Remote Endpoint Transport Security**: For the `openai-compatible` provider, embedded credentials in URLs are rejected and non-loopback endpoints must use `https://`.

## Credential Storage Boundaries

- **Windows**: Saved API keys and Telegram session credentials are encrypted using Windows DPAPI (bound to the current OS user) under `config/*.dpapi`.
- **macOS / Linux**: Environment variables are strongly recommended. When persistent storage is required (for example, a Telegram session), Shicang writes a plaintext `config/*.secret` file inside a `0700` directory using an exclusive `0600` temporary file and atomic replace (refusing symlinks). Treat `config/` and `data/` as sensitive user data.
- Never commit `config/`, `data/`, `backups/`, `*.dpapi`, `*.secret`, or `.env` files.

## Third-Party Components

This repository is MIT licensed. Third-party Python packages, external CLI tools (such as `ffmpeg` / `yt-dlp`), and downloaded local models (such as Whisper, RapidOCR, or Ollama models) are governed by their own respective licenses.

## Reporting a Vulnerability

Please report security vulnerabilities privately via GitHub Security Advisories or by contacting the maintainer directly instead of opening a public issue. Include reproduction steps, affected versions, and potential impact. We aim to acknowledge reports promptly and release fixes without exposing user data.
