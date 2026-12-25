# Contributing to Shicang

Thank you for your interest in improving Shicang!

## Local Development Setup

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -e ".[telegram,dev]"
```

Run the isolated demo to explore the UI without any API key:

```bash
shicang demo
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

Before submitting a pull request:

1. Keep changes focused and small.
2. Add or update unit tests for behavioral changes.
3. Never commit personal data, API keys, `.env` files, `config/`, `data/`, or real channel/message IDs.
4. Respect privacy boundaries: `local_only` items must never leave the local machine or appear in MCP responses.
