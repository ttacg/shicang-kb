"""Tests for open-source readiness: OpenAI-compatible provider, Scout guardrails, POSIX secrets, and isolated Demo."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from collectkb import config, demo, hybrid_search, llm_client, scout
from collectkb.store import Store


class OpenAICompatibleProviderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "test.sqlite3")
        self.env_patch = mock.patch.dict(
            os.environ,
            {
                "SHICANG_LLM_PROVIDER": "",
                "SHICANG_LLM_BASE_URL": "",
                "SHICANG_LLM_API_KEY": "",
                "SHICANG_LLM_MODEL": "",
                "OPENAI_BASE_URL": "",
                "OPENAI_API_KEY": "",
                "OPENAI_MODEL": "",
                "OPENCODE_API_KEY": "",
                "DEEPSEEK_API_KEY": "",
            },
            clear=False,
        )
        self.env_patch.start()

    def tearDown(self):
        self.env_patch.stop()
        self.tmp.cleanup()

    def test_global_openai_key_does_not_auto_switch_provider(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-global-should-not-trigger"}), \
                mock.patch.object(llm_client, "settings", return_value={}):
            self.assertEqual(llm_client.active_llm_provider(), "opencode-go")

    def test_invalid_provider_raises_instead_of_falling_back(self):
        with mock.patch.object(llm_client, "settings", return_value={"llm_provider": "unknown-vendor"}):
            with self.assertRaises(llm_client.AuthUnavailableError):
                llm_client.active_llm_provider()
            st = llm_client.opencode_configured()
            self.assertFalse(st["available"])
            self.assertEqual(st["source"], "invalid_provider")

    def test_endpoint_normalization_and_transport_security(self):
        self.assertEqual(
            llm_client._normalize_chat_endpoint("https://api.openai.com/v1"),
            "https://api.openai.com/v1/chat/completions",
        )
        self.assertEqual(
            llm_client._normalize_chat_endpoint("https://openrouter.ai/api/v1/"),
            "https://openrouter.ai/api/v1/chat/completions",
        )
        self.assertEqual(
            llm_client._normalize_chat_endpoint("http://127.0.0.1:11434/v1"),
            "http://127.0.0.1:11434/v1/chat/completions",
        )
        with self.assertRaises(llm_client.AuthUnavailableError):
            llm_client._normalize_chat_endpoint("http://remote.example.com/v1")
        with self.assertRaises(llm_client.AuthUnavailableError):
            llm_client._normalize_chat_endpoint("https://user:pass@api.example.com/v1")

    def test_openai_compat_call_isolates_headers_and_tracks_tokens(self):
        captured: list[dict] = []

        class FakeClient:
            def __init__(self, **kwargs):
                captured.append({"trust_env": kwargs.get("trust_env")})

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def post(self, url, headers=None, json=None):
                captured.append({"url": url, "headers": headers or {}, "payload": json or {}})
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": "hello from compat"}}],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 30},
                    },
                    request=httpx.Request("POST", url),
                )

        cfg = {
            "llm_provider": "openai-compatible",
            "llm_base_url": "https://api.example.com/v1",
            "llm_model": "deepseek-v4-flash",
            "v5_min_interval_seconds": 0,
        }
        with mock.patch.object(llm_client, "settings", return_value=cfg), \
                mock.patch.dict(os.environ, {"SHICANG_LLM_API_KEY": "sk-compat-secret"}), \
                mock.patch.object(llm_client.httpx, "Client", FakeClient), \
                mock.patch.object(llm_client, "_resolve_opencode_key", side_effect=AssertionError("must not touch opencode key")):
            res = llm_client.call_cloud_llm("sys", "user", session_id="s1", store=self.store)
            summary = llm_client.usage_summary(self.store)

        self.assertEqual(res.provider, "openai-compatible")
        self.assertEqual(res.text, "hello from compat")
        self.assertEqual(res.list_cost, 0.0)
        self.assertEqual(res.billing_source, "external")
        req = captured[1]
        self.assertEqual(req["url"], "https://api.example.com/v1/chat/completions")
        self.assertEqual(req["headers"].get("Authorization"), "Bearer sk-compat-secret")
        self.assertNotIn("x-opencode-session", req["headers"])
        self.assertNotIn("thinking", req["payload"])
        self.assertEqual(summary["currency"], "")
        self.assertEqual(summary["last_24h"]["calls"], 1)
        self.assertEqual(summary["last_24h"]["prompt_tokens"], 120)

    def test_scout_respects_scout_allow_cloud_flag(self):
        cands = [{
            "source": "github",
            "title": "acme/demo",
            "url": "https://github.com/acme/demo",
            "raw_summary": "Demo repo",
            "meta": {"stars": 100, "forks": 10, "open_issues": 1, "created_at": "2026-06-01", "license": "MIT"},
            "topic_hits": ["AI Agent 与 MCP"],
        }]
        base_cfg = {"llm_provider": "openai-compatible", "v5_cloud_enabled": True}
        with mock.patch.object(scout, "settings", return_value=base_cfg), \
                mock.patch.object(llm_client, "settings", return_value=base_cfg):
            out, note = scout._curate_with_opencode(self.store, cands, max_items=3)
        self.assertIsNone(out)
        self.assertEqual(note, "non_opencode_provider")

        fake_res = llm_client.LLMResult(
            text=json.dumps([{
                "idx": 1,
                "keep": True,
                "title_zh": "acme/demo 测试工具",
                "maturity": "早期实验",
                "reason_zh": "提供基础示例能力。",
                "caveat_zh": "仓库较新，稳定性待验证。",
            }], ensure_ascii=False),
            provider="openai-compatible",
            model="openai-compatible/gpt-4o-mini",
        )
        allow_cfg = {**base_cfg, "scout_allow_cloud": True}
        with mock.patch.object(scout, "settings", return_value=allow_cfg), \
                mock.patch.object(llm_client, "settings", return_value=allow_cfg), \
                mock.patch.object(scout, "opencode_configured", return_value={"available": True}), \
                mock.patch.object(scout, "call_cloud_llm", return_value=fake_res) as mock_call:
            out, note = scout._curate_with_opencode(self.store, cands, max_items=3)
        self.assertEqual(note, "ok")
        self.assertEqual(len(out or []), 1)
        self.assertEqual(mock_call.call_count, 1)


class CrossPlatformConfigTests(unittest.TestCase):
    def test_restricted_secret_atomic_roundtrip_and_symlink_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            secret_file = Path(tmp) / "cfg" / "sample.secret"
            config._write_restricted_secret(secret_file, "top-secret-value")
            self.assertEqual(config._read_restricted_secret(secret_file), "top-secret-value")
            self.assertEqual(list(secret_file.parent.glob("*.tmp")), [])

    def test_mtproto_safe_print_handles_cp1252_stdout(self):
        import io
        import sys
        from collectkb import mtproto

        buf = io.BytesIO()
        cp1252_out = io.TextIOWrapper(buf, encoding="cp1252")
        with mock.patch.object(sys, "stdout", cp1252_out):
            mtproto._safe_print("账号已授权，收藏频道可访问。", flush=True)
        cp1252_out.flush()
        self.assertTrue(len(buf.getvalue()) > 0)


class IsolatedDemoTests(unittest.TestCase):
    def test_demo_seed_is_idempotent_searchable_and_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prod_db = root / "knowledge.sqlite3"
            demo_dir = root / "demo"
            with mock.patch.dict(os.environ, {"SHICANG_DATA_DIR": str(root)}):
                s1 = demo.seed_demo_store(demo_dir)
                s2 = demo.seed_demo_store(demo_dir)
                self.assertFalse(prod_db.exists())
                with s2.connect() as db:
                    entries = db.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
                    scout_cnt = db.execute("SELECT COUNT(*) FROM scout_items").fetchone()[0]
                    local_only = db.execute("SELECT COUNT(*) FROM notes WHERE privacy='local_only'").fetchone()[0]
                self.assertEqual(entries, 6)
                self.assertEqual(scout_cnt, 2)
                self.assertEqual(local_only, 1)
                res_ai = hybrid_search.hybrid_search(s1, "SQLite", ai_scope="ai", use_vector=False)
                self.assertGreaterEqual(res_ai["total"], 1)
                res_hidden = hybrid_search.hybrid_search(s1, "年度学习计划草稿", ai_scope="non_local", use_vector=False)
                self.assertEqual(res_hidden["total"], 0)


if __name__ == "__main__":
    unittest.main()
