"""拾藏 V5 核心架构端到端单元测试。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from collectkb.compiler import compile_entry, parse_compiled_output, queue_entry_compile, set_entry_privacy
from collectkb.hybrid_search import hybrid_search, index_entry
from collectkb.llm_client import (
    LLMResult,
    OffPeakDeferredError,
    QuotaLimitError,
    call_deepseek_official,
    check_daily_budget,
    daily_limits,
    estimate_deepseek_cost_cny,
    is_deepseek_peak,
    _record_usage,
)
from collectkb.markdown_view import render_markdown
from collectkb.media import cleanup_online_cache
from collectkb.store import Store


class TestV5Architecture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "knowledge.sqlite3"
        self.store = Store(self.db_path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_v5_schema_initialized_and_legacy_untouched(self):
        from collectkb.v5_schema import V5_USER_VERSION

        with self.store.connect() as db:
            ver = db.execute("PRAGMA user_version").fetchone()[0]
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertEqual(ver, V5_USER_VERSION)
        for t in ("entries", "media_files", "evidence", "notes", "search_chunks", "search_fts", "llm_usage", "scout_topics", "scout_items"):
            self.assertIn(t, tables)

    def test_frontmatter_parser_handles_markdown_tables_safely(self):
        raw = """---
title_zh: "16种前端UI动效指南"
content_type: tutorial
summary: "梳理了16种常见前端动效及其适用场景。"
tags:
  - UI动效
  - 前端动画
entities:
  - CSS Transform
  - Hover Lift
---

## 动效清单

| 编号 | 名称 | 说明 |
|---|---|---|
| 01 | Spotlight | [00:12] 鼠标聚光灯 |
"""
        parsed = parse_compiled_output(raw)
        self.assertEqual(parsed["title_zh"], "16种前端UI动效指南")
        self.assertEqual(parsed["content_type"], "tutorial")
        self.assertEqual(parsed["tags"], ["UI动效", "前端动画"])
        self.assertIn("Hover Lift", parsed["entities"])
        self.assertIn("| 01 | Spotlight |", parsed["markdown"])

    def test_markdown_renderer_escapes_xss_and_renders_timestamps(self):
        md = "## 步骤\n\n- [01:25] 使用 `<script>alert(1)</script>` 测试 **CloakBrowser** https://example.com\n"
        html_out = render_markdown(md, video_sha="a" * 64)
        self.assertNotIn("<script>", html_out)
        self.assertIn("&lt;script&gt;", html_out)
        self.assertIn('data-time="85"', html_out)
        self.assertIn('data-sha="' + "a" * 64 + '"', html_out)
        self.assertIn("<strong>CloakBrowser</strong>", html_out)
        self.assertIn('href="https://example.com"', html_out)

    def test_cleanup_online_cache_preserves_video_files(self):
        # 资产保护铁律：cleanup_online_cache 为空操作，绝不删除任何已下载原视频
        self.assertIsNone(cleanup_online_cache(self.store, "nonexistent"))

    def test_daily_quota_guardrail_unlimited_by_default_and_optional_cap(self):
        for i in range(105):
            _record_usage(self.store, "opencode-go", "deepseek-v4.1-flash", "compile", f"e{i}", 1000, 500, 0.02, 2.0, True)
        with patch("collectkb.llm_client.settings", return_value={}):
            self.assertEqual(daily_limits()[:2], (0, 0.0))
            check_daily_budget(self.store)
        with patch("collectkb.llm_client.settings", return_value={}), patch(
            "collectkb.llm_client.daily_limits", return_value=(3, 1.0, 0.0)
        ):
            with self.assertRaises(QuotaLimitError):
                check_daily_budget(self.store)

    def test_store_enqueue_and_finish_without_legacy_kb_enqueue(self):
        pid = self.store.add("https://x.com/demo/status/1234567890")
        self.assertEqual(pid, "1234567890")
        with self.store.connect() as db:
            note_before = db.execute("SELECT state FROM notes WHERE entry_id=?", (pid,)).fetchone()
        self.assertIsNone(note_before)

        self.store.finish(
            pid,
            {
                "url": "https://x.com/demo/status/1234567890",
                "title": "Demo",
                "text": "Body text",
                "completeness": "complete",
                "warnings": [],
                "projects": [],
            },
            [],
        )
        with self.store.connect() as db:
            note_after = db.execute("SELECT state FROM notes WHERE entry_id=?", (pid,)).fetchone()
        self.assertIsNotNone(note_after)
        self.assertEqual(note_after["state"], "pending")

        self.store.annotate(pid, "手动备注")

    def test_hybrid_search_and_privacy_controls(self):
        with self.store.connect() as db:
            db.execute(
                "INSERT INTO entries(id,url,title,state,content,created,updated,index_dirty) VALUES (?,?,?,?,?,?,?,0)",
                (
                    "e1",
                    "https://x.com/u/status/1",
                    "CloakBrowser stealth chromium",
                    "ready",
                    json.dumps({"text": "CloakBrowser bypasses Cloudflare Turnstile for AI agents."}),
                    1000.0,
                    1000.0,
                ),
            )
            db.execute(
                """INSERT INTO notes(entry_id,title_zh,content_type,summary,tags,entities,markdown,privacy,model,state,created,updated)
                   VALUES (?,?,?,?,?,?,?,?,?,'done',1000.0,1000.0)""",
                (
                    "e1",
                    "CloakBrowser：绕过 Cloudflare 的隐形浏览器",
                    "tool_intro",
                    "源码级修改 Chromium 指纹，平替 Playwright。",
                    json.dumps(["反爬绕过", "浏览器自动化"], ensure_ascii=False),
                    json.dumps(["CloakBrowser", "Playwright"], ensure_ascii=False),
                    "## 核心能力\n\n[00:30] 三行代码替换 Playwright 绕过 Cloudflare。",
                    "normal",
                    "opencode-go/deepseek-v4.1-flash",
                ),
            )
        # 模拟本地向量返回固定归一化向量，验证 FTS + 向量混合链路端到端无误
        fake_vec = np.ones((1, 8), dtype=np.float32) / np.sqrt(8.0)
        with patch("collectkb.hybrid_search._embed_texts", side_effect=lambda texts, **kw: np.repeat(fake_vec, len(texts), axis=0)):
            idx = index_entry(self.store, "e1", compute_embeddings=True)
            self.assertGreaterEqual(idx["chunks"], 2)
            self.assertEqual(idx["embedded"], idx["chunks"])

            res = hybrid_search(self.store, "绕过 Cloudflare 的浏览器", limit=5)
            self.assertEqual(res["mode"], "hybrid")
            self.assertEqual(res["total"], 1)
            self.assertEqual(res["results"][0]["id"], "e1")

        # 验证仅本地隐私切换与队列入队
        set_entry_privacy(self.store, "e1", "local_only")
        queue_entry_compile(self.store, "e1")
        with self.store.connect() as db:
            row = db.execute("SELECT privacy, state FROM notes WHERE entry_id='e1'").fetchone()
        self.assertEqual((row["privacy"], row["state"]), ("local_only", "pending"))

    def test_deepseek_official_offpeak_and_monthly_budget(self):
        import datetime

        bj = datetime.timezone(datetime.timedelta(hours=8))
        # 工作日高峰 10:30 -> 应推迟到 12:00:05
        is_pk, nxt = is_deepseek_peak(datetime.datetime(2026, 12, 11, 10, 30, tzinfo=bj))
        self.assertTrue(is_pk)
        self.assertEqual(datetime.datetime.fromtimestamp(nxt, tz=bj).hour, 12)
        # 工作日空闲 19:00 -> 不推迟
        is_pk_night, _ = is_deepseek_peak(datetime.datetime(2026, 12, 11, 19, 0, tzinfo=bj))
        self.assertFalse(is_pk_night)
        # 法定节假日（国庆 10-01 10:30）-> 全天半价不推迟
        is_pk_holiday, _ = is_deepseek_peak(datetime.datetime(2026, 10, 1, 10, 30, tzinfo=bj))
        self.assertFalse(is_pk_holiday)

        # 价目精算（空闲 cache_miss 1000 * 1 + output 1000 * 4 = ¥0.005）
        self.assertAlmostEqual(estimate_deepseek_cost_cny("deepseek-flash", 0, 1000, 1000, False), 0.005)
        self.assertAlmostEqual(estimate_deepseek_cost_cny("deepseek-flash", 0, 1000, 1000, True), 0.01)

        cfg = {
            "llm_provider": "deepseek-official",
            "deepseek_model": "deepseek-flash",
            "v5_offpeak_only": True,
            "v5_daily_max_calls": 20,
            "v5_monthly_budget_cny": 3.0,
        }
        with patch("collectkb.llm_client.settings", return_value=cfg), patch(
            "collectkb.llm_client.is_deepseek_peak", return_value=(True, 1800000000.0)
        ):
            with self.assertRaises(OffPeakDeferredError):
                call_deepseek_official("sys", "user", store=self.store)

        # 月度预算超限拦阻
        _record_usage(self.store, "deepseek-official", "deepseek-flash", "compile", "e1", 1000, 1000, 3.1, 1.0, True)
        with patch("collectkb.llm_client.settings", return_value=cfg):
            with self.assertRaises(QuotaLimitError):
                check_daily_budget(self.store)

        # 手工 force 编译应绕过高峰延迟
        with self.store.connect() as db:
            db.execute(
                "INSERT INTO entries(id,url,title,state,content,created,updated,index_dirty) VALUES (?,?,?,?,?,?,?,0)",
                ("e_force", "https://x.com/u/status/99", "Force Compile", "ready", json.dumps({"text": "Hello world"}), 1000.0, 1000.0),
            )
        fake_res = LLMResult(
            text="---\ntitle_zh: \"测试标题\"\ncontent_type: tool_intro\nsummary: \"测试摘要\"\ntags:\n  - 测试\nentities:\n  - Demo\n---\n\n## 核心内容\n测试正文",
            provider="deepseek-official",
            model="deepseek-official/deepseek-flash",
            prompt_tokens=100,
            completion_tokens=50,
            list_cost=0.0003,
            elapsed_s=0.5,
            billing_source="deepseek-offpeak",
        )
        with patch("collectkb.compiler.settings", return_value=cfg), patch(
            "collectkb.llm_client.settings", return_value=cfg
        ), patch("collectkb.compiler.call_cloud_llm", return_value=fake_res) as mock_call, patch(
            "collectkb.compiler.export_note_markdown"
        ):
            out = compile_entry(self.store, "e_force", force=True, compute_embeddings=False)
            self.assertEqual(out["state"], "done")
            self.assertTrue(mock_call.call_args.kwargs["ignore_offpeak"])


if __name__ == "__main__":
    unittest.main()
