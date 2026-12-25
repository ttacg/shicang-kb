"""拾藏 V5 Web 端点、安全边界与 3 工具只读 MCP 端到端测试。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from collectkb import compiler, llm_client, mcp_server
from collectkb.hybrid_search import index_entry
from collectkb.store import Store
from collectkb.v5_schema import V5_USER_VERSION, has_ai_visible_column
from collectkb.web import create_app


class TestV5WebAndMCP(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.enterContext(patch("collectkb.web.data_dir", return_value=Path(self.tmp.name)))
        self.enterContext(patch("tempfile.tempdir", self.tmp.name))
        self.enterContext(patch("collectkb.worker.health", return_value={"ollama_models": []}))
        self.db_path = Path(self.tmp.name) / "knowledge.sqlite3"
        self.store = Store(self.db_path)
        with self.store.connect() as db:
            db.execute(
                "INSERT INTO entries(id,url,title,state,content,created,updated,index_dirty) VALUES (?,?,?,?,?,?,?,0)",
                (
                    "e_demo",
                    "https://x.com/demo/status/1",
                    "Godot AI Plugin Demo",
                    "ready",
                    json.dumps({"text": "Godot AI connects Claude Code directly to the Godot 4 editor."}),
                    1700000000.0,
                    1700000000.0,
                ),
            )
            db.execute(
                """INSERT INTO notes(entry_id,title_zh,content_type,summary,tags,entities,markdown,privacy,model,state,created,updated)
                   VALUES (?,?,?,?,?,?,?,?,?,'done',1700000000.0,1700000000.0)""",
                (
                    "e_demo",
                    "Godot AI 插件：在 Godot 4 中直连 Agent",
                    "tool_intro",
                    "支持 46 个编辑器工具，让 AI Agent 直接操控场景与脚本。",
                    json.dumps(["Godot", "AI游戏开发"], ensure_ascii=False),
                    json.dumps(["Godot AI", "Claude Code"], ensure_ascii=False),
                    "## 使用步骤\n\n- [00:45] 在 Godot 插件页启用 Godot AI。\n",
                    "normal",
                    "opencode-go/deepseek-v4.1-flash",
                ),
            )
        index_entry(self.store, "e_demo", compute_embeddings=False)
        self.store.compact_legacy_data()
        self.app = create_app(self.store, background=False, collector=False)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.tmp.cleanup()

    def test_status_probe_cache(self):
        with patch("collectkb.worker.health", return_value={"ollama_models": []}) as health, \
                patch("collectkb.web.opencode_configured", return_value={"available": False}) as cloud, \
                patch("collectkb.web.time") as clock, patch("collectkb.llm_client.settings", return_value={}):
            clock.monotonic.return_value = 100
            self.assertEqual(self.client.get("/status").status_code, 200)
            self.assertEqual(self.client.get("/api/status").status_code, 200)
            self.assertEqual((health.call_count, cloud.call_count), (1, 1))
            # TTL（60 秒）内仍命中缓存
            clock.monotonic.return_value = 130
            self.assertEqual(self.client.get("/status").status_code, 200)
            self.assertEqual((health.call_count, cloud.call_count), (1, 1))
            # 超过 TTL 后同步模式下触发重新探测
            clock.monotonic.return_value = 161
            self.assertEqual(self.client.get("/status").status_code, 200)
            self.assertEqual((health.call_count, cloud.call_count), (2, 2))
            self.assertEqual(self.client.get("/status?refresh=true").status_code, 200)
            self.assertEqual((health.call_count, cloud.call_count), (3, 3))

    def test_status_probe_swr_nonblocking(self):
        import threading
        import time as real_time

        entered = threading.Event()
        release = threading.Event()
        call_count = 0

        def fake_health():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"ollama_models": ["old-model"]}
            entered.set()
            release.wait(timeout=5)
            return {"ollama_models": ["new-model"]}

        status_probes = self.app.state._status_probes
        with patch("collectkb.worker.health", side_effect=fake_health), \
                patch("collectkb.web.opencode_configured", return_value={"available": True}), \
                patch("collectkb.web.time") as clock, patch("collectkb.llm_client.settings", return_value={}):
            clock.monotonic.return_value = 100
            first = status_probes(refresh=False, async_stale=True)
            self.assertEqual(first["health"]["ollama_models"], ["old-model"])
            self.assertEqual(call_count, 1)

            # 过期后连续触发两次 SWR 请求：均应立即返回旧值且仅启动 1 次后台刷新
            clock.monotonic.return_value = 161
            t0 = real_time.perf_counter()
            stale1 = status_probes(refresh=False, async_stale=True)
            stale2 = status_probes(refresh=False, async_stale=True)
            elapsed = real_time.perf_counter() - t0
            self.assertLess(elapsed, 2.0)
            self.assertEqual(stale1["health"]["ollama_models"], ["old-model"])
            self.assertEqual(stale2["health"]["ollama_models"], ["old-model"])
            self.assertTrue(entered.wait(timeout=3))
            self.assertEqual(call_count, 2)

            # 放行慢探针并等待后台线程更新缓存
            release.set()
            for _ in range(50):
                cur = status_probes(refresh=False, async_stale=True)
                if cur["health"]["ollama_models"] == ["new-model"]:
                    break
                real_time.sleep(0.02)
            self.assertEqual(cur["health"]["ollama_models"], ["new-model"])
            self.assertEqual(call_count, 2)

    def test_web_pages_and_security(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Godot AI 插件", r.text)

        r_detail = self.client.get("/collection/e_demo")
        self.assertEqual(r_detail.status_code, 200)
        self.assertIn("00:45", r_detail.text)

        mirror = Path(self.tmp.name) / "notes"
        with patch("collectkb.compiler.data_dir", return_value=Path(self.tmp.name)):
            r_md = self.client.get("/collection/e_demo/export.md")
        self.assertEqual(r_md.status_code, 200)
        self.assertIn("Godot AI 插件", r_md.text)
        self.assertIn("content_type: tool_intro", r_md.text)
        self.assertFalse(mirror.exists())

        with patch("collectkb.llm_client.settings", return_value={}):
            r_status = self.client.get("/status")
        self.assertEqual(r_status.status_code, 200)
        self.assertIn("OpenCode Go", r_status.text)
        self.assertIn("次 / 近 24 小时", r_status.text)
        self.assertNotIn("/ 0 次/日", r_status.text)
        self.assertNotIn("上限 $0.00", r_status.text)

        ds_cfg = {
            "llm_provider": "deepseek-official",
            "deepseek_model": "deepseek-flash",
            "v5_offpeak_only": True,
            "v5_daily_max_calls": 20,
            "v5_monthly_budget_cny": 3.0,
        }
        with patch("collectkb.llm_client.settings", return_value=ds_cfg), patch.dict("os.environ", {"DEEPSEEK_API_KEY": "sk-test"}):
            r_ds = self.client.get("/status")
        self.assertEqual(r_ds.status_code, 200)
        self.assertIn("DeepSeek 官方用量", r_ds.text)
        self.assertIn("上限 ¥3.00", r_ds.text)

        oai_cfg = {
            "llm_provider": "openai-compatible",
            "llm_base_url": "https://api.example.com/v1",
            "llm_model": "gpt-4o-mini",
            "v5_daily_max_calls": 15,
        }
        with patch("collectkb.llm_client.settings", return_value=oai_cfg), patch.dict("os.environ", {"SHICANG_LLM_API_KEY": "sk-oai-test"}):
            r_oai = self.client.get("/status")
        self.assertEqual(r_oai.status_code, 200)
        self.assertIn("OpenAI 兼容 API 用量", r_oai.text)
        self.assertIn("费用由服务商计费", r_oai.text)
        self.assertNotIn("订阅 $0", r_oai.text)

        # 未带 CSRF token 的写请求必须被拒绝
        r_forbid = self.client.post("/api/collection/e_demo/privacy", json={"privacy": "local_only"})
        self.assertEqual(r_forbid.status_code, 403)

        # 带合法 CSRF token 成功更新仅本地隐私状态
        csrf = self.app.state.csrf
        r_ok = self.client.post(
            "/api/collection/e_demo/privacy",
            json={"privacy": "local_only"},
            headers={"X-CollectKB-Token": csrf},
        )
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.json()["privacy"], "local_only")

    def test_mcp_three_tools(self):
        with patch.object(mcp_server, "_open_store", return_value=self.store):
            res = mcp_server.search_shicang(query="Godot 编辑器 插件", limit=5)
            self.assertGreaterEqual(res["total"], 1)
            self.assertEqual(res["results"][0]["entry_id"], "e_demo")
            self.assertIn("notice", res)

            note_doc = mcp_server.read_shicang("e_demo", mode="note")
            self.assertEqual(note_doc["mode"], "note")
            self.assertIn("[00:45]", note_doc["markdown"])

            raw_doc = mcp_server.read_shicang("e_demo", mode="raw")
            self.assertEqual(raw_doc["mode"], "raw")
            self.assertIn("Godot 4 editor", raw_doc["text"])

            browsed = mcp_server.browse_shicang(limit=5)
            self.assertEqual(browsed["total"], 1)
            self.assertTrue(browsed["content_types"])
            self.assertEqual(browsed["scope"], "ai_only")

    def test_v10_to_v11_upgrade_and_backfill(self):
        v10_path = Path(self.tmp.name) / "legacy_v10.sqlite3"
        st = Store(v10_path)
        with st.connect() as db:
            for eid, ctype, priv in [
                ("n_tool", "tool_intro", "normal"),
                ("n_tut", "tutorial", "normal"),
                ("n_op", "opinion", "normal"),
                ("n_news", "news", "normal"),
                ("n_demo", "demo", "normal"),
                ("n_loc", "tool_intro", "local_only"),
            ]:
                db.execute(
                    "INSERT INTO entries(id,url,title,state,content,created,updated,index_dirty) VALUES (?,?,?,?,?,?,?,0)",
                    (eid, f"https://example.com/{eid}", eid, "ready", "{}", 1700000000.0, 1700000000.0),
                )
                db.execute(
                    """INSERT INTO notes(entry_id,title_zh,content_type,summary,tags,entities,markdown,privacy,state,created,updated)
                       VALUES (?,?,?,'摘要','[]','[]','正文',?,'done',1700000000.0,1700000000.0)""",
                    (eid, eid, ctype, priv),
                )
            # 模拟 V10 notes 表（无 ai_visible / ai_visible_manual 列）
            db.execute("DROP TABLE IF EXISTS scout_items")
            db.execute("DROP TABLE IF EXISTS scout_topics")
            db.execute("DROP INDEX IF EXISTS idx_notes_ai_visible")
            db.execute("ALTER TABLE notes DROP COLUMN ai_visible")
            db.execute("ALTER TABLE notes DROP COLUMN ai_visible_manual")
            db.execute("PRAGMA user_version=10")

        # 只读打开 V10 旧库必须成功且不抛异常
        ro = Store.open_read_only(v10_path)
        with ro.connect() as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 10)
            self.assertFalse(has_ai_visible_column(db))
        with patch.object(mcp_server, "_open_store", return_value=ro):
            old_browsed = mcp_server.browse_shicang(limit=10)
            # 旧库回退至少屏蔽 local_only
            ids = {x["entry_id"] for x in old_browsed["items"]}
            self.assertNotIn("n_loc", ids)
            self.assertIn("n_tool", ids)

        # 可写打开应幂等升级至 V11 并按类型完成一次性回填
        rw = Store(v10_path)
        with rw.connect() as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], V5_USER_VERSION)
            self.assertTrue(has_ai_visible_column(db))
            rows = {r[0]: int(r[1]) for r in db.execute("SELECT entry_id, ai_visible FROM notes")}
            self.assertEqual(rows["n_tool"], 1)
            self.assertEqual(rows["n_tut"], 1)
            self.assertEqual(rows["n_op"], 0)
            self.assertEqual(rows["n_news"], 0)
            self.assertEqual(rows["n_demo"], 0)
            self.assertEqual(rows["n_loc"], 0)
            # 若人工改回 1，再次打开/迁移不得覆盖
            db.execute("UPDATE notes SET ai_visible=1, ai_visible_manual=1 WHERE entry_id='n_op'")
        rw2 = Store(v10_path)
        with rw2.connect() as db:
            self.assertEqual(db.execute("SELECT ai_visible FROM notes WHERE entry_id='n_op'").fetchone()[0], 1)

    def test_mcp_ai_visible_filtering_and_manual_lock(self):
        # 1) 新增仅自己看（opinion）和仅本地隐私条目
        with self.store.connect() as db:
            for eid, title, ctype, priv, ai_vis in [
                ("e_human", "行业随笔：AI 的未来", "opinion", "normal", 0),
                ("e_local", "私密备忘录：个人账号流程", "tool_intro", "local_only", 0),
            ]:
                db.execute(
                    "INSERT INTO entries(id,url,title,state,content,created,updated,index_dirty) VALUES (?,?,?,?,?,?,?,0)",
                    (eid, f"https://example.com/{eid}", title, "ready", json.dumps({"text": f"{title} Godot 插件"}), 1700000100.0, 1700000100.0),
                )
                db.execute(
                    """INSERT INTO notes(entry_id,title_zh,content_type,summary,tags,entities,markdown,privacy,ai_visible,state,created,updated)
                       VALUES (?,?,?,?,?,?,?,?,?,'done',1700000100.0,1700000100.0)""",
                    (eid, title, ctype, f"{title} 摘要", "[]", "[]", f"## 正文\n{title} Godot 插件", priv, ai_vis),
                )
        index_entry(self.store, "e_human", compute_embeddings=False)
        index_entry(self.store, "e_local", compute_embeddings=False)

        with patch.object(mcp_server, "_open_store", return_value=self.store):
            res_default = mcp_server.search_shicang(query="Godot", limit=10)
            self.assertEqual(res_default["scope"], "ai_only")
            self.assertEqual({x["entry_id"] for x in res_default["results"]}, {"e_demo"})

            res_all = mcp_server.search_shicang(query="Godot", include_personal=True, limit=10)
            self.assertEqual(res_all["scope"], "all_non_local")
            all_ids = {x["entry_id"] for x in res_all["results"]}
            self.assertEqual(all_ids, {"e_demo", "e_human"})
            self.assertNotIn("e_local", all_ids)

            browsed_def = mcp_server.browse_shicang(limit=10)
            self.assertEqual({x["entry_id"] for x in browsed_def["items"]}, {"e_demo"})
            browsed_all = mcp_server.browse_shicang(include_personal=True, limit=10)
            self.assertEqual({x["entry_id"] for x in browsed_all["items"]}, {"e_demo", "e_human"})

            blocked = mcp_server.read_shicang("e_local", mode="note")
            self.assertTrue(blocked.get("restricted"))
            self.assertNotIn("markdown", blocked)

        # 2) Web API /api/collection/{pid}/ai-visible 与 /?ai=... 筛选
        csrf = self.app.state.csrf
        self.assertEqual(
            self.client.post("/api/collection/e_demo/ai-visible", json={"ai_visible": False}).status_code,
            403,
        )
        r_conflict = self.client.post(
            "/api/collection/e_local/ai-visible",
            json={"ai_visible": True},
            headers={"X-CollectKB-Token": csrf},
        )
        self.assertEqual(r_conflict.status_code, 400)

        r_lock = self.client.post(
            "/api/collection/e_demo/ai-visible",
            json={"ai_visible": False},
            headers={"X-CollectKB-Token": csrf},
        )
        self.assertEqual(r_lock.status_code, 200)
        self.assertFalse(r_lock.json()["ai_visible"])
        self.assertTrue(r_lock.json()["ai_visible_manual"])

        r_ai_page = self.client.get("/?ai=ai")
        self.assertEqual(r_ai_page.status_code, 200)
        self.assertNotIn("Godot AI 插件", r_ai_page.text)
        r_personal_page = self.client.get("/?ai=personal")
        self.assertEqual(r_personal_page.status_code, 200)
        self.assertIn("Godot AI 插件", r_personal_page.text)
        r_detail = self.client.get("/collection/e_demo")
        self.assertIn("开放给 AI 检索", r_detail.text)

        # 3) 强制重编译时模型输出 ai_visible: true，但不得覆盖人工锁定的 false
        fake_llm = llm_client.LLMResult(
            text=(
                "---\n"
                'title_zh: "Godot AI 插件"\n'
                "content_type: tool_intro\n"
                "ai_visible: true\n"
                "skip_card: false\n"
                'summary: "重新编译后的摘要"\n'
                "tags:\n  - Godot\n"
                "entities:\n  - Godot AI\n"
                "---\n\n## 正文\n新内容\n"
            ),
            provider="opencode-go",
            model="mock-model",
        )
        with patch("collectkb.compiler.call_cloud_llm", return_value=fake_llm), \
             patch("collectkb.compiler.data_dir", return_value=Path(self.tmp.name)):
            comp_res = compiler.compile_entry(self.store, "e_demo", force=True, compute_embeddings=False)
        self.assertEqual(comp_res["state"], "done")
        self.assertFalse(comp_res["ai_visible"])
        with self.store.connect() as db:
            row = db.execute("SELECT ai_visible, ai_visible_manual FROM notes WHERE entry_id='e_demo'").fetchone()
            self.assertEqual((row[0], row[1]), (0, 1))


if __name__ == "__main__":
    unittest.main()
