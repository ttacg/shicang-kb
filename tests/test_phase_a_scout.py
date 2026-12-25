"""Phase A 回归测试：拾藏雷达 v1（V10 迁移/V9 只读兼容、物理隔离、去重、隐私边界与原子收入）。"""
from __future__ import annotations

import datetime
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
import numpy as np
from fastapi.testclient import TestClient

from collectkb import llm_client, scout, web
from collectkb.store import Store
from collectkb.v5_schema import V5_USER_VERSION, has_scout_tables


def _mock_global_dns(*args, **kwargs):
    return [(2, 1, 6, "", ("93.184.216.34", 443))]


def _make_dual_source_transport() -> httpx.MockTransport:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "api.github.com":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "full_name": "acme/agent-kit",
                            "html_url": "https://github.com/acme/agent-kit",
                            "description": "Lightweight MCP agent toolkit",
                            "stargazers_count": 820,
                            "forks_count": 45,
                            "open_issues_count": 12,
                            "language": "Python",
                            "license": {"spdx_id": "MIT"},
                            "created_at": "2026-12-18T00:00:00Z",
                            "homepage": "https://agent-kit.example.com",
                            "topics": ["mcp", "ai-agent"],
                            "pushed_at": "2026-12-23T00:00:00Z",
                            "private": False,
                            "archived": False,
                            "fork": False,
                        },
                        {
                            "full_name": "acme/private-repo",
                            "html_url": "https://github.com/acme/private-repo",
                            "description": "Should be skipped",
                            "private": True,
                        },
                    ]
                },
            )
        if req.url.host == "hn.algolia.com":
            if "tags=story" in str(req.url):
                return httpx.Response(
                    200,
                    json={
                        "hits": [
                            {
                                "objectID": "1001",
                                "title": "Show HN: Agent Kit (same repo as GH)",
                                "url": "https://github.com/acme/agent-kit/",
                                "points": 190,
                                "num_comments": 42,
                            },
                            {
                                "objectID": "1002",
                                "title": "Minimal SQLite local search guide",
                                "url": "https://blog.example.com/sqlite-search",
                                "points": 150,
                                "num_comments": 30,
                            },
                        ]
                    },
                )
            return httpx.Response(200, json={"hits": []})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


class TestPhaseAScout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "knowledge.sqlite3"
        self.store = Store(self.db_path)

    def test_v9_read_only_compatibility_and_idempotent_v10_upgrade(self):
        # 构造一个真实的 V9 数据库（无 scout_topics / scout_items 表，user_version=9）
        v9_path = Path(self.tmp.name) / "legacy_v9.sqlite3"
        st = Store(v9_path)
        st.add_note("旧版笔记", "保留原样不被迁移破坏")
        with st.connect() as db:
            db.execute("DROP TABLE scout_items")
            db.execute("DROP TABLE scout_topics")
            db.execute("PRAGMA user_version=9")

        # 只读打开旧 V9 库必须成功且不触发写入迁移
        ro = Store.open_read_only(v9_path)
        with ro.connect() as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 9)
            self.assertFalse(has_scout_tables(db))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM entries").fetchone()[0], 1)

        # 可写打开应幂等升级至 V10 且原条目完整保留
        rw = Store(v9_path)
        with rw.connect() as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], V5_USER_VERSION)
            self.assertTrue(has_scout_tables(db))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM entries").fetchone()[0], 1)

    def test_physical_isolation_and_cross_source_dedupe(self):
        transport = _make_dual_source_transport()
        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns):
            report = scout.run_scout(
                self.store,
                manual=True,
                use_llm=False,
                use_embeddings=False,
                transport=transport,
            )

        # 正式知识库表必须绝对零写入
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM entries").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM notes").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM search_chunks").fetchone()[0], 0)

        # GitHub 和 HN 指向同一 acme/agent-kit 时必须合并为 1 条，且私有仓库被忽略
        self.assertEqual(report["fetched"], 2)
        self.assertEqual(report["added"], 2)
        items = scout.list_scout_items(self.store)["items"]
        keys = {x["item_key"] for x in items}
        self.assertEqual(keys, {"github:acme/agent-kit", "url:" + items[0]["item_key"][4:] if not items[0]["item_key"].startswith("github:") else items[1]["item_key"]})
        gh_item = next(x for x in items if x["item_key"] == "github:acme/agent-kit")
        self.assertIn("news.ycombinator.com/item?id=1001", gh_item["discuss_url"])

        # 再次巡检不应重复入箱
        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns):
            report2 = scout.run_scout(
                self.store, manual=True, use_llm=False, use_embeddings=False, transport=transport
            )
        self.assertEqual(report2["deduped"], 2)
        self.assertEqual(report2["added"], 0)

    def test_opencode_privacy_boundary_kind_scout_and_provider_guard(self):
        # 放入一条绝密私人收藏，确保其正文绝对不会出现在雷达发给云端的 Prompt 里
        secret_text = "SUPER_SECRET_LOCAL_CONTENT_9988"
        nid = self.store.add_note("私人日志", secret_text, privacy="local_only")
        with self.store.connect() as db:
            db.execute("UPDATE notes SET state='done', summary='私人摘要', markdown='私人内容' WHERE entry_id=?", (nid,))

        captured_prompts: list[str] = []

        def fake_opencode(sys_p, user_p, *, session_id, store=None, kind="compile", **kwargs):
            captured_prompts.append(user_p)
            self.assertEqual(kind, "scout")
            llm_client._record_usage(store, "opencode-go", "deepseek-v4.1-flash", kind, None, 100, 50, 0.002, 0.5, True)
            return llm_client.LLMResult(
                text=json.dumps([
                    {"idx": 1, "keep": True, "title_zh": "Agent Kit 轻量化工具箱", "reason_zh": "开箱即用的 MCP 开发工具。"},
                    {"idx": 99, "keep": True, "title_zh": "幻觉编号", "reason_zh": "必须被过滤掉"},
                ], ensure_ascii=False),
                provider="opencode-go",
                model="opencode-go/deepseek-v4.1-flash",
            )

        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns), \
             mock.patch("collectkb.scout.active_llm_provider", return_value="opencode-go"), \
             mock.patch("collectkb.scout.opencode_configured", return_value={"available": True}), \
             mock.patch("collectkb.scout.call_opencode_deepseek", side_effect=fake_opencode):
            report = scout.run_scout(
                self.store, manual=True, use_llm=True, use_embeddings=False, transport=_make_dual_source_transport()
            )

        self.assertTrue(report["used_llm"])
        self.assertEqual(len(captured_prompts), 1)
        self.assertNotIn(secret_text, captured_prompts[0])
        self.assertNotIn("私人日志", captured_prompts[0])
        self.assertEqual(report["added"], 1)  # 幻觉 idx=99 被安全丢弃

        # usage_summary 必须准确记录 scout_24h 分项并计入总量
        with mock.patch("collectkb.llm_client.active_llm_provider", return_value="opencode-go"):
            usage = llm_client.usage_summary(self.store)
        self.assertEqual(usage["scout_24h"]["calls"], 1)
        self.assertEqual(usage["last_24h"]["calls"], 1)

        # 当用户切换至付费 deepseek-official 时，雷达默认不悄悄调用云端，平滑降级为本地排序
        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns), \
             mock.patch("collectkb.scout.active_llm_provider", return_value="deepseek-official"):
            report_fb = scout.run_scout(
                self.store, manual=True, use_llm=True, use_embeddings=False, transport=_make_dual_source_transport()
            )
        self.assertFalse(report_fb["used_llm"])
        self.assertEqual(report_fb["llm_note"], "non_opencode_provider")

    def test_summary_vector_ranking_and_ollama_fallback(self):
        # 插入一条带 summary 向量的已完成笔记
        nid = self.store.add_note("MCP 实战", "关于 MCP 工具开发")
        vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float16).tobytes()
        with self.store.connect() as db:
            db.execute("UPDATE notes SET state='done', title_zh='MCP 实战笔记' WHERE entry_id=?", (nid,))
            db.execute(
                "INSERT INTO search_chunks(entry_id, chunk_kind, ordinal, heading, text, content_hash, embed_model, embedding, updated) VALUES (?,?,?,?,?,?,?,?,?)",
                (nid, "summary", 0, "概览", "MCP", "h1", scout.embed_model_name(), vec, 1.0),
            )

        candidates = [
            {"item_key": "a", "source": "github", "title": "A", "raw_summary": "x", "topic_score": 0.1, "popularity": 10},
            {"item_key": "b", "source": "github", "title": "B", "raw_summary": "y", "topic_score": 0.1, "popularity": 10},
        ]
        cand_vecs = np.array([[0.1, 0.9, 0.0, 0.0], [0.95, 0.05, 0.0, 0.0]], dtype=np.float32)
        with mock.patch("collectkb.scout._embed_texts", return_value=cand_vecs):
            ranked = scout._rank_candidates_locally(self.store, candidates, use_embeddings=True)
        self.assertEqual(ranked[0]["item_key"], "b")
        self.assertEqual(ranked[0]["related_entry_id"], nid)

        # Ollama 不可用时平滑降级
        with mock.patch("collectkb.scout._embed_texts", return_value=None):
            ranked_fb = scout._rank_candidates_locally(self.store, candidates, use_embeddings=True)
        self.assertEqual(len(ranked_fb), 2)
        self.assertEqual(ranked_fb[0]["max_kb_sim"], 0.0)

    def test_atomic_save_idempotency_ignore_and_web_api(self):
        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns):
            scout.run_scout(
                self.store, manual=True, use_llm=False, use_embeddings=False, transport=_make_dual_source_transport()
            )
        items = scout.list_scout_items(self.store)["items"]
        self.assertEqual(len(items), 2)
        first_id = items[0]["id"]
        second_id = items[1]["id"]

        # 重复收入必须幂等，只生成 1 条正式收藏
        r1 = scout.decide_scout_item(self.store, first_id, "save")
        r2 = scout.decide_scout_item(self.store, first_id, "save")
        self.assertEqual(r1["entry_id"], r2["entry_id"])
        self.assertTrue(r2["duplicate"])

        # 忽略不得写入 entries
        scout.decide_scout_item(self.store, second_id, "ignore")
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM entries").fetchone()[0], 1)

        # Web /discover 页面与 API 安全测试
        app = web.create_app(store=self.store, background=False, collector=False)
        client = TestClient(app)
        headers = {"X-CollectKB-Token": app.state.csrf}
        self.assertEqual(client.get("/discover").status_code, 200)
        self.assertEqual(client.post("/api/scout/topics", json={"name": "测试", "queries": "test"}).status_code, 403)
        r_topic = client.post(
            "/api/scout/topics",
            headers=headers,
            json={"name": "前端动效", "queries": "framer motion, css animation"},
        )
        self.assertEqual(r_topic.status_code, 200)
        tid = r_topic.json()["id"]
        self.assertEqual(client.post(f"/api/scout/topics/{tid}/toggle", headers=headers, json={"enabled": False}).status_code, 200)
        self.assertEqual(client.post(f"/api/scout/topics/{tid}/delete", headers=headers).status_code, 200)

    def test_calm_decision_card_metadata_maturity_and_caveat(self):
        # 1) format_repo_age 格式化边界
        ref_today = datetime.date(2026, 12, 25)
        self.assertEqual(scout.format_repo_age("2026-12-25", ref_today), "今天新建")
        self.assertEqual(scout.format_repo_age("2026-12-18", ref_today), "新建 7 天")
        self.assertEqual(scout.format_repo_age("2026-09-25", ref_today), "已建 3 个月")
        self.assertEqual(scout.format_repo_age("2024-12-20", ref_today), "已建 2 年")
        self.assertEqual(scout.format_repo_age("", ref_today), "")

        # 2) 本地降级路径：GitHub 元数据完整入库，自动推断成熟度与冷静提示
        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns):
            scout.run_scout(
                self.store, manual=True, use_llm=False, use_embeddings=False, transport=_make_dual_source_transport()
            )
        items = scout.list_scout_items(self.store)["items"]
        gh_item = next(x for x in items if x["source"] == "github")
        hn_item = next(x for x in items if x["source"] == "hn")
        self.assertEqual(gh_item["meta"]["license"], "MIT")
        self.assertEqual(gh_item["meta"]["open_issues"], 12)
        self.assertEqual(gh_item["license_label"], "MIT")
        self.assertIn(gh_item["maturity"], scout.SCOUT_MATURITY_LABELS)
        self.assertTrue(gh_item["caveat_zh"])
        self.assertEqual(hn_item["maturity"], "教程合集")
        self.assertTrue(hn_item["caveat_zh"])
        self.assertEqual(
            scout._infer_maturity({"source": "hn", "title": "Why SQLite won local apps", "raw_summary": "Discussion", "meta": {"is_github": False, "is_show_hn": False}}),
            "行业讨论",
        )

        # 3) OpenCode Go 正常输出 maturity & caveat_zh 以及非法枚举/缺省兜底
        self.store2 = Store(Path(self.tmp.name) / "scout_llm.sqlite3")
        captured: list[str] = []

        def fake_opencode(sys_p, user_p, *, session_id, store=None, kind="compile", **kwargs):
            captured.append(user_p)
            return llm_client.LLMResult(
                text=json.dumps([
                    {
                        "idx": 1,
                        "keep": True,
                        "title_zh": "Agent Kit 轻量化 MCP 工具",
                        "maturity": "早期实验",
                        "reason_zh": "封装 MCP 服务与代理调用的轻量 Python 工具库。",
                        "caveat_zh": "建仓仅一周且缺乏生产验证，API 仍可能频繁变动。",
                    },
                    {
                        "idx": 2,
                        "keep": True,
                        "title_zh": "SQLite 本地检索指南",
                        "maturity": "胡乱编造的标签",
                        "reason_zh": "介绍 SQLite 本地全文与向量检索实现思路。",
                        "caveat_zh": "",
                    },
                ], ensure_ascii=False),
                provider="opencode-go",
                model="opencode-go/deepseek-v4.1-flash",
            )

        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns), \
             mock.patch("collectkb.scout.active_llm_provider", return_value="opencode-go"), \
             mock.patch("collectkb.scout.opencode_configured", return_value={"available": True}), \
             mock.patch("collectkb.scout.call_opencode_deepseek", side_effect=fake_opencode):
            rep = scout.run_scout(
                self.store2, manual=True, use_llm=True, use_embeddings=False, transport=_make_dual_source_transport()
            )
        self.assertTrue(rep["used_llm"])
        self.assertIn("协议=MIT", captured[0])
        self.assertIn("Issues=12", captured[0])

        llm_items = scout.list_scout_items(self.store2)["items"]
        self.assertEqual(len(llm_items), 2)
        item_gh = next(x for x in llm_items if x["source"] == "github")
        item_hn = next(x for x in llm_items if x["source"] == "hn")
        self.assertEqual(item_gh["maturity"], "早期实验")
        self.assertIn("缺乏生产验证", item_gh["caveat_zh"])
        # 非法 maturity 与空 caveat_zh 自动安全兜底
        self.assertEqual(item_hn["maturity"], "教程合集")
        self.assertTrue(item_hn["caveat_zh"])

        # 4) /discover 页面应渲染冷静决策要素
        app = web.create_app(store=self.store2, background=False, collector=False)
        client = TestClient(app)
        page = client.get("/discover")
        self.assertEqual(page.status_code, 200)
        self.assertIn("门槛与局限：", page.text)
        self.assertIn("早期实验", page.text)
        self.assertIn("MIT", page.text)


if __name__ == "__main__":
    unittest.main()
