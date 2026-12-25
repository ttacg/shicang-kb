"""拾藏 V5 检索、编译租约和云端护栏的离线回归测试。"""
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from collectkb import compiler, hybrid_search as search, llm_client as llm
from collectkb.store import Store
from collectkb.v5_schema import has_v5_tables


class V5Case(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("collectkb.config.ROOT", self.root))
        self.enterContext(patch.dict(os.environ, COLLECTKB_DATA_DIR=str(self.root)))
        self.store = Store(self.root / "test.sqlite3")
        self.add_entry("target")

    def add_entry(self, eid, title="", text="firstline\nsecondline"):
        with self.store.connect() as db:
            db.execute(
                """INSERT INTO entries(id,url,title,state,content,created,updated,index_dirty)
                   VALUES (?,?,?,'ready',?,1,1,0)""",
                (eid, "https://example.org/" + eid, title, json.dumps({"text": text})),
            )

    def note(self):
        with self.store.connect() as db:
            return dict(db.execute("SELECT * FROM notes WHERE entry_id='target'").fetchone())


class TestSearch(V5Case):
    def test_query_embedding_runs_without_open_connection(self):
        connect = self.store.connect
        opened = []

        @contextmanager
        def tracked():
            with connect() as db:
                opened.append(db)
                try:
                    yield db
                finally:
                    opened.pop()

        def embed(texts, **kwargs):
            self.assertFalse(opened)
            return np.tile([1., 0.], (len(texts), 1))

        with patch.object(self.store, "connect", tracked), patch.object(search, "_embed_texts", side_effect=embed):
            search.index_entry(self.store, "target")
            res = search.hybrid_search(self.store, "different")
            self.assertEqual(res["results"][0]["match_mode"], "semantic")

    def test_filtered_recall_beyond_global_top_120(self):
        with self.store.connect() as db:
            db.execute("""INSERT INTO notes(entry_id,tags,content_type)
                          VALUES ('target','["rare"]','tutorial')""")
            for i in range(141):
                target = i == 140
                eid = "target" if target else f"other{i}"
                if not target:
                    db.execute("""INSERT INTO entries(id,url,title,state,created,updated,index_dirty)
                                  VALUES (?,?,'','ready',1,1,0)""", (eid, f"https://example.org/{i}"))
                tokens = "needle " + ("padding " * 50 if target else "needle")
                vec = np.array([0.6, 0.8] if target else [1, 0], dtype=np.float16)
                cid = db.execute(
                    """INSERT INTO search_chunks(entry_id,chunk_kind,text,content_hash,embed_model,embedding)
                       VALUES (?,'body',?,?,?,?)""",
                    (eid, tokens, eid, search.embed_model_name(), vec.tobytes()),
                ).lastrowid
                db.execute("INSERT INTO search_fts VALUES (?,?,'body',?)", (cid, eid, tokens))
            ranks = [r[0] for r in db.execute(
                "SELECT entry_id FROM search_fts WHERE search_fts MATCH 'needle' ORDER BY bm25(search_fts)"
            )]
            self.assertEqual(ranks.index("target"), 140)
        with patch.object(search, "_embed_texts", return_value=np.array([[1, 0]], dtype=np.float32)):
            for filters in ({"tag": "rare"}, {"content_type": "tutorial"}):
                for query, mode in (("different", "semantic"), ("needle", "keyword")):
                    with self.subTest(filters=filters, mode=mode):
                        res = search.hybrid_search(self.store, query, use_vector=mode == "semantic", **filters)
                        self.assertEqual([(x["id"], x["match_mode"]) for x in res["results"]], [("target", mode)])

    def test_literal_search_and_quoted_token(self):
        self.add_entry("literal", r"ab%cd ab_ef ab\%gh")
        self.add_entry("decoy", r"abXcd abYef ab\Zgh")
        for q in ("ab%cd", "ab_ef", r"ab\%gh"):
            with self.subTest(q=q):
                hits = search.hybrid_search(self.store, q, use_vector=False)["results"]
                self.assertEqual([x["id"] for x in hits], ["literal"])
        self.add_entry("quoted", text="alpha beta")
        search.index_entry(self.store, "quoted", False)
        with patch.object(search, "query_terms", return_value=['alpha"beta']):
            hits = search.hybrid_search(self.store, 'alpha"beta', use_vector=False)["results"]
            self.assertEqual([x["id"] for x in hits], ["quoted"])

    def test_missing_cards_and_untitled_first_line(self):
        with self.store.connect() as db:
            db.execute("DROP TABLE knowledge_cards")
        search.index_entry(self.store, "target", False)
        with self.store.connect() as db:
            db.execute("DELETE FROM search_fts WHERE chunk_kind!='body'")
        hit = search.hybrid_search(self.store, "firstline", use_vector=False)["results"][0]
        self.assertEqual(hit["snippets"][0]["text"], "firstline secondline")

    def test_concurrent_reindex_keeps_new_text_and_vectors(self):
        def concurrent_write(texts):
            with self.store.connect() as db:
                db.execute("UPDATE entries SET content=?", (json.dumps({"text": "new material"}),))
            with patch.object(search, "_embed_texts", side_effect=lambda xs: np.tile([0., 1.], (len(xs), 1))):
                search.index_entry(self.store, "target")
            return np.tile([1., 0.], (len(texts), 1))

        with patch.object(search, "_embed_texts", side_effect=concurrent_write):
            search.index_entry(self.store, "target")
        with self.store.connect() as db:
            rows = db.execute("SELECT text,embedding FROM search_chunks").fetchall()
        self.assertTrue(rows)
        for text, blob in rows:
            self.assertEqual(text, "new material")
            self.assertEqual(np.frombuffer(blob, dtype=np.float16).tolist(), [0., 1.])


class TestCompile(V5Case):
    def setUp(self):
        super().setUp()
        self.result = llm.LLMResult("正文内容", "mock", "model")
        self.cloud = self.enterContext(patch.object(compiler, "call_cloud_llm", return_value=self.result))
        self.local = self.enterContext(patch.object(compiler, "call_local_ollama", return_value=self.result))

    def compile(self, **kwargs):
        return compiler.compile_entry(self.store, "target", compute_embeddings=False, **kwargs)

    def test_old_v9_read_only_then_idempotent_upgrade(self):
        compiler.queue_entry_compile(self.store, "target")
        with self.store.connect() as db:
            db.execute("UPDATE notes SET state='running', markdown='保留正文'")
            for name in ("lease_token", "lease_until", "compile_origin"):
                db.execute(f"ALTER TABLE notes DROP COLUMN {name}")
        with Store.open_read_only(self.store.path).connect() as db:
            self.assertTrue(has_v5_tables(db))
            self.assertNotIn("lease_token", {r[1] for r in db.execute("PRAGMA table_info(notes)")})
        for _ in range(2):
            self.store = Store(self.store.path)
            note = self.note()
            self.assertEqual((note["lease_token"], note["lease_until"], note["compile_origin"]), ("", 0, ""))
            self.assertEqual(note["markdown"], "保留正文")
        with patch.object(compiler.time, "time", return_value=note["updated"] + 899):
            self.assertIsNone(compiler.claim_next_compile(self.store))
        with patch.object(compiler.time, "time", return_value=note["updated"] + 901):
            self.assertEqual(compiler.claim_next_compile(self.store), "target")

    def test_atomic_claim_and_expiry(self):
        compiler.queue_entry_compile(self.store, "target")
        barrier = threading.Barrier(2)

        def claim():
            barrier.wait(timeout=5)
            return compiler._claim_next_compile_with_priority(self.store)

        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(claim) for _ in range(2)]
            winners = [r for r in (f.result() for f in futures) if r[0]]
        self.assertEqual(len(winners), 1)
        eid, manual, token = winners[0]
        self.assertEqual((eid, manual), ("target", True))
        self.assertTrue(token)
        self.assertNotIn("lease_token", self.store.get("target")["note"])
        note = self.note()
        self.assertEqual(note["lease_until"] - note["updated"], 900)
        with patch.object(compiler.time, "time", return_value=note["updated"] + 899):
            self.assertIsNone(compiler.claim_next_compile(self.store))
            self.assertEqual(self.compile(force=True)["reason"], "already_running")
        with patch.object(compiler.time, "time", return_value=note["updated"] + 901):
            self.assertEqual(compiler.claim_next_compile(self.store), eid)
        self.assertNotEqual(self.note()["lease_token"], token)
        self.assertEqual(self.compile(lease_token=token)["reason"], "lease_lost")
        self.cloud.assert_not_called()

    def test_direct_compile_excludes_second_caller(self):
        started, finish = threading.Event(), threading.Event()

        def hold(*args, **kwargs):
            started.set()
            if not finish.wait(5):
                raise TimeoutError
            return self.result

        self.cloud.side_effect = hold
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(self.compile)
            try:
                self.assertTrue(started.wait(5))
                compiler.queue_entry_compile(self.store, "target")
                self.assertIsNone(compiler.claim_next_compile(self.store))
                self.assertEqual(self.compile(force=True), {
                    "entry_id": "target", "skipped": True, "reason": "already_running",
                })
            finally:
                finish.set()
            self.assertEqual(first.result()["state"], "done")
        self.cloud.assert_called_once()
        self.assertEqual(self.note()["lease_token"], "")

    def test_stale_worker_cannot_finish_or_reschedule(self):
        for error in (None, llm.QuotaLimitError(), RuntimeError()):
            with self.subTest(error=error):
                def replace_lease(*args, **kwargs):
                    with self.store.connect() as db:
                        db.execute("UPDATE notes SET lease_token='new', markdown='新正文'")
                    if error:
                        raise error
                    return self.result

                self.cloud.side_effect = replace_lease
                with self.store.connect() as db:
                    db.execute("UPDATE notes SET state='pending',lease_token='',lease_until=0")
                self.assertEqual(self.compile()["reason"], "lease_lost")
                row = self.note()
                self.assertEqual((row["state"], row["lease_token"], row["markdown"]), ("running", "new", "新正文"))
                self.assertFalse((self.root / "notes").exists())

    def test_retry_and_defer_release_lease(self):
        now = time.time()
        for error, delay, attempts in ((llm.OffPeakDeferredError("高峰", now + 123), 123, 0),
                                       (llm.QuotaLimitError("限流"), 1800, 0), (RuntimeError("失败"), 60, 1)):
            with self.subTest(error=error), patch.object(compiler.time, "time", return_value=now):
                self.cloud.side_effect = error
                if isinstance(error, llm.QuotaLimitError):
                    with self.assertRaises(type(error)):
                        self.compile()
                else:
                    self.assertEqual(self.compile()["state"], "pending")
                row = self.note()
                self.assertEqual((row["state"], row["lease_token"], row["lease_until"]), ("pending", "", 0))
                self.assertEqual((row["next_at"], row["attempts"]), (now + delay, attempts))

    def test_background_upgrade_and_rejected_credentials(self):
        self.cloud.side_effect = llm.AuthUnavailableError()
        self.compile()
        with patch.object(compiler, "opencode_configured", return_value={"available": True}):
            self.assertEqual(compiler.queue_pending_entries(self.store), 1)
            _, manual, token = compiler._claim_next_compile_with_priority(self.store)
            self.assertFalse(manual)
            self.assertEqual(self.compile(lease_token=token)["reason"], "cloud_unavailable")
            self.assertEqual(compiler.queue_pending_entries(self.store), 0)
            self.local.assert_called_once()
            self.cloud.side_effect = None
            with patch.object(compiler.time, "time", return_value=self.note()["next_at"] + 1):
                self.assertEqual(compiler.queue_pending_entries(self.store), 1)
                _, _, token = compiler._claim_next_compile_with_priority(self.store)
                self.assertEqual(self.compile(lease_token=token)["state"], "done")
            self.assertEqual(self.note()["compile_origin"], "cloud")

    def test_fallback_upgrades_and_local_only_stays_private(self):
        self.cloud.side_effect = llm.AuthUnavailableError()
        self.compile()
        self.assertEqual(self.note()["compile_origin"], "local_fallback")
        self.cloud.side_effect = None
        self.assertEqual(self.compile()["state"], "done")
        self.assertEqual(self.note()["compile_origin"], "cloud")
        self.assertEqual(self.compile()["reason"], "up_to_date")
        compiler.set_entry_privacy(self.store, "target", "local_only")
        self.compile(force=True)
        self.assertEqual(self.note()["compile_origin"], "local_only")
        self.assertEqual(self.cloud.call_count, 2)

    def test_frontmatter_and_long_names(self):
        raw = "  引导语\n下面是笔记\n---\ntitle_zh: 标题\n---\n正文"
        self.assertEqual(compiler.parse_compiled_output(raw)["title_zh"], "标题")
        body = "开头\n---\n| 标题 |\n|---|\n---\n结尾"
        self.assertEqual(compiler.parse_compiled_output(body)["markdown"], body)
        body = "正文\n第二行\n第三行\n---\ntitle_zh: 示例\n---\n结尾"
        self.assertEqual(compiler.parse_compiled_output(body)["markdown"], body)
        names = {compiler._safe_note_filename("x" * 100 + c) for c in "ab"}
        self.assertEqual(len(names), 2)

    def test_concurrent_mirror_uses_independent_temporary_files(self):
        entry = {"id": "target"}
        note = {"title_zh": "笔记", "content_type": "tutorial", "tags": [], "entities": []}
        ready = threading.Event()
        barrier = threading.Barrier(2, action=ready.set)
        replace = Path.replace

        def synchronized_replace(path, dest):
            if not ready.is_set():
                barrier.wait(timeout=5)
            return replace(path, dest)

        with patch.object(Path, "replace", synchronized_replace), ThreadPoolExecutor(2) as pool:
            writes = [pool.submit(compiler.export_note_markdown, entry, dict(note, markdown=body))
                      for body in ("甲", "乙")]
            paths = [future.result() for future in writes]
        self.assertEqual(paths[0], paths[1])
        self.assertEqual(list(paths[0].parent.iterdir()), [paths[0]])
        self.assertIn(paths[0].read_text(encoding="utf-8"), [
            compiler.render_note_markdown(entry, dict(note, markdown=body)) for body in ("甲", "乙")
        ])


class TestClientGuards(V5Case):
    def test_missing_cli_and_repo_precedence(self):
        with patch.dict(os.environ, OPENCODE_API_KEY="", SHICANG_OPENCODE_REPO=""):
            self.assertEqual(llm._opencode_paths(), (None, None))
            self.assertEqual(llm.opencode_configured()["source"], "missing_cli")
            os.environ["SHICANG_OPENCODE_REPO"] = str(self.root)
            self.assertTrue(llm._opencode_paths()[0].is_relative_to(self.root))
            with patch.object(llm, "settings", return_value={"opencode_repo_dir": str(self.root / "other")}):
                self.assertTrue(llm._opencode_paths()[0].is_relative_to(self.root / "other"))

    def test_provider_payload_and_billing(self):
        with patch.object(llm, "_resolve_deepseek_key", return_value="mock"), \
                patch.object(llm, "_resolve_opencode_key", return_value="mock"), \
                patch.object(llm, "is_deepseek_peak", return_value=(False, 0)), \
                patch.object(llm, "settings", return_value={"v5_model": "other", "v5_min_interval_seconds": 0}), \
                patch.object(llm.httpx, "Client") as client:
            post = client.return_value.__enter__.return_value.post
            post.return_value.status_code = 200
            post.return_value.json.return_value = {
                "choices": [{"message": {"content": "正文"}}],
                "usage": {"prompt_tokens": 1500, "completion_tokens": 1000,
                          "prompt_tokens_details": {"cached_tokens": 500},
                          "opencode": {"list_cost": 0.2, "billing_source": "subscription"}},
            }
            official = llm.call_deepseek_official("system", "user", store=self.store)
            self.assertFalse(client.call_args.kwargs["trust_env"])
            self.assertIn("thinking", post.call_args.kwargs["json"])
            self.assertEqual(official.list_cost, 0.00501)
            go = llm.call_opencode_deepseek("system", "user", session_id="session", store=self.store)
            self.assertTrue(client.call_args.kwargs["trust_env"])
            self.assertNotIn("thinking", post.call_args.kwargs["json"])
            self.assertEqual(post.call_args.kwargs["headers"]["x-opencode-session"], "session")
            self.assertEqual((go.list_cost, go.billing_source), (0.2, "subscription"))

    def test_budget_counts_only_success(self):
        with patch.object(llm, "daily_limits", return_value=(1, 0, 0)):
            for ok in (False, True):
                llm.check_daily_budget(self.store)
                llm._record_usage(self.store, "opencode-go", "model", "compile", None, 0, 0, 0, 0, ok)
            with self.assertRaises(llm.QuotaLimitError):
                llm.check_daily_budget(self.store)

    def test_official_error_classification(self):
        with patch.object(llm, "_resolve_deepseek_key", return_value="mock"), \
                patch.object(llm, "daily_limits", return_value=(0, 0, 0)), \
                patch.object(llm.httpx, "Client") as client:
            post = client.return_value.__enter__.return_value.post
            for status in (401, 403, 402, 429):
                post.return_value.status_code = status
                expected = llm.AuthUnavailableError if status in (401, 403) else llm.QuotaLimitError
                with self.subTest(status=status), self.assertRaises(expected):
                    llm.call_deepseek_official("system", "user", store=self.store)
            with self.store.connect() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM llm_usage WHERE ok=0").fetchone()[0], 4)


class TestHiddenAndSkipGuards(V5Case):
    def _insert_tg_text(self, eid: str, text: str, *, url: str = "", hidden: bool = False):
        if not url:
            url = f"https://t.me/c/1000000001/{eid.split(':')[-1]}"
        with self.store.connect() as db:
            db.execute(
                """INSERT INTO entries(id,url,title,state,content,created,updated,index_dirty)
                   VALUES (?,?,?,'ready',?,2,2,0)""",
                (eid, url, text, json.dumps({"text": text}, ensure_ascii=False)),
            )
            if hidden:
                db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", ("hidden:" + eid, "text_only_original_retained"))

    def test_hidden_and_alias_entries_are_excluded_everywhere(self):
        from collectkb import mcp_server

        # 为可见条目 target 生成有效笔记并建立索引
        ok_res = llm.LLMResult(
            "---\ntitle_zh: \"有效工具收藏\"\ncontent_type: tool_intro\nskip_card: false\n"
            "summary: \"有价值的介绍\"\ntags:\n  - 工具\nentities:\n  - ToolX\n---\n\n## 正文\n\n具体用法介绍。",
            "mock",
            "model",
        )
        with patch.object(compiler, "call_cloud_llm", return_value=ok_res):
            res = compiler.compile_entry(self.store, "target", compute_embeddings=False)
        self.assertEqual(res["state"], "done")

        # 插入 hidden 纯文字条目与 alias 重复条目，并人工制造它们残留的派生数据
        self._insert_tg_text("tg:-1000000000001:21", "游戏制作", hidden=True)
        with self.store.connect() as db:
            db.execute(
                """INSERT INTO entries(id,url,title,state,content,created,updated,index_dirty)
                   VALUES ('link:dup','https://v.douyin.com/abc/','抖音重复','ready',?,3,3,0)""",
                (json.dumps({"text": "重复链接"}),),
            )
            db.execute("INSERT OR REPLACE INTO meta VALUES ('alias:link:dup', 'target')")
            for eid in ("tg:-1000000000001:21", "link:dup"):
                db.execute(
                    """INSERT INTO notes(entry_id,title_zh,content_type,summary,tags,entities,markdown,state,created,updated)
                       VALUES (?,?,'reference','无实质内容','["游戏制作"]','[]','## 内容\n\n游戏制作','done',2,2)""",
                    (eid, eid),
                )
            cid = db.execute(
                """INSERT INTO search_chunks(entry_id,chunk_kind,text,content_hash)
                   VALUES ('tg:-1000000000001:21','summary','游戏制作','h_tg21')"""
            ).lastrowid
            db.execute("INSERT INTO search_fts VALUES (?,'tg:-1000000000001:21','summary','游戏制作')", (cid,))
        orphan_md = compiler.notes_dir() / "e_orphan.md"
        orphan_md.write_text("# orphan\n", encoding="utf-8")
        compiler.export_note_markdown({"id": "tg:-1000000000001:21", "created": 2}, {
            "title_zh": "游戏制作", "content_type": "reference", "tags": [], "entities": [], "markdown": "游戏制作"
        })

        # queue_pending_entries / claim_next_compile / compile_entry 均不得处理 hidden 或 alias
        with self.store.connect() as db:
            db.execute("UPDATE notes SET state='pending' WHERE entry_id IN ('tg:-1000000000001:21', 'link:dup')")
        self.assertEqual(compiler.queue_pending_entries(self.store), 0)
        self.assertIsNone(compiler.claim_next_compile(self.store))
        with patch.object(compiler, "call_cloud_llm", side_effect=AssertionError("不应调用 LLM")):
            self.assertEqual(compiler.compile_entry(self.store, "tg:-1000000000001:21")["reason"], "hidden_or_alias")
            self.assertEqual(compiler.compile_entry(self.store, "link:dup")["reason"], "hidden_or_alias")

        # 清理派生数据：仅删除派生表与 .md，保留 entries 与 meta
        cleaned = compiler.cleanup_hidden_derived_artifacts(self.store, remove_orphan_notes=True)
        self.assertEqual(cleaned["hidden_alias_entries"], 2)
        self.assertEqual(cleaned["deleted_notes"], 2)
        self.assertEqual(cleaned["deleted_md_files"], 1)
        self.assertEqual(cleaned["deleted_orphan_md"], 1)
        self.assertFalse(orphan_md.exists())
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM entries").fetchone()[0], 3)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM notes").fetchone()[0], 1)

        # compile_status / index_stats / facet_counts / hybrid_search / MCP 全部忽略 hidden/alias
        st = compiler.compile_status(self.store)
        self.assertEqual((st["total_entries"], st["done"]), (1, 1))
        idx_st = search.index_stats(self.store)
        self.assertEqual(idx_st["entries"], 1)
        fc = search.facet_counts(self.store)
        self.assertEqual(sum(x["count"] for x in fc["types"]), 1)
        self.assertEqual(search.hybrid_search(self.store, "游戏制作", use_vector=False)["total"], 0)

        with patch.object(mcp_server, "_open_store", return_value=self.store):
            self.assertEqual(mcp_server.search_shicang("游戏制作")["total"], 0)
            self.assertEqual(mcp_server.browse_shicang()["total"], 1)
            hidden_read = mcp_server.read_shicang("tg:-1000000000001:21")
            self.assertTrue(hidden_read.get("hidden"))
            alias_read = mcp_server.read_shicang("link:dup")
            self.assertEqual(alias_read["entry_id"], "target")
            self.assertEqual(alias_read["mode"], "note")

    def test_skip_card_flow_and_safety_guardrail(self):
        # 1) 纯短标签（无外链、无长文、无媒体证据）返回 skip_card: true -> skipped，不写 .md、不入检索
        self._insert_tg_text("tg:-1000000000001:99", "游戏开发")
        compiler.export_note_markdown({"id": "tg:-1000000000001:99", "created": 2}, {
            "title_zh": "旧文件", "content_type": "reference", "tags": [], "entities": [], "markdown": "旧"
        })
        old_md = compiler.notes_dir() / compiler._safe_note_filename("tg:-1000000000001:99")
        self.assertTrue(old_md.exists())

        skip_resp = llm.LLMResult(
            "---\ntitle_zh: \"游戏开发\"\ncontent_type: reference\nskip_card: true\n"
            "skip_reason: \"仅为手动分类词，无实际知识价值\"\nsummary: \"\"\ntags: []\nentities: []\n---\n",
            "mock",
            "model",
        )
        with patch.object(compiler, "call_cloud_llm", return_value=skip_resp) as cloud_mock:
            res = compiler.compile_entry(self.store, "tg:-1000000000001:99", compute_embeddings=False)
            self.assertEqual(res["state"], "skipped")
            self.assertEqual(res["chunks"], 0)
            self.assertFalse(old_md.exists())
            # 幂等：再次编译不会重复调用 LLM
            res2 = compiler.compile_entry(self.store, "tg:-1000000000001:99", compute_embeddings=False)
            self.assertTrue(res2.get("skipped"))
            self.assertEqual(res2.get("reason"), "up_to_date")
            self.assertEqual(cloud_mock.call_count, 1)

        self.assertEqual(search.hybrid_search(self.store, "游戏开发", use_vector=False)["total"], 0)
        self.assertEqual(search.hybrid_search(self.store, "", note_state="skipped")["total"], 1)

        # 2) 安全护栏：带外部 URL 的收藏（例如 target: https://example.org/target），即使模型误输出 skip_card: true 也不得跳过
        bad_skip = llm.LLMResult(
            "---\ntitle_zh: \"工具主页\"\ncontent_type: resource\nskip_card: true\n"
            "skip_reason: \"太短了\"\nsummary: \"包含一个工具主页链接\"\ntags:\n  - 工具\nentities: []\n---\n\n## 说明\n\n保留外链资源。\n",
            "mock",
            "model",
        )
        with patch.object(compiler, "call_cloud_llm", return_value=bad_skip):
            guarded = compiler.compile_entry(self.store, "target", force=True, compute_embeddings=False)
        self.assertEqual(guarded["state"], "done")
        self.assertEqual(search.hybrid_search(self.store, "工具主页", use_vector=False)["total"], 1)
