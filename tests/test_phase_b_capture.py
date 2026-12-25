"""Phase B 回归测试：通用网页/GitHub 抓取、SSRF 防护、统一入库、附注与来源一致性。"""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi.testclient import TestClient

from collectkb import compiler, web
from collectkb.hybrid_search import classify_source_kind, hybrid_search, index_entry
from collectkb.store import MAX_BODY_ATTEMPTS, Store
from collectkb.web_fetch import (
    MAX_WEB_BYTES,
    WebFetchError,
    canonicalize_url,
    fetch_github_repo,
    fetch_webpage,
    is_douyin_url,
    parse_github_repo,
    sanitize_url_for_log,
)


def _mock_global_dns(*args, **kwargs):
    return [(2, 1, 6, "", ("93.184.216.34", 443))]


class TestWebFetchAndSecurity(unittest.TestCase):
    def test_url_helpers_and_tracking_strip(self):
        self.assertEqual(
            canonicalize_url("https://Example.COM/post?utm_source=x&id=42&fbclid=abc#section"),
            "https://example.com/post?id=42",
        )
        self.assertEqual(
            canonicalize_url("https://github.com/Owner/Repo.git/"),
            "https://github.com/Owner/Repo",
        )
        self.assertEqual(parse_github_repo("https://github.com/OpenAI/Whisper/"), ("OpenAI", "Whisper"))
        self.assertIsNone(parse_github_repo("https://github.com/OpenAI/Whisper/issues/1"))
        self.assertIsNone(parse_github_repo("https://github.com/topics/ai"))
        self.assertTrue(is_douyin_url("https://v.douyin.com/abc123/"))
        self.assertFalse(is_douyin_url("https://example.com/?ref=douyin.com"))
        self.assertEqual(
            sanitize_url_for_log("https://example.com/doc?token=secret123&sig=xyz#top"),
            "https://example.com/doc",
        )

    def test_ssrf_redirect_and_size_and_mime_guards(self):
        # 1. 重定向至内网地址必须拒绝
        def redirect_internal(req: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"location": "http://127.0.0.1:8765/api/status"})

        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns):
            with self.assertRaises(WebFetchError) as ctx:
                fetch_webpage("https://example.com/start", transport=httpx.MockTransport(redirect_internal))
        self.assertFalse(ctx.exception.retryable)

        # 2. 非文本二进制 MIME 必须拒绝
        def binary_resp(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "application/octet-stream"}, content=b"\x00\x01\x02")

        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns):
            with self.assertRaises(WebFetchError) as ctx2:
                fetch_webpage("https://example.com/file.bin", transport=httpx.MockTransport(binary_resp))
            self.assertFalse(ctx2.exception.retryable)

        # 3. 超过 4MB 响应必须中止
        def huge_resp(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"a" * (MAX_WEB_BYTES + 1024),
            )

        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns):
            with self.assertRaises(WebFetchError) as ctx3:
                fetch_webpage("https://example.com/huge", transport=httpx.MockTransport(huge_resp))
            self.assertFalse(ctx3.exception.retryable)

    def test_github_repo_fetch_and_private_reject_and_token_scoping(self):
        seen_auth: list[tuple[str, str | None]] = []

        def ok_handler(req: httpx.Request) -> httpx.Response:
            seen_auth.append((req.url.host, req.headers.get("authorization")))
            if req.url.path == "/repos/acme/cool-tool":
                return httpx.Response(
                    200,
                    json={
                        "full_name": "acme/cool-tool",
                        "description": "Fast local helper",
                        "stargazers_count": 1234,
                        "forks_count": 56,
                        "language": "Python",
                        "topics": ["cli", "agent"],
                        "license": {"spdx_id": "MIT"},
                        "pushed_at": "2026-12-20T00:00:00Z",
                        "private": False,
                    },
                )
            if req.url.path == "/repos/acme/cool-tool/readme":
                return httpx.Response(200, text="# Cool Tool\n\n" + ("usage line\n" * 2000))
            return httpx.Response(404)

        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns), \
             mock.patch.dict("os.environ", {"GITHUB_TOKEN": "ghp_secret_test"}):
            content, attempts = fetch_github_repo(
                "https://github.com/acme/cool-tool",
                transport=httpx.MockTransport(ok_handler),
            )
        self.assertEqual(content["provider"], "GitHub")
        self.assertEqual(content["completeness"], "api_text_available")
        self.assertTrue(content["truncated"])
        self.assertIn("ghp_secret_test", json.dumps(seen_auth))
        self.assertNotIn("ghp_secret_test", json.dumps(attempts))
        self.assertEqual(content["github"]["stars"], 1234)

        # 私有仓库必须拒绝
        def private_handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"full_name": "acme/secret", "private": True})

        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns):
            with self.assertRaises(WebFetchError) as ctx:
                fetch_github_repo("https://github.com/acme/secret", transport=httpx.MockTransport(private_handler))
            self.assertFalse(ctx.exception.retryable)

        # 跨主机跳转不得携带 Authorization
        cross_auth: list[tuple[str, str | None]] = []

        def cross_redirect(req: httpx.Request) -> httpx.Response:
            cross_auth.append((req.url.host, req.headers.get("authorization")))
            if req.url.host == "api.github.com":
                return httpx.Response(302, headers={"location": "https://other.example.com/repo"})
            return httpx.Response(200, headers={"content-type": "application/json"}, json={"full_name": "a/b"})

        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns), \
             mock.patch.dict("os.environ", {"GITHUB_TOKEN": "ghp_never_leak"}):
            fetch_github_repo("https://github.com/a/b", transport=httpx.MockTransport(cross_redirect))
        self.assertEqual(cross_auth[0], ("api.github.com", "Bearer ghp_never_leak"))
        self.assertEqual(cross_auth[1], ("other.example.com", None))

    def test_webpage_extraction_and_short_js_page_metadata_only(self):
        long_html = """
        <html><head><title>Ignored Title</title>
        <meta property="og:title" content="Agent Workflow Guide">
        <meta name="description" content="Practical notes for local agents">
        </head><body>
        <nav>Menu Home About</nav>
        <article>
          <h1>Overview</h1>
          <p>This is a detailed article about building lightweight personal knowledge tools with zero heavy middleware and reliable local search.</p>
          <ul><li>Fast SQLite storage</li><li>Local vector ranking</li></ul>
          <pre>def run():\n    return 42</pre>
        </article>
        <footer>Copyright 2026</footer>
        <script>alert('noise')</script>
        </body></html>
        """

        def ok_html(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=long_html)

        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns):
            content, _ = fetch_webpage("https://blog.example.com/guide?utm_source=hn", transport=httpx.MockTransport(ok_html))
        self.assertEqual(content["title"], "Agent Workflow Guide")
        self.assertEqual(content["completeness"], "api_text_available")
        self.assertIn("Fast SQLite storage", content["text"])
        self.assertIn("def run():", content["text"])
        self.assertNotIn("Menu Home About", content["text"])
        self.assertNotIn("alert('noise')", content["text"])

        # JS 短页面应返回 metadata_only（避免 jobs 无限重试）
        short_html = "<html><head><title>SPA App</title><meta name='description' content='JS rendered page'></head><body><div id='root'></div></body></html>"

        def short_resp(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "text/html"}, text=short_html)

        with mock.patch("collectkb.media.socket.getaddrinfo", _mock_global_dns):
            short_content, _ = fetch_webpage("https://spa.example.com/app", transport=httpx.MockTransport(short_resp))
        self.assertEqual(short_content["completeness"], "metadata_only")
        self.assertTrue(short_content["warnings"])


class TestPhaseBStoreCompilerSearchWeb(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "knowledge.sqlite3"
        self.store = Store(self.db_path)

    def test_legacy_link_dedupe_and_transaction_safe_add_url(self):
        legacy_url = "https://example.com/article?id=7&utm_source=telegram"
        legacy_pid = "link:" + hashlib.sha256(legacy_url.encode()).hexdigest()[:24]
        with self.store.connect() as db:
            self.store.create_local(db, legacy_pid, legacy_url, "old body", "tg:1:1")
            # 在同一写事务内调用 _add_url 不能死锁，且应命中历史 legacy_pid
            pid, kind, created = self.store._add_url(
                db,
                "https://example.com/article?id=7",
                note="新增附注：重点看第三节",
                source="web_capture",
            )
        self.assertEqual(pid, legacy_pid)
        self.assertEqual(kind, "external")
        self.assertFalse(created)

    def test_refresh_failure_keeps_ready_and_retry_limit(self):
        pid = self.store.add_url("https://example.com/doc")
        self.store.claim(pid)
        self.store.finish(
            pid,
            {"url": "https://example.com/doc", "title": "Doc", "text": "Valid body", "warnings": [], "completeness": "api_text_available", "provider": "WebFetch"},
            [],
        )
        self.assertEqual(self.store.get(pid)["state"], "ready")

        # 刷新失败应保留 ready 与旧正文
        self.store.add_url("https://example.com/doc", refresh=True)
        self.store.claim(pid)
        self.store.finish(pid, None, [], "TimeoutError", retryable=True)
        entry = self.store.get(pid)
        self.assertEqual(entry["state"], "ready")
        self.assertEqual(entry["content"]["text"], "Valid body")

        # 连续失败达到 MAX_BODY_ATTEMPTS 后应置为 failed，不再无限退避
        pid2 = self.store.add_url("https://example.com/broken")
        for _ in range(MAX_BODY_ATTEMPTS):
            with self.store.connect() as db:
                db.execute("UPDATE jobs SET next_at=0 WHERE entry_id=?", (pid2,))
            self.store.claim(pid2)
            self.store.finish(pid2, None, [], "temporary error", retryable=True)
        with self.store.connect() as db:
            jstate = db.execute("SELECT state FROM jobs WHERE entry_id=?", (pid2,)).fetchone()[0]
        self.assertEqual(jstate, "failed")

    def test_manual_note_skip_guard_and_annotations_in_material_and_search(self):
        note_id = self.store.add_note("短灵感", "先展示结果，再解释过程。", privacy="local_only")
        with self.store.connect() as db:
            entry = dict(db.execute("SELECT * FROM entries WHERE id=?", (note_id,)).fetchone())
            self.assertFalse(compiler._can_skip_card(db, entry))
            priv = db.execute("SELECT privacy FROM notes WHERE entry_id=?", (note_id,)).fetchone()[0]
            self.assertEqual(priv, "local_only")

        # Telegram 以 URL 开头的附注 + Web annotations 必须进入编译素材与检索索引
        pid = self.store.add_url("https://example.com/post", note="手写关键批注 XYZTOKEN")
        with self.store.connect() as db:
            db.execute("INSERT INTO messages VALUES ('-1001', 9, 1, 'https://example.com/post 这篇适合做音频系统', '{}', '')")
            db.execute("INSERT INTO sources VALUES (?, 'tg:-1001:9', 'telegram', '-1001', 9, '', 1, 0)", (pid,))
        self.store.finish(
            pid,
            {"url": "https://example.com/post", "title": "Post", "text": "Original article body", "warnings": [], "completeness": "api_text_available", "provider": "WebFetch"},
            [],
        )
        with self.store.connect() as db:
            _, mat, _ = compiler.build_compile_material(db, pid)
        self.assertIn("这篇适合做音频系统", mat)
        self.assertIn("手写关键批注 XYZTOKEN", mat)
        index_entry(self.store, pid, compute_embeddings=False)
        hits = hybrid_search(self.store, "XYZTOKEN", use_vector=False)
        self.assertEqual([r["id"] for r in hits["results"]], [pid])

    def test_source_filter_consistency(self):
        x_id = self.store.add("https://x.com/user/status/123456789")
        dy_id = self.store.add_url("https://v.douyin.com/xyz/")
        web_id = self.store.add_url("https://example.com/page?ref=douyin.com")
        note_id = self.store.add_note("随记", "一条测试笔记")

        for pid, expected in [
            (x_id, "x"),
            (dy_id, "douyin"),
            (web_id, "external"),
            (note_id, "note"),
        ]:
            self.assertEqual(classify_source_kind(pid, self.store.get(pid)["url"]), expected)
            res = hybrid_search(self.store, "", source=expected, use_vector=False)
            self.assertEqual([r["id"] for r in res["results"]], [pid])

    def test_web_quick_capture_and_retry_dispatch(self):
        app = web.create_app(store=self.store, background=False, collector=False)
        client = TestClient(app)
        headers = {"X-CollectKB-Token": app.state.csrf}

        # 无 CSRF 拒绝
        r403 = client.post("/api/capture", json={"mode": "note", "text": "no csrf"})
        self.assertEqual(r403.status_code, 403)

        # 保存纯文本笔记（含隐私）
        r_note = client.post(
            "/api/capture",
            headers=headers,
            json={"mode": "note", "title": "测试笔记", "text": "本地灵感正文", "privacy": "local_only"},
        )
        self.assertEqual(r_note.status_code, 200)
        nid = r_note.json()["id"]
        self.assertTrue(nid.startswith("note:"))
        detail_html = client.get(f"/collection/{nid}").text
        self.assertIn("测试笔记", detail_html)

        # 首页包含快速收录按钮与弹窗
        home_html = client.get("/").text
        self.assertIn("open-capture", home_html)
        self.assertIn("bookmarklet-code", home_html)

        # 拒绝收录内网 URL
        r_ssrf = client.post("/api/capture", headers=headers, json={"mode": "url", "url": "http://127.0.0.1:8765/status"})
        self.assertEqual(r_ssrf.status_code, 400)

        # 笔记重试走编译队列
        r_retry = client.post(f"/api/collection/{nid}/retry", headers=headers)
        self.assertEqual(r_retry.status_code, 200)
        self.assertEqual(r_retry.json()["kind"], "compile")


if __name__ == "__main__":
    unittest.main()
