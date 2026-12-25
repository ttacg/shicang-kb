"""拾藏 V5 命令行入口。"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

from .config import ROOT, configure, data_dir
from .store import Store


def output(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="拾藏 Shicang · 本地个人多媒体收藏与 AI 知识检索")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("configure", help="本机配置 Telegram API 和频道；登录请用 login")
    commands.add_parser("login", help="在本机配置 API 并完成 Telegram 账号验证")
    commands.add_parser("doctor", help="只读检查旧 Bot 权限/webhook")

    p = commands.add_parser("collect", help="频道历史同步 + 持久化正文队列")
    p.add_argument("--once", action="store_true")

    p = commands.add_parser("add", help="直接归档一条公开链接（X / GitHub / 通用网页 / 抖音）")
    p.add_argument("url")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--conversation", action="store_true")
    p.add_argument("--note", default="", help="附加个人说明")

    p = commands.add_parser("work", help="处理到期的正文抓取任务")
    p.add_argument("--limit", type=int, default=100)

    p = commands.add_parser("retry", help="重新排期一条收藏")
    p.add_argument("id")

    p = commands.add_parser("search", help="V5 混合语义 + 全文检索")
    p.add_argument("query", nargs="?", default="")
    p.add_argument("--type", dest="content_type")
    p.add_argument("--tag")
    p.add_argument("--source")
    p.add_argument("--limit", type=int, default=10)

    p = commands.add_parser("read", help="读取收藏详情")
    p.add_argument("id")
    p.add_argument("--raw", action="store_true")

    p = commands.add_parser("compile", help="使用云端 DeepSeek 编译整理知识笔记")
    p.add_argument("--id", dest="entry_id", help="仅编译指定收藏 ID")
    p.add_argument("--limit", type=int, default=10, help="本次最多编译多少条待处理收藏")
    p.add_argument("--force", action="store_true", help="强制重新编译已有笔记")
    p.add_argument("--ignore-limits", action="store_true", help="临时跳过手工配置的每日软上限（默认不限）")

    p = commands.add_parser("embed", help="重建或补齐混合检索分块与本地向量索引")
    p.add_argument("--missing", action="store_true", help="仅补齐缺少向量的收藏")
    p.add_argument("--no-vectors", action="store_true", help="仅更新 FTS5 文本分块")

    p = commands.add_parser("compact", help="清理历史重复 message_versions 与已退役旧派生表并压缩库空间")

    p = commands.add_parser("scout", help="运行拾藏雷达（GitHub + Hacker News 发现收件箱）")
    p.add_argument("--no-llm", action="store_true", help="仅使用本地向量与关键词排序，不调用云端")
    p.add_argument("--limit", type=int, default=8, help="本轮最多写入收件箱的推荐条数")

    p = commands.add_parser("reasr", help="用保留的压缩音轨重新识别语音，不重新下载视频")
    p.add_argument("id")

    commands.add_parser("status", help="查看归档、编译、索引与模型用量状态")
    commands.add_parser("reindex", help="重建全库 FTS5 与混合检索分块")
    commands.add_parser("mcp", help="启动 V5 极简 3 工具只读 MCP 服务（stdio）")

    p = commands.add_parser("demo", help="在完全隔离的临时目录启动离线 Demo（无需 API Key 或 Telegram）")
    p.add_argument("--port", type=int, default=8766, help="Demo 服务端口（默认 8766，避免与 8765 正式服务冲突）")
    p.add_argument("--dir", type=Path, default=None, help="Demo 独立数据目录（默认 data/demo）")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--reset", action="store_true", help="重置 Demo 示例数据")

    p = commands.add_parser("serve", help="启动网页、采集、媒体处理与知识整理服务")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--no-collector", action="store_true")

    p = commands.add_parser("backup", help="在线备份数据库")
    p.add_argument("destination", nargs="?")
    p = commands.add_parser("backup-media", help="备份数据库与原始媒体并生成校验清单")
    p.add_argument("destination", nargs="?")
    p = commands.add_parser("restore-media", help="校验并恢复媒体备份到新目录")
    p.add_argument("backup", type=Path)
    p.add_argument("destination", type=Path)
    p = commands.add_parser("export", help="导出全库 JSONL")
    p.add_argument("destination", nargs="?")
    p = commands.add_parser("import-telegram", help="导入 Telegram Desktop JSON 导出")
    p.add_argument("file", type=Path)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)

    try:
        if args.command == "configure":
            configure()
            return
        if args.command == "login":
            try:
                import telethon  # noqa: F401
            except ModuleNotFoundError:
                print('Error: 缺少可选依赖 Telethon。请先运行 pip install -e ".[telegram]"。', file=sys.stderr)
                raise SystemExit(1)
            configure()
            from .mtproto import login
            asyncio.run(login())
            return
        if args.command == "doctor":
            try:
                import telegram  # noqa: F401
            except ModuleNotFoundError:
                print('Error: 缺少可选依赖 python-telegram-bot。请先运行 pip install -e ".[telegram]"。', file=sys.stderr)
                raise SystemExit(1)
            from .diagnostics import bot_diagnosis
            output(asyncio.run(bot_diagnosis()))
            return
        if args.command == "mcp":
            from .mcp_server import mcp
            mcp.run(transport="stdio")
            return
        if args.command == "demo":
            import os
            from .demo import seed_demo_store
            from .web import serve

            demo_dir = (args.dir or (data_dir() / "demo")).resolve()
            prev_shicang = os.environ.get("SHICANG_DATA_DIR")
            prev_collectkb = os.environ.get("COLLECTKB_DATA_DIR")
            os.environ["SHICANG_DATA_DIR"] = str(demo_dir)
            os.environ["COLLECTKB_DATA_DIR"] = str(demo_dir)
            try:
                demo_store = seed_demo_store(demo_dir, reset=args.reset)
                serve(
                    demo_store,
                    open_browser=not args.no_browser,
                    collector=False,
                    port=args.port,
                    background=False,
                    title="拾藏 Demo（完全隔离离线示例）",
                )
            finally:
                if prev_shicang is None:
                    os.environ.pop("SHICANG_DATA_DIR", None)
                else:
                    os.environ["SHICANG_DATA_DIR"] = prev_shicang
                if prev_collectkb is None:
                    os.environ.pop("COLLECTKB_DATA_DIR", None)
                else:
                    os.environ["COLLECTKB_DATA_DIR"] = prev_collectkb
            return

        store = Store(data_dir() / "knowledge.sqlite3")
        if args.command == "serve":
            from .web import serve
            serve(store, not args.no_browser, not args.no_collector)
        elif args.command == "search":
            from .hybrid_search import hybrid_search
            output(hybrid_search(store, args.query, content_type=args.content_type, tag=args.tag, source=args.source, limit=args.limit))
        elif args.command == "read":
            output(store.get(args.id, args.raw))
        elif args.command == "compile":
            from .compiler import compile_entry, queue_pending_entries
            from .v5_schema import VISIBLE_ENTRY_SQL
            if args.entry_id:
                output(compile_entry(store, args.entry_id, force=args.force, ignore_limits=args.ignore_limits))
            else:
                queue_pending_entries(store)
                with store.connect() as db:
                    if args.force:
                        ids = [
                            r[0]
                            for r in db.execute(
                                f"SELECT e.id FROM entries e WHERE {VISIBLE_ENTRY_SQL} ORDER BY e.created DESC LIMIT ?",
                                (args.limit,),
                            )
                        ]
                    else:
                        ids = [
                            r[0]
                            for r in db.execute(
                                f"""SELECT e.id FROM entries e LEFT JOIN notes n ON n.entry_id=e.id
                                    WHERE {VISIBLE_ENTRY_SQL}
                                      AND COALESCE(n.state,'pending') NOT IN ('done','skipped')
                                    ORDER BY e.created DESC LIMIT ?""",
                                (args.limit,),
                            )
                        ]
                results = []
                for eid in ids:
                    res = compile_entry(store, eid, force=args.force, ignore_limits=args.ignore_limits)
                    results.append(res)
                    reason = res.get("reason", "")
                    detail = {"already_running": "正在编译", "lease_lost": "租约已失效",
                              "up_to_date": "笔记已是最新", "cloud_unavailable": "云端暂不可用",
                              "hidden_or_alias": "已隐藏或重定向，跳过"}.get(reason)
                    summary_msg = detail or res.get("skip_reason") or res.get("title_zh") or res.get("error", "")
                    print(f"[{len(results)}/{len(ids)}] {eid} -> {res.get('state') or 'skipped'} {summary_msg}", flush=True)
                output({
                    "processed": len(results),
                    "done": sum(1 for x in results if x.get("state") == "done"),
                    "skipped": sum(1 for x in results if x.get("state") == "skipped"),
                })
        elif args.command == "embed":
            from .hybrid_search import index_all
            output(index_all(store, compute_embeddings=not args.no_vectors, only_missing=args.missing))
        elif args.command == "compact":
            output(store.compact_legacy_data())
        elif args.command == "scout":
            from .scout import run_scout
            output(run_scout(store, manual=True, use_llm=not args.no_llm, max_items=args.limit))
        elif args.command == "status":
            from .compiler import compile_status
            from .hybrid_search import index_stats
            from .llm_client import cloud_llm_status, usage_summary
            llm_info = cloud_llm_status()
            output({
                "archive": store.status(),
                "compile": compile_status(store),
                "index": index_stats(store),
                "llm": {"provider": llm_info.get("provider"), "opencode": llm_info, "usage": usage_summary(store)},
            })
        elif args.command == "reindex":
            from .hybrid_search import index_all
            output(index_all(store, compute_embeddings=True, only_missing=False))
        elif args.command == "reasr":
            output(store.queue_reasr(args.id))
        elif args.command == "backup-media":
            from .media_backup import backup_media
            destination = Path(args.destination) if args.destination else ROOT / "backups" / (time.strftime("%Y%m%d-%H%M%S") + "-media")
            output(backup_media(store, destination))
        elif args.command == "restore-media":
            from .media_backup import restore_media
            output(restore_media(args.backup, args.destination))
        elif args.command == "collect":
            from logging.handlers import RotatingFileHandler
            handler = RotatingFileHandler(store.path.parent / "collector.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logging.getLogger("collectkb").addHandler(handler)
            from .collector import collect
            asyncio.run(collect(store, args.once))
        elif args.command in {"add", "work"}:
            from .collector import CollectorLock
            from .fetch import process_one
            if args.command == "add":
                pid = store.add_url(args.url, note=args.note, refresh=args.refresh)
                try:
                    with CollectorLock(store.path.parent, "body-worker.lock"):
                        store.recover_jobs()
                        process_one(store, conversation=args.conversation, pid=pid)
                except RuntimeError:
                    # 后台 Web 正文 worker 已在运行，仅入队由其自动完成抓取。
                    pass
                output(store.get(pid))
            else:
                with CollectorLock(store.path.parent, "body-worker.lock"):
                    store.recover_jobs()
                    count = 0
                    for _ in range(args.limit):
                        if not process_one(store):
                            break
                        count += 1
                    output({"processed": count, **store.status()})
        elif args.command == "retry":
            entry = store.get(args.id)
            eid = entry["id"]
            if eid.startswith("note:"):
                from .compiler import queue_entry_compile
                queue_entry_compile(store, eid, priority=True)
                output({"queued": eid, "kind": "compile"})
            elif entry.get("url"):
                store.add_url(entry["url"], refresh=True)
                output({"queued": eid, "kind": "body"})
            else:
                store.retry_media(eid)
                output({"queued": eid, "kind": "media"})
        elif args.command in {"backup", "export"}:
            suffix = ".sqlite3" if args.command == "backup" else ".jsonl"
            destination = Path(args.destination) if args.destination else ROOT / "backups" / (time.strftime("%Y%m%d-%H%M%S") + suffix)
            destination.parent.mkdir(parents=True, exist_ok=True)
            getattr(store, args.command)(destination)
            output({"saved": str(destination.resolve())})
        elif args.command == "import-telegram":
            from .telegram_import import import_export
            output(import_export(store, args.file))
    except KeyboardInterrupt:
        print("已停止。", file=sys.stderr)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
