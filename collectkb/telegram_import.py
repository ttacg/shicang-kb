from __future__ import annotations

import json
from pathlib import Path

from .extract import message_links


def import_export(store, path: Path) -> dict:
    """Import Desktop JSON independently from live Bot offset; never acknowledge live updates."""
    export = json.loads(path.read_text(encoding="utf-8-sig"))
    channels = export.get("chats", {}).get("list", []) if "chats" in export else [export]
    count = 0
    for chat in channels:
        chat_id = str(chat.get("id", "unknown"))
        for message in chat.get("messages", []):
            if message.get("type") != "message":
                continue
            text = message.get("text", "")
            entities = []
            if isinstance(text, list):
                for chunk in text:
                    if isinstance(chunk, dict) and chunk.get("href"):
                        entities.append({"url": chunk["href"]})
                text = "".join(c if isinstance(c, str) else c.get("text", "") for c in text)
            for entity in message.get("text_entities", []):
                if entity.get("href"):
                    entities.append({"url": entity["href"]})
            for pid, url in message_links({"text": text, "entities": entities}).items():
                store.add(url, source=f"telegram-export:{chat_id}:{message['id']}")
                # Preserve the entire exported message as source evidence without mixing live offset namespace.
                with store.connect() as db:
                    from .store import encode
                    db.execute("UPDATE sources SET kind='telegram-export',chat_id=?,message_id=? WHERE entry_id=? AND source_key=?",
                               (chat_id, message["id"], pid, f"telegram-export:{chat_id}:{message['id']}"))
                    db.execute("INSERT OR REPLACE INTO messages VALUES (?,?,?,?,?,?)", (chat_id, message["id"], -1, text, encode(message), None))
                store.reindex(pid)
                count += 1
    return {"links_seen": count, "note": "Deduplicated by X post ID. Run work to fetch queued content; live polling offset unchanged."}
