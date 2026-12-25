"""Legacy Bot read-only diagnosis. Never calls getUpdates/deleteWebhook/setWebhook."""
import logging
import os

from .config import token, channel, settings


async def bot_diagnosis() -> dict:
    from telegram import Bot
    from telegram.request import HTTPXRequest
    for name in ("telegram", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    args = {"connect_timeout": 10, "read_timeout": 15}
    proxy = os.environ.get("COLLECTKB_TELEGRAM_PROXY") or settings().get("telegram_proxy")
    if proxy:
        args["proxy"] = proxy
    async with Bot(token(), request=HTTPXRequest(**args)) as bot:
        webhook = await bot.get_webhook_info()
        chat = channel()
        chat = await bot.get_chat(int(chat) if chat.lstrip("-").isdigit() else chat)
        member = await bot.get_chat_member(chat.id, bot.id)
        return {"webhook_active": bool(webhook.url), "pending_update_count": webhook.pending_update_count,
                "allowed_updates": webhook.allowed_updates, "chat_type": chat.type,
                "bot_membership": member.status, "updates_consumed": False,
                "note": "此检查不能读取频道历史，也不能证明过去没有其他消费者"}
