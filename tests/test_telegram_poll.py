"""Legacy Bot diagnosis uses real SDK serialization with synthetic HTTP responses."""
import json
import unittest
from unittest.mock import patch

from telegram.request import BaseRequest

from collectkb.diagnostics import bot_diagnosis


class FakeRequest(BaseRequest):
    def __init__(self, calls):
        self.calls = calls

    @property
    def read_timeout(self):
        return 45

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def do_request(self, url, method, request_data=None, **kwargs):
        name = url.rsplit("/", 1)[-1]
        self.calls.append(name)
        user = {"id": 999, "is_bot": True, "first_name": "Synthetic"}
        result = {
            "getMe": user,
            "getWebhookInfo": {"url": "", "has_custom_certificate": False, "pending_update_count": 3},
            "getChat": {"id": -100999, "type": "channel", "title": "Synthetic", "accent_color_id": 0, "max_reaction_count": 1},
            "getChatMember": {"user": user, "status": "creator", "is_anonymous": False},
        }[name]
        return 200, json.dumps({"ok": True, "result": result}).encode()


class DiagnosisTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_update_consumption_or_webhook_mutation(self):
        calls = []
        with patch("collectkb.diagnostics.token", return_value="999:synthetic_non_secret_token"), \
             patch("collectkb.diagnostics.channel", return_value="-100999"), \
             patch("collectkb.diagnostics.settings", return_value={}), \
             patch("telegram.request.HTTPXRequest", side_effect=lambda **kw: FakeRequest(calls)):
            result = await bot_diagnosis()
        self.assertEqual(calls, ["getMe", "getWebhookInfo", "getChat", "getChatMember"])
        self.assertEqual(result["pending_update_count"], 3)
        self.assertFalse(result["updates_consumed"])
