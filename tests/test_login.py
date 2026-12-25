"""A revoked or expired session must be recoverable from login.cmd alone."""
import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from telethon.errors import SessionPasswordNeededError

from collectkb.mtproto import login


class _FakeLoginClient:
    def __init__(self, authorized=False, needs_password=False):
        self.authorized = authorized
        self.needs_password = needs_password
        self.calls = []
        self.session = SimpleNamespace(save=lambda: 'saved-session')

    async def connect(self):
        self.calls.append('connect')

    async def is_user_authorized(self):
        return self.authorized

    async def send_code_request(self, phone):
        self.calls.append(('send_code', phone))

    async def sign_in(self, **kwargs):
        self.calls.append(('sign_in', kwargs))
        if 'password' in kwargs:
            self.authorized = True
        elif self.needs_password:
            raise SessionPasswordNeededError(request=None)
        else:
            self.authorized = True

    async def get_me(self):
        if not self.authorized:
            raise ConnectionError('not authorized')
        return SimpleNamespace(id=1, bot=False)

    async def disconnect(self):
        self.calls.append('disconnect')


class LoginRecoveryTests(unittest.IsolatedAsyncioTestCase):
    def _patches(self, factory):
        return [
            patch('collectkb.mtproto.make_client', side_effect=factory),
            patch('collectkb.mtproto.CollectorLock', lambda *a, **k: contextlib.nullcontext()),
            patch('collectkb.mtproto.save_encrypted'),
            patch('collectkb.mtproto.resolve_channel', AsyncMock(return_value=(object(), '-100123'))),
        ]

    async def _login(self, factory, secrets):
        patches = self._patches(factory)
        patches.append(patch('collectkb.mtproto.getpass.getpass', side_effect=secrets))
        with contextlib.ExitStack() as stack:
            for item in patches:
                stack.enter_context(item)
            await login()

    async def test_an_authorized_session_does_not_ask_for_a_code(self):
        client = _FakeLoginClient(authorized=True)
        await self._login(lambda session_string=None: client, [])
        self.assertNotIn('send_code', [call[0] if isinstance(call, tuple) else call for call in client.calls])

    async def test_a_revoked_session_restarts_from_an_empty_session(self):
        first = _FakeLoginClient(authorized=False)
        second = _FakeLoginClient(authorized=False)
        created = []

        def factory(session_string=None):
            created.append(session_string)
            return first if len(created) == 1 else second

        await self._login(factory, ['+10000000000', '12345'])

        # The dead auth key must not be reused; a new session lets Telegram issue one.
        self.assertEqual(created, [None, ''])
        self.assertIn('disconnect', first.calls)
        self.assertIn(('send_code', '+10000000000'), second.calls)
        self.assertIn(('sign_in', {'phone': '+10000000000', 'code': '12345'}), second.calls)

    async def test_two_step_password_is_asked_only_when_telegram_requires_it(self):
        first = _FakeLoginClient(authorized=False)
        second = _FakeLoginClient(authorized=False, needs_password=True)
        created = []

        def factory(session_string=None):
            created.append(session_string)
            return first if len(created) == 1 else second

        await self._login(factory, ['+10000000000', '12345', 'secret'])

        self.assertIn(('sign_in', {'password': 'secret'}), second.calls)
