from __future__ import annotations

import base64
import ctypes
import getpass
import json
import os
import secrets
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    raw = os.environ.get("SHICANG_DATA_DIR") or os.environ.get("COLLECTKB_DATA_DIR")
    return Path(raw).resolve() if raw else (ROOT / "data").resolve()


def config_dir() -> Path:
    raw = os.environ.get("SHICANG_CONFIG_DIR")
    return Path(raw).resolve() if raw else (ROOT / "config").resolve()


def settings() -> dict:
    path = config_dir() / "local.json"
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def dpapi(data: bytes, protect: bool) -> bytes:
    if os.name != "nt":
        raise RuntimeError("DPAPI requires Windows; use environment variables or restricted secret files on other systems")
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]

    buf = ctypes.create_string_buffer(data)
    src = Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)))
    out = Blob()
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    fn = crypt.CryptProtectData if protect else crypt.CryptUnprotectData
    fn.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    fn.restype = wintypes.BOOL
    if not fn(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(out)):
        raise RuntimeError("Windows DPAPI failed for this user account")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.LocalFree.argtypes = [ctypes.c_void_p]
        kernel.LocalFree(ctypes.cast(out.pbData, ctypes.c_void_p))


def _secret_path(folder: Path, name: str) -> Path:
    """在非 Windows 环境将 *.dpapi 文件名映射为受限明文 *.secret 文件。"""
    stem = name[:-6] if name.endswith(".dpapi") else name
    return folder / f"{stem}.secret"


def _write_restricted_secret(path: Path, value: str) -> None:
    """在 POSIX 环境以 0700 目录 + 独占 0600 临时文件原子写入凭证，拒绝符号链接。"""
    folder = path.parent
    folder.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(folder, 0o700)
    except OSError:
        pass
    if path.is_symlink():
        raise RuntimeError(f"Refusing to overwrite symlinked secret file: {path.name}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    tmp_path = folder / f".{path.name}.{secrets.token_hex(8)}.tmp"
    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(value)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_restricted_secret(path: Path) -> str | None:
    """读取受限凭证文件，拒绝符号链接。"""
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink():
        raise RuntimeError(f"Refusing to read symlinked secret file: {path.name}")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise RuntimeError(f"Secret path is not a regular file: {path.name}")
    return path.read_text(encoding="utf-8")


def save_encrypted(name: str, value: str) -> None:
    """保存凭证：Windows 使用当前用户 DPAPI；其他平台写入 0600 受限文件（明文，建议优先使用环境变量）。"""
    folder = config_dir()
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        path = folder / name
        # Replace only after encryption and a complete write. A crash retains the previous session.
        temporary = path.with_suffix(".dpapi.tmp")
        temporary.write_bytes(base64.b64encode(dpapi(value.encode("utf-8"), True)))
        temporary.replace(path)
    else:
        _write_restricted_secret(_secret_path(folder, name), value)


def read_encrypted(name: str) -> str | None:
    """读取凭证：Windows 使用 DPAPI 解密；其他平台读取 0600 受限文件。"""
    folder = config_dir()
    if os.name == "nt":
        path = folder / name
        return dpapi(base64.b64decode(path.read_bytes()), False).decode("utf-8") if path.exists() else None
    return _read_restricted_secret(_secret_path(folder, name))


def token() -> str:
    if value := os.environ.get("TELEGRAM_BOT_TOKEN"):
        return value.strip()
    saved = read_encrypted("telegram-token.dpapi")
    if saved:
        return saved.strip()
    raise RuntimeError("Telegram token not configured. Set TELEGRAM_BOT_TOKEN or run configure.")


def channel() -> str:
    value = str(os.environ.get("TELEGRAM_CHANNEL_ID") or settings().get("channel_id", "")).strip()
    if not value:
        raise RuntimeError("Telegram channel not configured. Set TELEGRAM_CHANNEL_ID or run configure.")
    return value


def configure_bot() -> None:
    import re
    secret = getpass.getpass("Telegram Bot Token (hidden, never logged): ").strip()
    if not re.fullmatch(r"\d+:[A-Za-z0-9_-]{20,}", secret):
        raise ValueError("Invalid token format; nothing saved")
    chat = input("Channel ID (-100...) or public @channel: ").strip()
    if not re.fullmatch(r"-100\d+|@[A-Za-z0-9_]{5,}", chat):
        raise ValueError("Use numeric -100... channel ID or @public_name")
    folder = config_dir()
    folder.mkdir(parents=True, exist_ok=True)
    save_encrypted("telegram-token.dpapi", secret)
    current = settings()
    current["channel_id"] = chat
    (folder / "local.json").write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    hint = "Windows-user-encrypted" if os.name == "nt" else "0600 restricted"
    print(f"Saved {hint} token and channel. Run shicang serve to collect.")


def api_credentials() -> tuple[int, str]:
    saved = (
        {}
        if os.environ.get("TELEGRAM_API_ID") and os.environ.get("TELEGRAM_API_HASH")
        else json.loads(read_encrypted("mtproto-credentials.dpapi") or "{}")
    )
    api_id = os.environ.get("TELEGRAM_API_ID") or saved.get("api_id")
    api_hash = os.environ.get("TELEGRAM_API_HASH") or saved.get("api_hash")
    if not api_id or not api_hash:
        raise RuntimeError("尚未配置 Telegram 账号。请设置环境变量或在本机运行 shicang login 完成首次配置和授权。")
    import re
    if not str(api_id).isdigit() or not re.fullmatch(r"[a-fA-F0-9]{32}", str(api_hash)):
        raise RuntimeError("API ID / Hash 格式不正确，请重新运行 shicang login")
    return int(api_id), str(api_hash)


def configure() -> None:
    import re
    print("首次配置：在 https://my.telegram.org 的 API development tools 获取你自己的 API ID / Hash。")
    print("不需要 Bot Token。不要将验证码、API Hash 或 Session 发到聊天。")
    try:
        api_credentials()
        configured = True
    except RuntimeError:
        configured = False
    if not configured or input("已有 API 配置，直接回车保留；输入 y 更换：").strip().lower() == "y":
        api_id = input("API ID：").strip()
        api_hash = getpass.getpass("API Hash（隐藏）：").strip()
        if not api_id.isdigit() or not re.fullmatch(r"[a-fA-F0-9]{32}", api_hash):
            raise RuntimeError("API 配置格式错误，未保存")
        save_encrypted("mtproto-credentials.dpapi", json.dumps({"api_id": int(api_id), "api_hash": api_hash}))
    current = settings()
    chat = input("收藏频道 ID (-100...) 或 @名称（回车保留现有）：").strip() or str(current.get("channel_id", ""))
    if not re.fullmatch(r"-100\d+|@[A-Za-z0-9_]{5,}", chat):
        raise RuntimeError("请填写频道数字 ID 或公开 @名称")
    current["channel_id"] = chat
    proxy = input("Telegram 代理 URL（如 socks5://127.0.0.1:7890；回车保留，输入 direct 直连）：").strip()
    if proxy:
        current["telegram_proxy"] = "" if proxy == "direct" else proxy
    # Validate proxy without echoing potentially sensitive credentials.
    from .mtproto import proxy_config
    proxy_config(os.environ.get("COLLECTKB_TELEGRAM_PROXY", current.get("telegram_proxy", "")))
    folder = config_dir()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "local.json").write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    if os.name == "nt":
        print("API 配置已使用 Windows 当前用户 DPAPI 加密保存，开始本机账号授权。")
    else:
        print("API 配置已以 0600 权限受限文件保存（明文，推荐生产环境使用环境变量），开始本机账号授权。")
