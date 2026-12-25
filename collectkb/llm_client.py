"""拾藏模型调用与额度保护客户端。

职责：
1. 支持三云端 Provider 显式切换（SHICANG_LLM_PROVIDER 或 config/local.json 的 llm_provider）：
   - openai-compatible：通用 OpenAI Chat Completions 兼容接口（OpenAI / OpenRouter / 硅基流动 / Ollama / LM Studio 等）。
   - deepseek-official：直连 DeepSeek 官方 API（默认 deepseek-flash），强制 trust_env=False 绕过代理，
     支持仅空闲时段半价编译、每日调用上限与月度预算硬保护。
   - opencode-go：使用本机已订阅的 OpenCode Go DeepSeek 模型（默认 deepseek-v4.1-flash）。
2. 绝不自动探测全局 OPENAI_API_KEY 来触发隐式上传；仅在显式配置 openai-compatible 后启用。
3. 对标记为仅本地（privacy='local_only'）或云端未配置时的条目，按需回退到本地 Ollama 模型。
4. 内置单并发温和限速、429/402 自动长退避，以及完整的 llm_usage 审计记录。
"""
from __future__ import annotations

import datetime
import json
import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx

from .config import read_encrypted, settings

log = logging.getLogger("collectkb.v5")

DEFAULT_OPENCODE_ENDPOINT = "https://opencode.ai/zen/go/v1/chat/completions"
DEFAULT_OPENCODE_MODEL = "deepseek-v4.1-flash"
DEFAULT_DEEPSEEK_ENDPOINT = "https://api.deepseek.com/v1/chat/completions"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEFAULT_OPENAI_COMPAT_ENDPOINT = "https://api.openai.com/v1/chat/completions"
DEFAULT_OPENAI_COMPAT_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_CHAT = "http://127.0.0.1:11434/api/chat"
DEFAULT_LOCAL_MODEL = "qwen3-vl:4b-instruct"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_THINKING_MODELS = frozenset({DEFAULT_DEEPSEEK_MODEL, DEFAULT_OPENCODE_MODEL,
                              "deepseek-v4-flash", "deepseek-v4-pro", "deepseek-v4.1-pro"})

_BJ_TZ = datetime.timezone(datetime.timedelta(hours=8))

# 2026-2027 中国法定节假日（放假段，空闲时段全天半价）
CN_HOLIDAYS = frozenset({
    # 2026
    "2026-01-01", "2026-01-02", "2026-01-03",
    "2026-02-15", "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19",
    "2026-02-20", "2026-02-21", "2026-02-22", "2026-02-23",
    "2026-04-04", "2026-04-05", "2026-04-06",
    "2026-05-01", "2026-05-02", "2026-05-03", "2026-05-04", "2026-05-05",
    "2026-06-19", "2026-06-20", "2026-06-21",
    "2026-09-25", "2026-09-26", "2026-09-27",
    "2026-10-01", "2026-10-02", "2026-10-03", "2026-10-04",
    "2026-10-05", "2026-10-06", "2026-10-07",
    # 2027
    "2027-01-01", "2027-01-02", "2027-01-03",
    "2027-02-05", "2027-02-06", "2027-02-07", "2027-02-08", "2027-02-09",
    "2027-02-10", "2027-02-11", "2027-02-12", "2027-02-13",
    "2027-04-04", "2027-04-05", "2027-04-06",
    "2027-05-01", "2027-05-02", "2027-05-03", "2027-05-04", "2027-05-05",
    "2027-06-09", "2027-06-10", "2027-06-11",
    "2027-09-15", "2027-09-16", "2027-09-17",
    "2027-10-01", "2027-10-02", "2027-10-03", "2027-10-04",
    "2027-10-05", "2027-10-06", "2027-10-07",
})

# DeepSeek 官方空闲时段单价（元 / 百万 tokens），高峰时段为 2 倍
_DEEPSEEK_OFFPEAK_PRICES_CNY = {
    "deepseek-flash": {"cache_hit": 0.02, "cache_miss": 1.0, "output": 4.0},
    "deepseek-v4-flash": {"cache_hit": 0.02, "cache_miss": 1.0, "output": 4.0},
    "deepseek-v4-pro": {"cache_hit": 0.15, "cache_miss": 4.5, "output": 13.5},
}

_KEY_LOCK = threading.Lock()
_CACHED_KEY: tuple[str, float, Path, Path] | None = None
_RATE_LOCK = threading.Lock()
_LAST_CLOUD_CALL = 0.0


class QuotaLimitError(RuntimeError):
    """达到每日额度软上限或服务端限流/配额异常，应长退避而不是密集重试。"""


class OffPeakDeferredError(QuotaLimitError):
    """当前处于工作日高峰时段，已按配置自动延后至空闲半价时段执行。"""

    def __init__(self, message: str, next_at: float):
        super().__init__(message)
        self.next_at = float(next_at)


class AuthUnavailableError(RuntimeError):
    """未找到有效的云端模型登录凭证。"""


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    list_cost: float = 0.0
    elapsed_s: float = 0.0
    billing_source: str = ""


def _opencode_paths() -> tuple[Path | None, Path | None]:
    """优先采用显式路径，其次从配置或环境变量指定的仓库推导，未配置时不猜测本机目录。"""
    cfg = settings()
    root = cfg.get("opencode_repo_dir") or os.environ.get("SHICANG_OPENCODE_REPO")
    cli = cfg.get("opencode_cli_path")
    data = cfg.get("opencode_data_dir")
    if root:
        repo = Path(root)
        cli = cli or repo / "dependencies/opencode/node_modules/@opencode/cli-windows-x64/bin/opencode.exe"
        data = data or repo / ".local/opencode-data"
    return Path(cli) if cli else None, Path(data) if data else None


def _resolve_opencode_key(force_refresh: bool = False) -> str:
    """在内存中读取 OpenCode Go 订阅密钥，绝不写入磁盘或日志。"""
    global _CACHED_KEY
    env_key = (os.environ.get("OPENCODE_API_KEY") or "").strip()
    if env_key:
        return env_key
    with _KEY_LOCK:
        now = time.monotonic()
        cli, xdg_data = _opencode_paths()
        if not cli or not xdg_data or not cli.is_file():
            raise AuthUnavailableError("未找到本机 OpenCode CLI，请检查 config/local.json 中的 opencode_repo_dir。")
        if (not force_refresh and _CACHED_KEY and _CACHED_KEY[2:] == (cli, xdg_data)
                and now - _CACHED_KEY[1] < 1800):
            return _CACHED_KEY[0]
        env = dict(os.environ, XDG_DATA_HOME=str(xdg_data))
        kwargs = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == "nt" else {}
        try:
            out = subprocess.check_output(
                [str(cli), "--standalone", "auth", "export", "opencode-go"],
                env=env,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
                **kwargs,
            )
            data = json.loads(out)
            item = data[0] if isinstance(data, list) and data else data
            if (
                not isinstance(item, dict)
                or item.get("integrationID") != "opencode-go"
                or not item.get("active")
                or not (item.get("value") or {}).get("key")
            ):
                raise AuthUnavailableError("OpenCode Go 登录凭证无效或未激活，请重新登录 OpenCode Go。")
            key = str(item["value"]["key"]).strip()
            _CACHED_KEY = (key, now, cli, xdg_data)
            return key
        except AuthUnavailableError:
            raise
        except Exception as exc:
            raise AuthUnavailableError(f"读取 OpenCode Go 登录状态失败（{type(exc).__name__}）") from None


def active_llm_provider() -> str:
    """返回显式配置的云端模型通道：openai-compatible、deepseek-official 或 opencode-go。

    为防止意外读取系统全局 OPENAI_API_KEY 静默上传私人收藏，未显式配置时维持默认 opencode-go；
    配置了未知值时直接报错，绝不静默回退到其他通道。
    """
    raw = str(os.environ.get("SHICANG_LLM_PROVIDER") or settings().get("llm_provider") or "").strip().lower()
    if not raw:
        return "opencode-go"
    if raw in ("deepseek", "deepseek-official", "deepseek_official", "official"):
        return "deepseek-official"
    if raw in ("openai", "openai-compatible", "openai_compatible", "custom"):
        return "openai-compatible"
    if raw in ("opencode", "opencode-go", "opencode_go"):
        return "opencode-go"
    raise AuthUnavailableError(
        f"不支持的 llm_provider: {raw!r}，可选值为 openai-compatible、deepseek-official 或 opencode-go。"
    )


def _normalize_chat_endpoint(raw: str) -> str:
    """规范化 OpenAI 兼容 Chat Completions 端点并执行基础安全校验。

    - 允许填写 base URL（如 https://api.openai.com/v1 或 https://openrouter.ai/api/v1/）或完整 /chat/completions；
    - 拒绝内嵌用户名/密码的 URL；
    - 非本机地址强制要求 HTTPS，防止明文传输 Bearer Token。
    """
    text = (raw or "").strip()
    if not text:
        raise AuthUnavailableError("未配置兼容 API 端点（llm_base_url / SHICANG_LLM_BASE_URL）。")
    parsed = urlsplit(text)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise AuthUnavailableError("兼容 API 端点必须是合法的 http(s) URL。")
    if parsed.username or parsed.password:
        raise AuthUnavailableError("兼容 API 端点禁止在 URL 中内嵌凭证，请改用 API Key 配置。")
    host = parsed.hostname.lower()
    if parsed.scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise AuthUnavailableError("非本机的 OpenAI 兼容 API 端点必须使用 HTTPS。")
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path = (path + "/chat/completions") if path else "/v1/chat/completions"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _sanitize_endpoint_display(raw: str) -> str:
    """去除查询参数与片段，安全展示端点地址。"""
    try:
        p = urlsplit((raw or "").strip())
        if not p.scheme or not p.hostname:
            return ""
        return urlunsplit((p.scheme, p.netloc, p.path, "", ""))
    except Exception:
        return ""


def _openai_compat_config() -> tuple[str, str]:
    """返回 (规范化 endpoint, model)。"""
    cfg = settings()
    raw_url = str(
        os.environ.get("SHICANG_LLM_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or cfg.get("llm_base_url")
        or DEFAULT_OPENAI_COMPAT_ENDPOINT
    ).strip()
    endpoint = _normalize_chat_endpoint(raw_url)
    model = str(
        os.environ.get("SHICANG_LLM_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or cfg.get("llm_model")
        or DEFAULT_OPENAI_COMPAT_MODEL
    ).strip()
    if not model:
        raise AuthUnavailableError("未配置兼容模型名称（llm_model / SHICANG_LLM_MODEL）。")
    return endpoint, model


def _resolve_openai_compat_key(endpoint: str) -> tuple[str, str]:
    """仅在 openai-compatible 通道下解析 API Key，返回 (key, source)。

    严禁读取或刷新 OpenCode CLI 密钥。
    """
    env_key = (os.environ.get("SHICANG_LLM_API_KEY") or "").strip()
    if env_key:
        return env_key, "env"
    oai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if oai_key:
        return oai_key, "openai_env"
    try:
        saved = (read_encrypted("llm-api-key.dpapi") or "").strip()
    except Exception:
        saved = ""
    if saved:
        return saved, "stored"
    host = (urlsplit(endpoint).hostname or "").lower()
    if host in _LOOPBACK_HOSTS and bool(settings().get("llm_api_key_optional", False)):
        return "", "loopback_no_key"
    raise AuthUnavailableError(
        "未配置 OpenAI 兼容 API Key（请设置 SHICANG_LLM_API_KEY 或 OPENAI_API_KEY，或本机网关启用 llm_api_key_optional）。"
    )


def is_deepseek_peak(now: float | datetime.datetime | None = None) -> tuple[bool, float]:
    """判定指定时刻是否处于 DeepSeek 官方工作日高峰时段。

    返回 (is_peak, next_offpeak_timestamp)：
    - 高峰时段：北京时间周一至周五 09:00-12:00、14:00-18:00，且非中国法定节假日。
    - 其余时段（含周末与法定节假日全天）均为空闲半价时段。
    """
    if isinstance(now, datetime.datetime):
        dt = now.astimezone(_BJ_TZ) if now.tzinfo else now.replace(tzinfo=_BJ_TZ)
    else:
        ts = time.time() if now is None else float(now)
        dt = datetime.datetime.fromtimestamp(ts, tz=_BJ_TZ)

    date_str = dt.strftime("%Y-%m-%d")
    is_workday = dt.isoweekday() <= 5 and date_str not in CN_HOLIDAYS
    if is_workday:
        if 9 <= dt.hour < 12:
            next_dt = dt.replace(hour=12, minute=0, second=5, microsecond=0)
            return True, next_dt.timestamp()
        if 14 <= dt.hour < 18:
            next_dt = dt.replace(hour=18, minute=0, second=5, microsecond=0)
            return True, next_dt.timestamp()
    return False, dt.timestamp()


def estimate_deepseek_cost_cny(
    model: str,
    cache_hit: int,
    cache_miss: int,
    output: int,
    is_peak: bool,
) -> float:
    """按 DeepSeek 官方价目估算单次调用人民币费用（元）。"""
    prices = _DEEPSEEK_OFFPEAK_PRICES_CNY.get(model) or _DEEPSEEK_OFFPEAK_PRICES_CNY["deepseek-flash"]
    mult = 2.0 if is_peak else 1.0
    cost = (
        max(0, int(cache_hit)) * prices["cache_hit"]
        + max(0, int(cache_miss)) * prices["cache_miss"]
        + max(0, int(output)) * prices["output"]
    ) * mult / 1_000_000.0
    return round(cost, 6)


def _resolve_deepseek_key() -> str:
    """读取 DeepSeek 官方 API 密钥（环境变量优先，其次本机 DPAPI 加密存储），绝不落盘明文。"""
    env_key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if env_key:
        return env_key
    try:
        saved = (read_encrypted("deepseek-api-key.dpapi") or "").strip()
    except Exception:
        saved = ""
    if saved:
        return saved
    raise AuthUnavailableError("未配置 DEEPSEEK_API_KEY 环境变量或加密凭证，无法调用 DeepSeek 官方 API。")


def opencode_configured() -> dict:
    """只读检查当前云端模型配置状态（保留原函数名兼容 Web/CLI/测试），绝不暴露密钥。"""
    cfg = settings()
    is_peak, next_offpeak = is_deepseek_peak()
    offpeak_only = bool(cfg.get("v5_offpeak_only", False))
    try:
        provider = active_llm_provider()
    except AuthUnavailableError as exc:
        return dict(
            available=False,
            provider="invalid",
            source="invalid_provider",
            error=str(exc),
            model="",
            endpoint="",
            is_peak=False,
            offpeak_only=False,
            next_offpeak_at=next_offpeak,
            offpeak_label="配置错误",
        )

    if provider == "openai-compatible":
        try:
            endpoint, model = _openai_compat_config()
            _, source = _resolve_openai_compat_key(endpoint)
            return dict(
                available=True,
                provider=provider,
                source=source,
                model=model,
                endpoint=_sanitize_endpoint_display(endpoint),
                is_peak=False,
                offpeak_only=False,
                next_offpeak_at=next_offpeak,
                offpeak_label="按服务商计费",
            )
        except AuthUnavailableError as exc:
            raw_url = str(
                os.environ.get("SHICANG_LLM_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or cfg.get("llm_base_url")
                or DEFAULT_OPENAI_COMPAT_ENDPOINT
            ).strip()
            model = str(
                os.environ.get("SHICANG_LLM_MODEL")
                or os.environ.get("OPENAI_MODEL")
                or cfg.get("llm_model")
                or DEFAULT_OPENAI_COMPAT_MODEL
            ).strip()
            return dict(
                available=False,
                provider=provider,
                source="missing_key",
                error=str(exc),
                model=model,
                endpoint=_sanitize_endpoint_display(raw_url),
                is_peak=False,
                offpeak_only=False,
                next_offpeak_at=next_offpeak,
                offpeak_label="按服务商计费",
            )

    if provider == "deepseek-official":
        model = str(cfg.get("deepseek_model") or DEFAULT_DEEPSEEK_MODEL).strip()
        endpoint = str(cfg.get("deepseek_endpoint") or DEFAULT_DEEPSEEK_ENDPOINT).strip()
        try:
            _resolve_deepseek_key()
            source = "env" if os.environ.get("DEEPSEEK_API_KEY") else "dpapi"
            return dict(
                available=True,
                provider=provider,
                source=source,
                model=model,
                endpoint=endpoint,
                is_peak=is_peak,
                offpeak_only=offpeak_only,
                next_offpeak_at=next_offpeak,
                offpeak_label="高峰期（排队等闲时）" if (is_peak and offpeak_only) else ("高峰 2×" if is_peak else "空闲半价"),
            )
        except AuthUnavailableError as exc:
            return dict(
                available=False,
                provider=provider,
                source="missing_key",
                error=str(exc),
                model=model,
                endpoint=endpoint,
                is_peak=is_peak,
                offpeak_only=offpeak_only,
                next_offpeak_at=next_offpeak,
                offpeak_label="高峰 2×" if is_peak else "空闲半价",
            )

    model = str(cfg.get("v5_model") or DEFAULT_OPENCODE_MODEL).strip()
    endpoint = str(cfg.get("opencode_endpoint") or DEFAULT_OPENCODE_ENDPOINT).strip()
    if os.environ.get("OPENCODE_API_KEY"):
        return dict(available=True, provider=provider, source="env", model=model, endpoint=endpoint, is_peak=is_peak, offpeak_only=False, next_offpeak_at=next_offpeak, offpeak_label="订阅")
    cli, xdg_data = _opencode_paths()
    if not cli or not xdg_data or not cli.is_file():
        return dict(available=False, provider=provider, source="missing_cli", model=model, endpoint=endpoint, is_peak=is_peak, offpeak_only=False, next_offpeak_at=next_offpeak, offpeak_label="订阅")
    try:
        _resolve_opencode_key()
        return dict(available=True, provider=provider, source="opencode_cli", model=model, endpoint=endpoint, is_peak=is_peak, offpeak_only=False, next_offpeak_at=next_offpeak, offpeak_label="订阅")
    except AuthUnavailableError as exc:
        return dict(available=False, provider=provider, source="auth_error", error=str(exc), model=model, endpoint=endpoint, is_peak=is_peak, offpeak_only=False, next_offpeak_at=next_offpeak, offpeak_label="订阅")


cloud_llm_status = opencode_configured


def daily_limits() -> tuple[int, float, float]:
    """返回 (每日最大调用数, 每日最大等值费用, 最小调用间隔秒)；前两项默认 0 表示不限制。"""
    cfg = settings()
    max_calls = int(cfg.get("v5_daily_max_calls", 0) or 0)
    max_cost = float(cfg.get("v5_daily_max_list_cost", 0.0) or 0.0)
    min_interval = float(cfg.get("v5_min_interval_seconds", 1.5))
    return max_calls, max_cost, min_interval


def monthly_budget_cny() -> float:
    """返回配置的月度人民币预算硬上限（默认 0.0 表示不限制）。"""
    return float(settings().get("v5_monthly_budget_cny", 0.0) or 0.0)


def usage_summary(store) -> dict:
    """统计当日、近 7 日、近 30 日及累计的模型调用与估算额度消耗。"""
    now = time.time()
    day_ago = now - 86400
    week_ago = now - 7 * 86400
    month_ago = now - 30 * 86400
    try:
        provider = active_llm_provider()
    except AuthUnavailableError:
        provider = "invalid"
    if provider == "deepseek-official":
        currency = "CNY"
    elif provider == "opencode-go":
        currency = "USD"
    else:
        currency = ""
    max_calls, max_cost, _ = daily_limits()
    max_month_cny = monthly_budget_cny()
    is_peak, next_offpeak = is_deepseek_peak(now)
    with store.connect() as db:
        row_24h = db.execute(
            """SELECT COUNT(*) calls,
                      SUM(CASE WHEN ok=1 THEN 1 ELSE 0 END) ok_calls,
                      COALESCE(SUM(prompt_tokens),0) pt,
                      COALESCE(SUM(completion_tokens),0) ct,
                      COALESCE(SUM(list_cost),0.0) cost
               FROM llm_usage WHERE provider=? AND at >= ?""",
            (provider, day_ago),
        ).fetchone()
        row_7d = db.execute(
            """SELECT COUNT(*) calls,
                      COALESCE(SUM(prompt_tokens + completion_tokens),0) tokens,
                      COALESCE(SUM(list_cost),0.0) cost
               FROM llm_usage WHERE provider=? AND at >= ?""",
            (provider, week_ago),
        ).fetchone()
        row_30d = db.execute(
            """SELECT COUNT(*) calls,
                      COALESCE(SUM(prompt_tokens + completion_tokens),0) tokens,
                      COALESCE(SUM(list_cost),0.0) cost
               FROM llm_usage WHERE provider=? AND at >= ?""",
            (provider, month_ago),
        ).fetchone()
        row_all = db.execute(
            """SELECT COUNT(*) calls,
                      COALESCE(SUM(prompt_tokens + completion_tokens),0) tokens,
                      COALESCE(SUM(list_cost),0.0) cost
               FROM llm_usage WHERE provider=?""",
            (provider,),
        ).fetchone()
        row_scout_24h = db.execute(
            """SELECT COUNT(*) calls,
                      SUM(CASE WHEN ok=1 THEN 1 ELSE 0 END) ok_calls,
                      COALESCE(SUM(list_cost),0.0) cost
               FROM llm_usage WHERE provider=? AND kind='scout' AND at >= ?""",
            (provider, day_ago),
        ).fetchone()
        last_err = db.execute(
            "SELECT at, error FROM llm_usage WHERE ok=0 AND provider=? ORDER BY id DESC LIMIT 1",
            (provider,),
        ).fetchone()
    return {
        "provider": provider,
        "currency": currency,
        "is_peak": is_peak,
        "next_offpeak_at": next_offpeak,
        "last_24h": {
            "calls": int(row_24h["calls"] or 0),
            "ok_calls": int(row_24h["ok_calls"] or 0),
            "prompt_tokens": int(row_24h["pt"] or 0),
            "completion_tokens": int(row_24h["ct"] or 0),
            "list_cost": round(float(row_24h["cost"] or 0.0), 5),
        },
        "scout_24h": {
            "calls": int(row_scout_24h["calls"] or 0),
            "ok_calls": int(row_scout_24h["ok_calls"] or 0),
            "list_cost": round(float(row_scout_24h["cost"] or 0.0), 5),
        },
        "last_7d": {
            "calls": int(row_7d["calls"] or 0),
            "tokens": int(row_7d["tokens"] or 0),
            "list_cost": round(float(row_7d["cost"] or 0.0), 5),
        },
        "last_30d": {
            "calls": int(row_30d["calls"] or 0),
            "tokens": int(row_30d["tokens"] or 0),
            "list_cost": round(float(row_30d["cost"] or 0.0), 5),
        },
        "total": {
            "calls": int(row_all["calls"] or 0),
            "tokens": int(row_all["tokens"] or 0),
            "list_cost": round(float(row_all["cost"] or 0.0), 5),
        },
        "limits": {
            "daily_max_calls": max_calls,
            "daily_max_list_cost": max_cost,
            "monthly_budget_cny": max_month_cny,
        },
        "last_error": dict(at=last_err["at"], error=last_err["error"]) if last_err else None,
    }


def _record_usage(store, provider: str, model: str, kind: str, entry_id: str | None,
                  prompt_tokens: int, completion_tokens: int, list_cost: float,
                  elapsed_s: float, ok: bool, error: str = "") -> None:
    if store is None:
        return
    try:
        with store.connect() as db:
            db.execute(
                """INSERT INTO llm_usage(at,provider,model,kind,entry_id,prompt_tokens,completion_tokens,list_cost,elapsed_s,ok,error)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (time.time(), provider, model, kind, entry_id, int(prompt_tokens), int(completion_tokens),
                 float(list_cost), round(float(elapsed_s), 3), 1 if ok else 0, (error or "")[:300]),
            )
    except Exception as exc:
        log.warning("写入模型用量失败（%s）：%s", type(exc).__name__, str(exc)[:120])


def check_daily_budget(store, ignore_limits: bool = False) -> None:
    """若已配置且触及每日或月度预算软上限，则阻止新的云端调用；默认不限制。"""
    if ignore_limits or store is None:
        return
    max_calls, max_cost, _ = daily_limits()
    summary = usage_summary(store)
    s24 = summary["last_24h"]
    s30 = summary["last_30d"]
    currency = summary.get("currency")
    unit = "¥" if currency == "CNY" else "$"
    if max_calls > 0 and s24["ok_calls"] >= max_calls:
        raise QuotaLimitError(f"已达每日云端整理上限（{s24['ok_calls']}/{max_calls} 次），已自动暂缓以保护开发额度")
    if currency and max_cost > 0 and s24["list_cost"] >= max_cost:
        raise QuotaLimitError(f"已达每日云端额度软上限（{unit}{s24['list_cost']:.3f}/{unit}{max_cost:.2f}），已自动暂缓以保护开发额度")
    max_month_cny = monthly_budget_cny()
    if summary.get("provider") == "deepseek-official" and max_month_cny > 0 and s30["list_cost"] >= max_month_cny:
        raise QuotaLimitError(f"已达近 30 日 DeepSeek 预算上限（¥{s30['list_cost']:.3f}/¥{max_month_cny:.2f}），已自动暂停以保护账户余额")


def _call_cloud_chat(
    system_prompt: str, user_prompt: str, *, provider: str, endpoint: str, model: str,
    entry_id: str | None, store, max_tokens: int, temperature: float, ignore_limits: bool,
    session_id: str | None = None, is_peak: bool = False, kind: str = "compile",
) -> LLMResult:
    """共用限流、请求和审计链路，严格隔离三个通道的凭证、代理、请求头与计费规则。"""
    global _LAST_CLOUD_CALL
    if provider == "deepseek-official":
        label = "DeepSeek 官方 API"
        trust_env = False
        key = _resolve_deepseek_key()
    elif provider == "opencode-go":
        label = "OpenCode Go"
        trust_env = True
        key = _resolve_opencode_key()
    elif provider == "openai-compatible":
        label = "OpenAI 兼容 API"
        trust_env = bool(settings().get("llm_trust_env", True))
        key, _ = _resolve_openai_compat_key(endpoint)
    else:
        raise AuthUnavailableError(f"未知的云端通道：{provider}")

    check_daily_budget(store, ignore_limits=ignore_limits)
    headers = {
        "User-Agent": "shicang/1.0",
        "Content-Type": "application/json",
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if provider == "opencode-go" and session_id is not None:
        headers["x-opencode-session"] = session_id[:96]
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    model_id = model.rsplit("/", 1)[-1].lower()
    if provider in ("deepseek-official", "opencode-go") and model_id in _THINKING_MODELS:
        payload["thinking"] = {"type": "disabled"}

    _, _, min_interval = daily_limits()
    with _RATE_LOCK:
        wait = min_interval - (time.monotonic() - _LAST_CLOUD_CALL)
        if wait > 0:
            time.sleep(wait)
        _LAST_CLOUD_CALL = time.monotonic()

    started = time.monotonic()
    try:
        with httpx.Client(timeout=httpx.Timeout(120, connect=20), trust_env=trust_env) as client:
            resp = client.post(endpoint, headers=headers, json=payload)
        elapsed = round(time.monotonic() - started, 3)
        if resp.status_code in (401, 403):
            if provider == "opencode-go":
                _resolve_opencode_key(force_refresh=True)
            raise AuthUnavailableError(f"{label} 认证或权限受限（HTTP {resp.status_code}）")
        if resp.status_code in (402, 429):
            raise QuotaLimitError(f"{label} 余额不足或触发限流（HTTP {resp.status_code}），将自动延后重试")
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        msg = choice.get("message") or {}
        content = msg.get("content") if isinstance(msg, dict) else ""
        text = content.strip() if isinstance(content, str) else ""
        if not text:
            raise RuntimeError("模型返回空内容")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        if provider == "deepseek-official":
            details = usage.get("prompt_tokens_details") or {}
            hit = int(usage.get("prompt_cache_hit_tokens") or details.get("cached_tokens") or 0)
            miss = usage.get("prompt_cache_miss_tokens")
            cost = estimate_deepseek_cost_cny(model, hit, pt - hit if miss is None else int(miss), ct, is_peak)
            billing = "deepseek-peak" if is_peak else "deepseek-offpeak"
        elif provider == "opencode-go":
            op = usage.get("opencode") or {}
            cost = float(op.get("list_cost") or 0.0)
            billing = str(op.get("billing_source") or "go")
        else:
            cost = 0.0
            billing = "external"
    except Exception as exc:
        elapsed = round(time.monotonic() - started, 3)
        safe_msg = str(exc)
        if key:
            safe_msg = safe_msg.replace(key, "<已隐藏>")
        err = f"{type(exc).__name__}: {safe_msg[:200]}"
        _record_usage(store, provider, model, kind, entry_id, 0, 0, 0.0, elapsed, False, err)
        if isinstance(exc, (AuthUnavailableError, QuotaLimitError)):
            raise
        raise RuntimeError(err) from None

    _record_usage(store, provider, model, kind, entry_id, pt, ct, cost, elapsed, True)
    return LLMResult(
        text=text, provider=provider, model=f"{provider}/{model}", prompt_tokens=pt,
        completion_tokens=ct, list_cost=cost, elapsed_s=elapsed, billing_source=billing,
    )


def call_deepseek_official(
    system_prompt: str,
    user_prompt: str,
    *,
    entry_id: str | None = None,
    store=None,
    max_tokens: int = 12000,
    temperature: float = 0.1,
    ignore_limits: bool = False,
    ignore_offpeak: bool = False,
    kind: str = "compile",
) -> LLMResult:
    """直连 DeepSeek 官方 API（默认 deepseek-flash + 闲时半价编译 + trust_env=False 绕过代理）。"""
    cfg = settings()
    offpeak_only = bool(cfg.get("v5_offpeak_only", False))
    is_peak, next_offpeak = is_deepseek_peak()
    if offpeak_only and is_peak and not (ignore_limits or ignore_offpeak):
        next_label = datetime.datetime.fromtimestamp(next_offpeak, tz=_BJ_TZ).strftime("%H:%M")
        raise OffPeakDeferredError(
            f"当前为工作日高峰期，已按省钱策略自动延后至 {next_label} 空闲半价时段编译",
            next_at=next_offpeak,
        )

    return _call_cloud_chat(
        system_prompt, user_prompt, provider="deepseek-official",
        endpoint=str(cfg.get("deepseek_endpoint") or DEFAULT_DEEPSEEK_ENDPOINT).strip(),
        model=str(cfg.get("deepseek_model") or DEFAULT_DEEPSEEK_MODEL).strip(),
        entry_id=entry_id, store=store, max_tokens=max_tokens, temperature=temperature,
        ignore_limits=ignore_limits, is_peak=is_peak, kind=kind,
    )


def call_openai_compatible(
    system_prompt: str,
    user_prompt: str,
    *,
    entry_id: str | None = None,
    store=None,
    max_tokens: int = 12000,
    temperature: float = 0.1,
    ignore_limits: bool = False,
    kind: str = "compile",
) -> LLMResult:
    """调用任意通用 OpenAI Chat Completions 兼容接口（OpenAI / OpenRouter / 本地网关等）。"""
    endpoint, model = _openai_compat_config()
    return _call_cloud_chat(
        system_prompt, user_prompt, provider="openai-compatible",
        endpoint=endpoint, model=model,
        entry_id=entry_id, store=store, max_tokens=max_tokens, temperature=temperature,
        ignore_limits=ignore_limits, kind=kind,
    )


def call_cloud_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    session_id: str,
    entry_id: str | None = None,
    store=None,
    max_tokens: int = 12000,
    temperature: float = 0.1,
    ignore_limits: bool = False,
    ignore_offpeak: bool = False,
    kind: str = "compile",
) -> LLMResult:
    """按显式配置的 llm_provider 统一分发到对应云端模型。"""
    provider = active_llm_provider()
    if provider == "deepseek-official":
        return call_deepseek_official(
            system_prompt,
            user_prompt,
            entry_id=entry_id,
            store=store,
            max_tokens=max_tokens,
            temperature=temperature,
            ignore_limits=ignore_limits,
            ignore_offpeak=ignore_offpeak,
            kind=kind,
        )
    if provider == "openai-compatible":
        return call_openai_compatible(
            system_prompt,
            user_prompt,
            entry_id=entry_id,
            store=store,
            max_tokens=max_tokens,
            temperature=temperature,
            ignore_limits=ignore_limits,
            kind=kind,
        )
    return call_opencode_deepseek(
        system_prompt,
        user_prompt,
        session_id=session_id,
        entry_id=entry_id,
        store=store,
        max_tokens=max_tokens,
        temperature=temperature,
        ignore_limits=ignore_limits,
        kind=kind,
    )


def call_opencode_deepseek(
    system_prompt: str,
    user_prompt: str,
    *,
    session_id: str,
    entry_id: str | None = None,
    store=None,
    max_tokens: int = 12000,
    temperature: float = 0.1,
    ignore_limits: bool = False,
    kind: str = "compile",
) -> LLMResult:
    """调用 OpenCode Go 订阅中的 DeepSeek 模型完成知识整理或雷达精选。"""
    cfg = settings()
    return _call_cloud_chat(
        system_prompt, user_prompt, provider="opencode-go",
        endpoint=str(cfg.get("opencode_endpoint") or DEFAULT_OPENCODE_ENDPOINT).strip(),
        model=str(cfg.get("v5_model") or DEFAULT_OPENCODE_MODEL).strip(),
        entry_id=entry_id, store=store, max_tokens=max_tokens, temperature=temperature,
        ignore_limits=ignore_limits, session_id=session_id, kind=kind,
    )


def call_local_ollama(
    system_prompt: str,
    user_prompt: str,
    *,
    entry_id: str | None = None,
    store=None,
    kind: str = "compile",
) -> LLMResult:
    """仅本地模式（privacy='local_only'）回退到本地 Ollama，数据绝不离开本机。"""
    cfg = settings()
    model = str(cfg.get("vision_model") or DEFAULT_LOCAL_MODEL).strip()
    body = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt[:12000]},
        ],
        "options": {"temperature": 0.1, "num_ctx": 8192, "num_predict": 2048},
    }
    started = time.monotonic()
    try:
        from .inference import inference_slot
        with inference_slot("compile_local", store, wait=True):
            with httpx.Client(timeout=180, trust_env=False) as client:
                resp = client.post(DEFAULT_OLLAMA_CHAT, json=body)
        resp.raise_for_status()
        data = resp.json()
        elapsed = round(time.monotonic() - started, 3)
        text = ((data.get("message") or {}).get("content") or "").strip()
        pt = int(data.get("prompt_eval_count") or 0)
        ct = int(data.get("eval_count") or 0)
        _record_usage(store, "ollama", model, kind, entry_id, pt, ct, 0.0, elapsed, True)
        return LLMResult(
            text=text,
            provider="ollama",
            model=f"ollama/{model}",
            prompt_tokens=pt,
            completion_tokens=ct,
            list_cost=0.0,
            elapsed_s=elapsed,
            billing_source="local",
        )
    except Exception as exc:
        elapsed = round(time.monotonic() - started, 3)
        err = f"{type(exc).__name__}: {str(exc)[:200]}"
        _record_usage(store, "ollama", model, kind, entry_id, 0, 0, 0.0, elapsed, False, err)
        raise RuntimeError(err) from None
