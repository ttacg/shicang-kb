"""Prepare local Ollama for Shicang: reuse running/system Ollama first, or install portable copy on Windows."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collectkb.config import data_dir

OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
OLLAMA_PULL_URL = "http://127.0.0.1:11434/api/pull"
WINDOWS_OLLAMA_TAG = "v0.40.16"


def _ollama_running(httpx_mod) -> bool:
    try:
        httpx_mod.get(OLLAMA_TAGS_URL, timeout=2, trust_env=False).raise_for_status()
        return True
    except Exception:
        return False


def _download_portable_windows(folder: Path) -> Path:
    binary = folder / "ollama" / "ollama.exe"
    if binary.exists():
        return binary
    release = json.load(
        urllib.request.urlopen(
            f"https://api.github.com/repos/ollama/ollama/releases/tags/{WINDOWS_OLLAMA_TAG}",
            timeout=30,
        )
    )
    asset = next(a for a in release["assets"] if a["name"] == "ollama-windows-amd64.zip")
    archive = folder / "ollama-windows-amd64.zip.part"
    if not archive.exists() or archive.stat().st_size != asset["size"]:
        print("下载官方便携版 Ollama 到数据目录…", flush=True)
        urllib.request.urlretrieve(asset["browser_download_url"], archive)
    expected = asset.get("digest")
    if not expected or not expected.startswith("sha256:"):
        raise RuntimeError("官方发布缺少 SHA-256，停止安装")
    with archive.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected.split(":", 1)[1]:
        raise RuntimeError("官方压缩包校验失败，停止安装")
    print("官方压缩包校验通过，解压…", flush=True)
    with zipfile.ZipFile(archive) as zipped:
        for name in zipped.namelist():
            target = (binary.parent / name).resolve()
            if not target.is_relative_to(binary.parent.resolve()):
                raise RuntimeError("非法压缩包路径")
        zipped.extractall(binary.parent)
    return binary


def main() -> None:
    import httpx

    model = sys.argv[1] if len(sys.argv) > 1 else "qwen3-vl:4b-instruct"
    if not _ollama_running(httpx):
        system_bin = shutil.which("ollama")
        binary: Path | None = Path(system_bin) if system_bin else None
        if binary is None:
            if os.name != "nt":
                print("未检测到本机 Ollama。请先安装并启动后再拉取模型：", flush=True)
                print("  macOS : brew install ollama && ollama serve", flush=True)
                print("  Linux : curl -fsSL https://ollama.com/install.sh | sh", flush=True)
                return
            folder = data_dir() / "tools"
            folder.mkdir(parents=True, exist_ok=True)
            binary = _download_portable_windows(folder)

        env = dict(
            os.environ,
            OLLAMA_MODELS=str(data_dir() / "models" / "ollama"),
            OLLAMA_HOST="127.0.0.1:11434",
            OLLAMA_MAX_LOADED_MODELS="1",
            OLLAMA_NUM_PARALLEL="1",
            OLLAMA_NO_CLOUD="1",
        )
        log_path = data_dir() / "ollama.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as log:
            subprocess.Popen(
                [str(binary), "serve"],
                env=env,
                stdout=log,
                stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        for _ in range(30):
            if _ollama_running(httpx):
                break
            time.sleep(1)
        else:
            raise RuntimeError(f"Ollama 启动失败，请查看 {log_path}")

    print(f"准备本地模型 {model}，首次需要下载，后续推理无 API 费用。", flush=True)
    with httpx.Client(timeout=1800, trust_env=False) as client:
        with client.stream("POST", OLLAMA_PULL_URL, json=dict(model=model, stream=True)) as response:
            response.raise_for_status()
            previous = None
            for line in response.iter_lines():
                info = json.loads(line)
                if "error" in info:
                    raise RuntimeError(info["error"])
                progress = int(info.get("completed", 0) * 100 / info["total"]) // 10 * 10 if info.get("total") else None
                status = (info.get("status"), progress)
                if status != previous:
                    print(status[0], str(progress) + "%" if progress is not None else "", flush=True)
                    previous = status
    print("模型准备完成。运行 shicang serve 启动资料库。", flush=True)


if __name__ == "__main__":
    main()
