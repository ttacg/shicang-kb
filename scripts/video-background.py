"""Hidden Windows entry point for the existing collector and video worker."""
from pathlib import Path
import logging
from logging.handlers import RotatingFileHandler
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', TEMP=str(ROOT/'data/tmp'), TMP=str(ROOT/'data/tmp'))
(ROOT/'data/tmp').mkdir(parents=True, exist_ok=True)


def main():
    from collectkb.config import data_dir
    from collectkb.store import Store
    from collectkb.web import serve
    handler = RotatingFileHandler(data_dir()/'video-background.log', maxBytes=1_000_000, backupCount=2, encoding='utf-8')
    logging.basicConfig(level=logging.WARNING, handlers=[handler])
    # pythonw has no console streams. Suppress third-party progress output to a file.
    with open(os.devnull, 'w', encoding='utf-8') as sink:
        sys.stdout = sys.stderr = sink
        try:
            serve(Store(data_dir()/'knowledge.sqlite3'), open_browser=False)
        except Exception as exc:
            logging.getLogger('collectkb.video').error('后台启动失败：%s', type(exc).__name__)
            raise SystemExit(1)


if __name__ == '__main__':
    main()
