from __future__ import annotations

import os
from pathlib import Path


class CollectorLock:
    def __init__(self, directory: Path, name='collector.lock'):
        self.path = directory / name
        self.file = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+b")
        if os.fstat(self.file.fileno()).st_size == 0:
            self.file.write(b"0")
            self.file.flush()
        self.file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise RuntimeError("已有采集器或登录窗口正在使用此数据/会话，请先关闭另一个窗口。") from None
        return self

    def __exit__(self, *args):
        if self.file:
            self.file.close()


async def collect(store, once: bool = False):
    from .mtproto import collect_history
    return await collect_history(store, once, with_body_worker=True)
