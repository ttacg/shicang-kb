"""Verified SQLite+original/derived media snapshots; restore only into a new directory."""
from __future__ import annotations

import json
import contextlib
from pathlib import Path, PurePosixPath
import shutil
import sqlite3

from .media import digest_file, media_root


def backup_media(store, destination):
    destination = Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(media_root()):
        raise ValueError('备份必须是媒体目录以外的新目录')
    destination.mkdir(parents=True)
    snapshot = destination / 'knowledge.sqlite3'
    store.backup(snapshot)
    manifest = dict(version=2, files=[])
    def copy_file(source, relative, expected=None):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        sha = digest_file(target)
        if expected and sha != expected:
            raise RuntimeError('备份媒体哈希校验失败，未生成完成清单')
        manifest['files'].append(dict(path=relative, sha256=sha, size=target.stat().st_size))
    manifest['files'].append(dict(path='knowledge.sqlite3', sha256=digest_file(snapshot), size=snapshot.stat().st_size))
    with contextlib.closing(sqlite3.connect(snapshot)) as db:
        rows = db.execute('SELECT sha256,relative_path,metadata FROM media_files').fetchall()
    for sha, relative, raw_meta in rows:
        source = (media_root() / relative).resolve()
        if not source.is_relative_to(media_root()):
            raise ValueError('非法媒体路径')
        metadata = json.loads(raw_meta)
        if not metadata.get('cache_removed'):
            copy_file(source, 'media/' + relative, sha)
        folder = media_root() / 'derived' / sha
        for frame in sorted(folder.glob('frame-*.jpg')) if folder.exists() else []:
            copy_file(frame, f'media/derived/{sha}/{frame.name}')
        audio = folder / 'audio.opus'
        if audio.is_file():
            copy_file(audio, f'media/derived/{sha}/audio.opus')
        elif metadata.get('audio_retained'):
            raise ValueError('数据库关联的保留音轨缺失，未生成完成清单')
    _verify_manifest(destination, manifest)
    (destination / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return dict(directory=str(destination), verified_files=len(manifest['files']))


def verify_backup(folder):
    folder = Path(folder).resolve()
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    _verify_manifest(folder, manifest)
    return manifest


def _verify_manifest(folder, manifest):
    version = manifest.get('version')
    if version not in (1, 2):
        raise ValueError('不支持的备份版本')
    seen = {}
    for entry in manifest['files']:
        relative = PurePosixPath(entry['path'])
        if relative.is_absolute() or '..' in relative.parts or '\\' in str(relative) or ':' in str(relative):
            raise ValueError('备份清单含非法路径')
        path = (folder / str(relative)).resolve()
        if not path.is_relative_to(folder) or str(relative) in seen:
            raise ValueError('非法备份路径或重复清单')
        seen[str(relative)] = entry
        if path.stat().st_size != entry['size'] or digest_file(path) != entry['sha256']:
            raise ValueError('备份校验失败：' + entry['path'])
    if 'knowledge.sqlite3' not in seen:
        raise ValueError('缺少数据库快照')
    with contextlib.closing(sqlite3.connect((folder / 'knowledge.sqlite3').as_uri() + '?mode=ro', uri=True)) as db:
        if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok' or db.execute('PRAGMA foreign_key_check').fetchall():
            raise ValueError('数据库完整性校验失败')
        for sha, relative, raw_meta in db.execute('SELECT sha256,relative_path,metadata FROM media_files'):
            metadata = json.loads(raw_meta)
            original = seen.get('media/' + relative)
            if not metadata.get('cache_removed') and (not original or original['sha256'] != sha):
                raise ValueError('数据库关联的媒体不完整')
            retained = metadata.get('audio_retained')
            audio = seen.get(f'media/derived/{sha}/audio.opus')
            if version >= 2 and retained and (
                not audio or not audio['size'] or audio['size'] != retained.get('bytes') or
                retained.get('source_sha', sha) != sha
            ):
                raise ValueError('数据库关联的保留音轨不完整')


def restore_media(backup, destination):
    backup, destination = Path(backup).resolve(), Path(destination).resolve()
    manifest = verify_backup(backup)
    if destination.exists() or destination.is_relative_to(backup):
        raise ValueError('恢复目标必须是独立的新目录，不能覆盖正式数据')
    destination.mkdir(parents=True)
    for entry in manifest['files']:
        target = destination / entry['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(backup / entry['path'], target)
    shutil.copyfile(backup / 'manifest.json', destination / 'manifest.json')
    verify_backup(destination)
    return dict(directory=str(destination), verified_files=len(manifest['files']),
                usage='设置 COLLECTKB_DATA_DIR 为该目录、COLLECTKB_MEDIA_DIR 为该目录/media 后独立启动')
