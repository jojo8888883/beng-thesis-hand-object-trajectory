#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

DEFAULT_ARCHIVE_ROOT = Path('./_DATA/paper_repro/dexycb/archives')
DEFAULT_RAW_ROOT = Path('./_DATA/paper_repro/dexycb/raw')

ASSETS = {
    'full': {
        'filename': 'dex-ycb-20210415.tar.gz',
        'file_id': '18fD8RtWJM_fBi3bsuQTzdjIKxdRYtl57',
        'size': '119G',
        'description': 'Official single-file DexYCB release',
        'expected_paths': ['calibration', 'models', '20200709-subject-01'],
    },
    'subject-01': {
        'filename': '20200709-subject-01.tar.gz',
        'file_id': '1Ehh92wDE3CWAiKG7E9E73HjN2Xk2XfEk',
        'size': '12G',
        'description': 'Official DexYCB subject-01 archive',
        'expected_paths': ['20200709-subject-01'],
    },
    'subject-02': {
        'filename': '20200813-subject-02.tar.gz',
        'file_id': '1Uo7MLqTbXEa-8s7YQZ3duugJ1nXFEo62',
        'size': '12G',
        'description': 'Official DexYCB subject-02 archive',
        'expected_paths': ['20200813-subject-02'],
    },
    'subject-03': {
        'filename': '20200820-subject-03.tar.gz',
        'file_id': '1FkUxas8sv8UcVGgAzmSZlJw1eI5W5CXq',
        'size': '12G',
        'description': 'Official DexYCB subject-03 archive',
        'expected_paths': ['20200820-subject-03'],
    },
    'subject-04': {
        'filename': '20200903-subject-04.tar.gz',
        'file_id': '14up6qsTpvgEyqOQ5hir-QbjMB_dHfdpA',
        'size': '12G',
        'description': 'Official DexYCB subject-04 archive',
        'expected_paths': ['20200903-subject-04'],
    },
    'subject-05': {
        'filename': '20200908-subject-05.tar.gz',
        'file_id': '1NBA_FPyGWOQF5-X9ueAat5g8lDMz-EmS',
        'size': '12G',
        'description': 'Official DexYCB subject-05 archive',
        'expected_paths': ['20200908-subject-05'],
    },
    'subject-06': {
        'filename': '20200918-subject-06.tar.gz',
        'file_id': '1UWIN2-wOBZX2T0dkAi4ctAAW8KffkXMQ',
        'size': '12G',
        'description': 'Official DexYCB subject-06 archive',
        'expected_paths': ['20200918-subject-06'],
    },
    'subject-07': {
        'filename': '20200928-subject-07.tar.gz',
        'file_id': '1oWEYD_o3PVh39pLzMlJcArkDtMj4nzI0',
        'size': '12G',
        'description': 'Official DexYCB subject-07 archive',
        'expected_paths': ['20200928-subject-07'],
    },
    'subject-08': {
        'filename': '20201002-subject-08.tar.gz',
        'file_id': '1GTNZwhWbs7Mfez0krTgXwLPndvrw1Ztv',
        'size': '12G',
        'description': 'Official DexYCB subject-08 archive',
        'expected_paths': ['20201002-subject-08'],
    },
    'subject-09': {
        'filename': '20201015-subject-09.tar.gz',
        'file_id': '1j0BLkaCjIuwjakmywKdOO9vynHTWR0UH',
        'size': '12G',
        'description': 'Official DexYCB subject-09 archive',
        'expected_paths': ['20201015-subject-09'],
    },
    'subject-10': {
        'filename': '20201022-subject-10.tar.gz',
        'file_id': '1FvFlRfX-p5a5sAWoKEGc17zKJWwKaSB-',
        'size': '12G',
        'description': 'Official DexYCB subject-10 archive',
        'expected_paths': ['20201022-subject-10'],
    },
    'bop': {
        'filename': 'bop.tar.gz',
        'file_id': '1CPqLjsaYNjE3xSJbuWmqaMsGvyGIxiKL',
        'size': '1.2G',
        'description': 'Official DexYCB BOP bundle',
        'expected_paths': ['bop'],
    },
    'calibration': {
        'filename': 'calibration.tar.gz',
        'file_id': '1UAwVKT4Rgb1fLcFoa1o71_-0NtSvvLAQ',
        'size': '16K',
        'description': 'Official DexYCB calibration bundle',
        'expected_paths': ['calibration'],
    },
    'models': {
        'filename': 'models.tar.gz',
        'file_id': '1cAzlQBpcTatI5ykYQ8ziQiHLUG_a_UpM',
        'size': '1.4G',
        'description': 'Official DexYCB object models bundle',
        'expected_paths': ['models'],
    },
}

ALIASES = {
    'breakdown': [
        'subject-01',
        'subject-02',
        'subject-03',
        'subject-04',
        'subject-05',
        'subject-06',
        'subject-07',
        'subject-08',
        'subject-09',
        'subject-10',
        'bop',
        'calibration',
        'models',
    ],
    'minimal-export': [
        'calibration',
        'models',
        'subject-01',
    ],
}


def build_download_url(file_id: str) -> str:
    return f'https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t'


def resolve_asset_keys(requested: list[str]) -> list[str]:
    resolved: list[str] = []
    for key in requested:
        if key in ALIASES:
            for nested in ALIASES[key]:
                if nested not in resolved:
                    resolved.append(nested)
            continue
        if key not in ASSETS:
            raise KeyError(f'unknown asset key: {key}')
        if key not in resolved:
            resolved.append(key)
    return resolved


def ensure_curl() -> str:
    curl = shutil.which('curl')
    if not curl:
        raise RuntimeError('curl not found in PATH; official DexYCB download cannot proceed')
    return curl


def ensure_wget() -> str | None:
    return shutil.which('wget')


def is_valid_archive(path: Path) -> bool:
    return path.exists() and tarfile.is_tarfile(path)


def run_download(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def download_asset(curl: str, wget: str | None, asset_key: str, archive_root: Path) -> Path:
    asset = ASSETS[asset_key]
    out_path = archive_root / asset['filename']
    if out_path.exists():
        if is_valid_archive(out_path):
            print(f'USE_EXISTING {asset_key} -> {out_path}')
            return out_path
        print(f'DISCARD_INCOMPLETE {asset_key} -> {out_path}')
        out_path.unlink()

    url = build_download_url(asset['file_id'])
    curl_cmd = [
        curl,
        '-L',
        '--fail',
        '--retry',
        '5',
        '--retry-all-errors',
        '--retry-delay',
        '5',
        '--continue-at',
        '-',
        '-o',
        str(out_path),
        url,
    ]
    print(f'DOWNLOAD {asset_key} ({asset["size"]}) -> {out_path}')
    try:
        run_download(curl_cmd)
    except subprocess.CalledProcessError:
        if not wget:
            raise
        print(f'FALLBACK_WGET {asset_key} -> {out_path}')
        wget_cmd = [
            wget,
            '--continue',
            '--tries=20',
            '--waitretry=5',
            '-O',
            str(out_path),
            url,
        ]
        run_download(wget_cmd)
    return out_path


def is_within_directory(directory: Path, target: Path) -> bool:
    try:
        target.relative_to(directory)
        return True
    except ValueError:
        return False


def safe_extract(archive_path: Path, target_dir: Path) -> None:
    with tarfile.open(archive_path, 'r:gz') as tf:
        for member in tf.getmembers():
            member_path = (target_dir / member.name).resolve()
            if not is_within_directory(target_dir.resolve(), member_path):
                raise RuntimeError(f'unsafe archive member outside target dir: {member.name}')
        tf.extractall(target_dir)


def verify_expected_paths(asset_key: str, raw_root: Path) -> None:
    for rel_path in ASSETS[asset_key]['expected_paths']:
        path = raw_root / rel_path
        if not path.exists():
            raise RuntimeError(f'after extract, expected path missing for {asset_key}: {path}')


def extract_asset(asset_key: str, archive_path: Path, raw_root: Path) -> None:
    if all((raw_root / rel_path).exists() for rel_path in ASSETS[asset_key]['expected_paths']):
        print(f'SKIP_EXTRACT {asset_key} -> expected paths already present')
        return
    print(f'EXTRACT {asset_key} -> {raw_root}')
    safe_extract(archive_path, raw_root)
    verify_expected_paths(asset_key, raw_root)


def print_asset_table() -> None:
    rows = []
    for key, info in ASSETS.items():
        rows.append({
            'asset': key,
            'filename': info['filename'],
            'size': info['size'],
            'description': info['description'],
        })
    print(json.dumps(rows, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description='Fetch official DexYCB archives into local paper-repro layout')
    ap.add_argument(
        '--asset',
        action='append',
        default=[],
        help='Asset key to fetch. Valid keys include full, subject-01..subject-10, bop, calibration, models, breakdown, minimal-export.',
    )
    ap.add_argument('--archive_root', default=str(DEFAULT_ARCHIVE_ROOT))
    ap.add_argument('--raw_root', default=str(DEFAULT_RAW_ROOT))
    ap.add_argument('--download_only', action='store_true')
    ap.add_argument('--list_assets', action='store_true')
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()

    if args.list_assets:
        print_asset_table()
        return

    if not args.asset:
        ap.error('at least one --asset is required unless --list_assets is used')

    asset_keys = resolve_asset_keys(args.asset)
    archive_root = Path(args.archive_root).resolve()
    raw_root = Path(args.raw_root).resolve()

    print(json.dumps({
        'asset_keys': asset_keys,
        'archive_root': str(archive_root),
        'raw_root': str(raw_root),
        'download_only': args.download_only,
        'dry_run': args.dry_run,
    }, indent=2, ensure_ascii=False))

    if args.dry_run:
        return

    archive_root.mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)
    curl = ensure_curl()
    wget = ensure_wget()

    for asset_key in asset_keys:
        archive_path = download_asset(curl, wget, asset_key, archive_root)
        if not args.download_only:
            extract_asset(asset_key, archive_path, raw_root)


if __name__ == '__main__':
    main()
