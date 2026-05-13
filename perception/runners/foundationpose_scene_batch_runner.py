#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


def run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = (proc.stdout + proc.stderr).strip()
    if proc.returncode != 0:
        raise RuntimeError(output or f'command failed: {" ".join(cmd)}')
    return output


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Run FoundationPose over a batch of prepared scene dirs on one GPU shard')
    ap.add_argument('--scene_list', required=True, help='Text file with one prepared FoundationPose scene dir per line')
    ap.add_argument('--python_bin', required=True)
    ap.add_argument('--runner', required=True, help='run_foundationpose_docker.py')
    ap.add_argument('--export_script', required=True, help='export_foundationpose_object_sequence.py')
    ap.add_argument('--export_output_root', default='', help='Optional output root passed to export_foundationpose_object_sequence.py')
    ap.add_argument('--gpu', required=True, help='Physical GPU id, e.g. 0')
    ap.add_argument('--jobs', type=int, default=1, help='Concurrent scene workers on the same GPU')
    ap.add_argument('--retry_failed_serially', action='store_true', help='Retry failed scenes once serially after the concurrent pass')
    ap.add_argument('--persistent_container_name', default='', help='Reuse a single long-lived FoundationPose container for this GPU')
    ap.add_argument('--summary_path', default='')
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    scene_list = Path(args.scene_list).resolve()
    if not scene_list.exists():
        raise FileNotFoundError(f'missing scene list: {scene_list}')
    scene_dirs = [Path(line.strip()).resolve() for line in scene_list.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not scene_dirs:
        raise RuntimeError(f'empty scene list: {scene_list}')

    items: list[dict[str, object]] = []
    failed = 0
    gpu_spec = f'device={args.gpu}'
    persistent_container_name = args.persistent_container_name.strip() or f'foundationpose-gpu-{args.gpu}'

    # Ensure the long-lived container exists before spawning scene workers.
    run_cmd([
        args.python_bin, args.runner,
        '--scene_dir', str(scene_dirs[0]),
        '--gpus', gpu_spec,
        '--persistent_container_name', persistent_container_name,
        '--ensure_only',
    ])

    def process_scene(scene_dir: Path) -> dict[str, object]:
        item: dict[str, object] = {'scene_dir': str(scene_dir)}
        try:
            run_cmd([
                args.python_bin, args.runner,
                '--scene_dir', str(scene_dir),
                '--gpus', gpu_spec,
                '--persistent_container_name', persistent_container_name,
                '--run',
            ])
            export_cmd = [args.python_bin, args.export_script, '--seq_dir', str(scene_dir)]
            if args.export_output_root:
                export_cmd.extend(['--output_dir', args.export_output_root])
            run_cmd(export_cmd)
            item['status'] = 'done'
        except Exception as exc:
            item['status'] = 'failed'
            item['reason'] = str(exc)
        return item

    jobs = max(1, min(args.jobs, len(scene_dirs)))
    if jobs == 1:
        for scene_dir in scene_dirs:
            item = process_scene(scene_dir)
            if item['status'] != 'done':
                failed += 1
            items.append(item)
    else:
        futures = []
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            for scene_dir in scene_dirs:
                futures.append(ex.submit(process_scene, scene_dir))
            for future in as_completed(futures):
                item = future.result()
                if item['status'] != 'done':
                    failed += 1
                items.append(item)

    if args.retry_failed_serially and failed:
        retry_targets = [Path(item['scene_dir']) for item in items if item.get('status') != 'done']
        retried: list[dict[str, object]] = []
        for scene_dir in retry_targets:
            retried.append(process_scene(scene_dir))
        retried_map = {item['scene_dir']: item for item in retried}
        failed = 0
        updated_items: list[dict[str, object]] = []
        for item in items:
            replacement = retried_map.get(item['scene_dir'])
            final_item = replacement if replacement is not None else item
            if final_item['status'] != 'done':
                failed += 1
            updated_items.append(final_item)
        items = updated_items

    summary = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'scene_count': len(scene_dirs),
        'failed_count': failed,
        'gpu': args.gpu,
        'items': items,
    }
    if args.summary_path:
        summary_path = Path(args.summary_path).resolve()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'scene_count': len(scene_dirs), 'failed_count': failed, 'gpu': args.gpu}, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
