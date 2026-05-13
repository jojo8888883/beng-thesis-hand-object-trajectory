#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
RUNNERS_DIR = THIS_DIR.parent
if str(RUNNERS_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNERS_DIR))

from hamer_bbox_side_runner import build_model_bundle, process_scene


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Run HaMeR over a batch of prepared scene dirs with one model load')
    ap.add_argument('--scene_list', required=True, help='Text file with one prepared HaMeR scene dir per line')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--device', default=None, help='Torch device, e.g. cuda:0')
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--rescale_factor', type=float, default=2.0)
    ap.add_argument('--write_vis', action='store_true')
    ap.add_argument('--save_mesh', action='store_true')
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

    model, model_cfg, renderer, device = build_model_bundle(
        checkpoint=args.checkpoint,
        device=args.device,
        need_renderer=bool(args.write_vis or args.save_mesh),
    )

    items: list[dict[str, object]] = []
    failed = 0
    for scene_dir in scene_dirs:
        item: dict[str, object] = {'scene_dir': str(scene_dir)}
        try:
            summary = process_scene(
                model=model,
                model_cfg=model_cfg,
                renderer=renderer,
                device=device,
                img_folder=scene_dir / 'rgb',
                bbox_json=scene_dir / 'bbox.json',
                side_json=scene_dir / 'side.json',
                out_folder=scene_dir / 'hamer_raw_output',
                rescale_factor=args.rescale_factor,
                batch_size=args.batch_size,
                save_mesh=args.save_mesh,
                write_vis=args.write_vis,
            )
            item['status'] = 'done'
            item.update(summary)
            item['scene_dir'] = str(scene_dir.resolve())
        except Exception as exc:
            failed += 1
            item['status'] = 'failed'
            item['reason'] = str(exc)
        items.append(item)

    summary = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'scene_count': len(scene_dirs),
        'failed_count': failed,
        'device': args.device or 'auto',
        'items': items,
    }
    if args.summary_path:
        summary_path = Path(args.summary_path).resolve()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'scene_count': len(scene_dirs), 'failed_count': failed}, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
