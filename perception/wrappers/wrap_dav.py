#!/usr/bin/env python3
import argparse, shlex, subprocess
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_REPO = DEFAULT_REPO_ROOT / 'third-party/handobj_pose/depth/external/depth_any_video'
DEFAULT_TEMPLATE = (
    "python {repo_dir}/run.py --encoder {encoder} --img-path {rgb_dir} --outdir {output_dir} --pred-only"
)

def main():
    ap = argparse.ArgumentParser(description='DAV wrapper (Depth-Anything-V2 real-entry template)')
    ap.add_argument('--seq_dir', required=True)
    ap.add_argument('--repo_root', default=str(DEFAULT_REPO_ROOT), help='Project root, default inferred from script location')
    ap.add_argument('--repo_dir', default=None, help='Override DAV repo dir; default <repo_root>/third-party/handobj_pose/depth/external/depth_any_video')
    ap.add_argument('--encoder', default='vitl', choices=['vits','vitb','vitl','vitg'])
    ap.add_argument('--checkpoint', default=None, help='Optional explicit ckpt path; otherwise checks repo/checkpoints/depth_anything_v2_{encoder}.pth')
    ap.add_argument('--output_dir', default=None, help='Default: <seq_dir>/dav_output')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--cmd-template', default=DEFAULT_TEMPLATE)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--run', action='store_true')
    args = ap.parse_args()

    seq = Path(args.seq_dir).resolve()
    rgb_dir = seq / 'rgb'
    repo_root = Path(args.repo_root).resolve()
    repo = Path(args.repo_dir).resolve() if args.repo_dir else (repo_root / 'third-party/handobj_pose/depth/external/depth_any_video')
    out = Path(args.output_dir).resolve() if args.output_dir else (seq / 'dav_output')
    ckpt = Path(args.checkpoint).resolve() if args.checkpoint else (repo / 'checkpoints' / f'depth_anything_v2_{args.encoder}.pth')

    blockers = []
    if not seq.exists(): blockers.append(f'missing seq_dir: {seq}')
    if not rgb_dir.exists(): blockers.append(f'missing rgb dir: {rgb_dir}')
    if not (repo / 'run.py').exists(): blockers.append(f'missing repo entry run.py: {repo}')
    if not ckpt.exists(): blockers.append(f'missing checkpoint: {ckpt}')

    cmd = args.cmd_template.format(repo_dir=repo, encoder=args.encoder, rgb_dir=rgb_dir, output_dir=out, checkpoint=ckpt, device=args.device)

    print(f'[DAV] repo_root: {repo_root}')
    print(f'[DAV] repo entry: {repo / "run.py"}')
    print(f'[DAV] expected checkpoint: {ckpt}')
    print(f'[DAV] output_dir: {out}')
    print('[DAV] NOTE: output is depth images/video vis, not directly consumed by extract_input_data.py')
    print('[DAV] command:')
    print(cmd)

    if blockers:
        print('[DAV][BLOCKERS]')
        for b in blockers: print(' -', b)
        sys.exit(2)

    out.mkdir(parents=True, exist_ok=True)
    if args.run and not args.dry_run:
        subprocess.run(shlex.split(str(cmd)), check=True)
    else:
        print('[DAV] dry-run mode (no execution). Use --run to execute.')

if __name__ == '__main__':
    main()
