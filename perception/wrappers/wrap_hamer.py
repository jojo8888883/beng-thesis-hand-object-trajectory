#!/usr/bin/env python3
import argparse, shlex, subprocess
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_REPO = DEFAULT_REPO_ROOT / 'third-party/handobj_pose/hands/external/hamer_depth'
DEFAULT_TEMPLATE = (
    "python {repo_dir}/demo.py --checkpoint {checkpoint} --img_folder {rgb_dir} --out_folder {output_dir} --batch_size {batch_size}"
)

def main():
    ap = argparse.ArgumentParser(description='HaMeR wrapper (real-entry template)')
    ap.add_argument('--seq_dir', required=True)
    ap.add_argument('--repo_root', default=str(DEFAULT_REPO_ROOT), help='Project root, default inferred from script location')
    ap.add_argument('--repo_dir', default=None, help='Override HaMeR repo dir; default <repo_root>/third-party/handobj_pose/hands/external/hamer_depth')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--mano_dir', required=True, help='Directory containing MANO_RIGHT.pkl')
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--output_dir', default=None, help='Default: <seq_dir>/hamer_raw_output')
    ap.add_argument('--cmd-template', default=DEFAULT_TEMPLATE)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--run', action='store_true')
    args = ap.parse_args()

    seq = Path(args.seq_dir).resolve()
    rgb = seq / 'rgb'
    repo_root = Path(args.repo_root).resolve()
    repo = Path(args.repo_dir).resolve() if args.repo_dir else (repo_root / 'third-party/handobj_pose/hands/external/hamer_depth')
    ckpt = Path(args.checkpoint).resolve()
    mano = Path(args.mano_dir).resolve()
    out = Path(args.output_dir).resolve() if args.output_dir else (seq / 'hamer_raw_output')

    blockers = []
    if not seq.exists(): blockers.append(f'missing seq_dir: {seq}')
    if not rgb.exists(): blockers.append(f'missing rgb dir: {rgb}')
    if not (repo / 'demo.py').exists(): blockers.append(f'missing repo entry demo.py: {repo}')
    if not ckpt.exists(): blockers.append(f'missing checkpoint: {ckpt}')
    if not (mano / 'MANO_RIGHT.pkl').exists(): blockers.append(f'missing MANO_RIGHT.pkl under: {mano}')

    cmd = args.cmd_template.format(repo_dir=repo, checkpoint=ckpt, rgb_dir=rgb, output_dir=out, batch_size=args.batch_size, mano_dir=mano)

    print(f'[HaMeR] repo_root: {repo_root}')
    print(f'[HaMeR] repo entry: {repo / "demo.py"}')
    print(f'[HaMeR] output_dir(raw): {out}')
    print('[HaMeR] NOTE: upstream demo output is render/mesh, not *_mano_params.npz required by extract_input_data.py')
    print('[HaMeR] NOTE: still needs an adapter/exporter to protocol format in PIPELINE_PROTOCOL.md')
    print('[HaMeR] command:')
    print(cmd)

    if blockers:
        print('[HaMeR][BLOCKERS]')
        for b in blockers: print(' -', b)
        sys.exit(2)

    out.mkdir(parents=True, exist_ok=True)
    if args.run and not args.dry_run:
        subprocess.run(shlex.split(str(cmd)), check=True)
    else:
        print('[HaMeR] dry-run mode (no execution). Use --run to execute.')

if __name__ == '__main__':
    main()
