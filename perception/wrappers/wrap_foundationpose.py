#!/usr/bin/env python3
import argparse, json, shlex, subprocess
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_REPO = DEFAULT_REPO_ROOT / 'third-party/handobj_pose/objects/external/foundationpose'
DEFAULT_TEMPLATE = (
    "python {repo_dir}/run_demo.py --mesh_file {mesh_path} --test_scene_dir {seq_dir} --debug_dir {output_dir}"
)


def parse_bbox_xyxy(s: str):
    vals = [float(x.strip()) for x in s.split(',') if x.strip()]
    if len(vals) != 4 or vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ValueError('first_bbox must be x1,y1,x2,y2 with x2>x1,y2>y1')
    return vals


def make_manual_first_bbox(rgb_dir: Path, first_bbox_xyxy: str, out_file: Path):
    bbox = parse_bbox_xyxy(first_bbox_xyxy)
    frames = sorted([p.name for p in rgb_dir.glob('*') if p.is_file()])
    payload = {'format':'xyxy_pixels','source':'manual_first','frame_count':len(frames),'items':[{'frame':f,'bbox':bbox} for f in frames]}
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def resolve_mesh(seq: Path, cad_info: Path, mesh_path=None):
    if mesh_path:
        return Path(mesh_path).expanduser().resolve()
    if not cad_info.exists():
        return None
    txt = cad_info.read_text(encoding='utf-8').strip()
    c = Path(txt)
    if c.is_absolute():
        return c
    c1 = (seq / txt).resolve()
    c2 = (seq.parents[2] / txt).resolve() if len(seq.parents) >= 3 else None
    if c1.exists(): return c1
    if c2 and c2.exists(): return c2
    return c1


def main():
    ap = argparse.ArgumentParser(description='FoundationPose wrapper (real-entry template + manual_first bbox placeholder)')
    ap.add_argument('--seq_dir', required=True)
    ap.add_argument('--repo_root', default=str(DEFAULT_REPO_ROOT), help='Project root, default inferred from script location')
    ap.add_argument('--repo_dir', default=None, help='Override FoundationPose repo dir; default <repo_root>/third-party/handobj_pose/objects/external/foundationpose')
    ap.add_argument('--checkpoint', default=None, help='Reserved for custom runners; run_demo.py uses internal weights folder')
    ap.add_argument('--cam_k', default=None)
    ap.add_argument('--cad_info', default=None)
    ap.add_argument('--mesh_path', default=None)
    ap.add_argument('--bbox_mode', default='file', choices=['file','manual_first'])
    ap.add_argument('--bbox_file', default=None)
    ap.add_argument('--first_bbox', default=None)
    ap.add_argument('--output_dir', default=None, help='Default: <seq_dir>/foundationpose_raw_output')
    ap.add_argument('--cmd-template', default=DEFAULT_TEMPLATE)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--run', action='store_true')
    args = ap.parse_args()

    seq = Path(args.seq_dir).resolve()
    repo_root = Path(args.repo_root).resolve()
    repo = Path(args.repo_dir).resolve() if args.repo_dir else (repo_root / 'third-party/handobj_pose/objects/external/foundationpose')
    rgb = seq / 'rgb'
    cam_k = Path(args.cam_k).resolve() if args.cam_k else (seq / 'cam_K.txt')
    cad_info = Path(args.cad_info).resolve() if args.cad_info else (seq / 'cad.info')
    mesh = resolve_mesh(seq, cad_info, args.mesh_path)
    out = Path(args.output_dir).resolve() if args.output_dir else (seq / 'foundationpose_raw_output')

    if args.bbox_mode == 'file':
        bbox_file = Path(args.bbox_file).resolve() if args.bbox_file else None
    else:
        bbox_file = Path(args.bbox_file).resolve() if args.bbox_file else (seq / 'bbox_manual_first.json')

    blockers = []
    if not seq.exists(): blockers.append(f'missing seq_dir: {seq}')
    if not rgb.exists(): blockers.append(f'missing rgb dir: {rgb}')
    if not (repo / 'run_demo.py').exists(): blockers.append(f'missing repo entry run_demo.py: {repo}')
    if mesh is None or not mesh.exists(): blockers.append(f'missing mesh path: {mesh}')
    if not cam_k.exists(): blockers.append(f'missing cam_K.txt: {cam_k}')

    if args.bbox_mode == 'file':
        if bbox_file is None or not bbox_file.exists(): blockers.append(f'missing bbox/init file: {bbox_file}')
    else:
        if not args.first_bbox:
            blockers.append('bbox_mode=manual_first requires --first_bbox')
        else:
            try: make_manual_first_bbox(rgb, args.first_bbox, bbox_file)
            except Exception as e: blockers.append(f'failed to generate manual_first bbox file: {e}')

    cmd = args.cmd_template.format(repo_dir=repo, seq_dir=seq, mesh_path=mesh, bbox_file=bbox_file, output_dir=out, cam_k=cam_k, checkpoint=args.checkpoint or '')

    print(f'[FoundationPose] repo_root: {repo_root}')
    print(f'[FoundationPose] repo entry: {repo / "run_demo.py"}')
    print(f'[FoundationPose] bbox_mode: {args.bbox_mode}; bbox_file: {bbox_file}')
    print('[FoundationPose] NOTE: official run_demo.py expects depth/mask data in scene dir; does NOT directly consume bbox json by default.')
    print('[FoundationPose] NOTE: output is debug artifacts/pose txt, not *_poses.npz required by extract_input_data.py.')
    print('[FoundationPose] NOTE: to use bbox placeholder, provide custom --cmd-template pointing to your adapter runner.')
    print('[FoundationPose] command:')
    print(cmd)

    if blockers:
        print('[FoundationPose][BLOCKERS]')
        for b in blockers: print(' -', b)
        sys.exit(2)

    out.mkdir(parents=True, exist_ok=True)
    if args.run and not args.dry_run:
        subprocess.run(shlex.split(str(cmd)), check=True)
    else:
        print('[FoundationPose] dry-run mode (no execution). Use --run to execute.')

if __name__ == '__main__':
    main()
