#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
from pathlib import Path


DEFAULT_REPO_ROOT = Path('.')
DEFAULT_FP_REPO = DEFAULT_REPO_ROOT / 'third-party/handobj_pose/objects/external/foundationpose'
DEFAULT_IMAGE = 'docker.m.daocloud.io/shingarey/foundationpose_custom_cuda121:latest'


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Run official FoundationPose run_demo.py in Docker on a prepared scene dir')
    ap.add_argument('--scene_dir', required=True)
    ap.add_argument('--mesh_path', default=None, help='Default: read from <scene_dir>/cad.info')
    ap.add_argument('--repo_root', default=str(DEFAULT_REPO_ROOT))
    ap.add_argument('--fp_repo', default=str(DEFAULT_FP_REPO))
    ap.add_argument('--image', default=DEFAULT_IMAGE)
    ap.add_argument('--gpus', default='all', help='Docker --gpus value, e.g. "all" or "device=0"')
    ap.add_argument('--output_dir', default=None, help='Default: <scene_dir>/foundationpose_raw_output')
    ap.add_argument('--est_refine_iter', type=int, default=5)
    ap.add_argument('--track_refine_iter', type=int, default=2)
    ap.add_argument('--debug', type=int, default=0)
    ap.add_argument('--persistent_container_name', default='', help='Reuse a long-lived container by name and run scenes via docker exec')
    ap.add_argument('--ensure_only', action='store_true', help='Only ensure the persistent container exists/runs, then exit')
    ap.add_argument('--dry_run', action='store_true')
    ap.add_argument('--run', action='store_true')
    return ap.parse_args()


def resolve_mesh(scene_dir: Path, mesh_path: str | None) -> Path:
    def _normalize_mesh_path(path: Path) -> Path:
        path = path.resolve()
        if path.is_file():
            return path
        preferred = path / 'textured_simple.obj'
        if preferred.exists():
            return preferred.resolve()
        obj_files = sorted(path.glob('*.obj'))
        if obj_files:
            return obj_files[0].resolve()
        return path

    if mesh_path:
        return _normalize_mesh_path(Path(mesh_path))
    cad_info = scene_dir / 'cad.info'
    if not cad_info.exists():
        raise FileNotFoundError(f'missing cad.info: {cad_info}')
    return _normalize_mesh_path(Path(cad_info.read_text(encoding='utf-8').strip()))


def run_checked(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def is_container_running(name: str) -> bool:
    proc = subprocess.run(
        ['docker', 'inspect', '-f', '{{.State.Running}}', name],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and proc.stdout.strip() == 'true'


def container_exists(name: str) -> bool:
    proc = subprocess.run(
        ['docker', 'inspect', name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    return proc.returncode == 0


def ensure_persistent_container(
    *,
    name: str,
    repo_root: Path,
    fp_repo: Path,
    image: str,
    gpus: str,
    uid: int,
    gid: int,
    setup_env_cmd: str,
) -> None:
    if is_container_running(name):
        return
    if container_exists(name):
        run_checked(['docker', 'start', name])
        return
    cmd = [
        'docker', 'run', '-d',
        '--name', name,
        '--gpus', str(gpus),
        '--user', f'{uid}:{gid}',
        '-v', f'{repo_root}:{repo_root}',
        '-w', str(fp_repo),
        image,
        'bash', '-lc',
        setup_env_cmd + ' && trap : TERM INT; while true; do sleep 3600; done',
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Another worker may have created the container concurrently.
        if container_exists(name):
            if not is_container_running(name):
                run_checked(['docker', 'start', name])
            return
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr)


def main() -> None:
    args = parse_args()
    scene_dir = Path(args.scene_dir).resolve()
    repo_root = Path(args.repo_root).resolve()
    fp_repo = Path(args.fp_repo).resolve()
    mesh_path = resolve_mesh(scene_dir, args.mesh_path)
    output_dir = Path(args.output_dir).resolve() if args.output_dir else (scene_dir / 'foundationpose_raw_output')
    rgb_dir = scene_dir / 'rgb'
    depth_dir = scene_dir / 'depth'
    cam_k_path = scene_dir / 'cam_K.txt'
    run_demo_path = fp_repo / 'run_demo.py'

    blockers = []
    if not scene_dir.exists():
        blockers.append(f'missing scene_dir: {scene_dir}')
    if not rgb_dir.exists():
        blockers.append(f'missing rgb dir: {rgb_dir}')
    if not depth_dir.exists():
        blockers.append(f'missing depth dir: {depth_dir}')
    if not cam_k_path.exists():
        blockers.append(f'missing cam_K.txt: {cam_k_path}')
    if not mesh_path.exists():
        blockers.append(f'missing mesh_path: {mesh_path}')
    if not run_demo_path.exists():
        blockers.append(f'missing run_demo.py: {run_demo_path}')

    uid = os.getuid()
    gid = os.getgid()
    container_home = '/tmp/foundationpose_home'
    xdg_cache_home = f'{container_home}/.cache'
    mpl_config_dir = f'{container_home}/.config/matplotlib'
    torch_extensions_dir = '/tmp/torch_extensions'
    setup_env_cmd = ' && '.join([
        f'mkdir -p {shlex.quote(container_home)}',
        f'mkdir -p {shlex.quote(xdg_cache_home)}',
        f'mkdir -p {shlex.quote(mpl_config_dir)}',
        f'mkdir -p {shlex.quote(torch_extensions_dir)}',
        f'export HOME={shlex.quote(container_home)}',
        f'export XDG_CACHE_HOME={shlex.quote(xdg_cache_home)}',
        f'export MPLCONFIGDIR={shlex.quote(mpl_config_dir)}',
        f'export TORCH_EXTENSIONS_DIR={shlex.quote(torch_extensions_dir)}',
    ])
    persistent_name = args.persistent_container_name.strip()
    exec_shell = setup_env_cmd + ' && ' + ' '.join([
        'python', 'run_demo.py',
        '--mesh_file', shlex.quote(str(mesh_path)),
        '--test_scene_dir', shlex.quote(str(scene_dir)),
        '--debug_dir', shlex.quote(str(output_dir)),
        '--debug', str(args.debug),
        '--est_refine_iter', str(args.est_refine_iter),
        '--track_refine_iter', str(args.track_refine_iter),
    ])
    cmd = [
        'docker', 'run', '--rm', '--gpus', str(args.gpus),
        '--user', f'{uid}:{gid}',
        '-v', f'{repo_root}:{repo_root}',
        '-w', str(fp_repo),
        args.image,
        'bash', '-lc',
        exec_shell,
    ]

    print('[FoundationPose Docker] command:')
    print(' '.join(shlex.quote(x) for x in cmd))
    if blockers:
        print('[FoundationPose Docker][BLOCKERS]')
        for b in blockers:
            print(' -', b)
        raise SystemExit(2)

    if args.ensure_only:
        if not persistent_name:
            raise SystemExit('--ensure_only requires --persistent_container_name')
        ensure_persistent_container(
            name=persistent_name,
            repo_root=repo_root,
            fp_repo=fp_repo,
            image=args.image,
            gpus=args.gpus,
            uid=uid,
            gid=gid,
            setup_env_cmd=setup_env_cmd,
        )
        return

    if args.run and not args.dry_run:
        shutil.rmtree(output_dir, ignore_errors=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        if persistent_name:
            ensure_persistent_container(
                name=persistent_name,
                repo_root=repo_root,
                fp_repo=fp_repo,
                image=args.image,
                gpus=args.gpus,
                uid=uid,
                gid=gid,
                setup_env_cmd=setup_env_cmd,
            )
            exec_cmd = ['docker', 'exec', persistent_name, 'bash', '-lc', exec_shell]
            subprocess.run(exec_cmd, check=True)
        else:
            subprocess.run(cmd, check=True)
    else:
        print('[FoundationPose Docker] dry-run only; use --run to execute.')


if __name__ == '__main__':
    main()
