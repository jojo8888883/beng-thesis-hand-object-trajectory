#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
LOCAL_RESULTS_ROOT = REPO_ROOT / "runs" / "generated_video_smoke"
REMOTE_REPO_ROOT = Path(".")
REMOTE_RESULTS_ROOT = REMOTE_REPO_ROOT / "runs" / "generated_video_smoke"
REMOTE_PYTHON = Path("python")
REMOTE_HAMER_REPO = REMOTE_REPO_ROOT / "third-party/handobj_pose/hands/external/hamer_depth"
REMOTE_HAMER_CKPT = REMOTE_REPO_ROOT / "third-party/handobj_pose/hands/external/hamer_depth/_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
REMOTE_PIOM_R16B = REMOTE_REPO_ROOT / "_DATA/paper_repro/dexycb/derived/piom_training_runs/engineering_exploratory_piom_v1_modalityfix_s0_pt5s_ft320_lr1e5_temporalplusscale_20260412_r16b/finetune_last.pt"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stage_now() -> tuple[str, float]:
    return utc_now(), time.perf_counter()


def seconds_since(start_perf: float) -> float:
    return round(float(time.perf_counter() - start_perf), 3)


def run_local(cmd: list[str], *, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=True, text=True, capture_output=True, timeout=timeout)


def _is_transient_ssh_error(proc: subprocess.CompletedProcess[str] | None, exc: Exception | None) -> bool:
    text = ""
    if proc is not None:
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 255:
            return False
    elif isinstance(exc, subprocess.CalledProcessError):
        text = (exc.stdout or "") + "\n" + (exc.stderr or "")
        if exc.returncode != 255:
            return False
    else:
        return False
    text = text.lower()
    if not text.strip():
        return True
    if any(
        marker in text
        for marker in (
            "connection reset",
            "connection closed",
            "kex_exchange_identification",
            "broken pipe",
        )
    ):
        return True
    return True


def run_ssh(host: str, cmd: str, *, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    argv = ["ssh", host, cmd]
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            return run_local(argv, timeout=timeout)
        except subprocess.CalledProcessError as exc:
            last_exc = exc
            if attempt == 2 or not _is_transient_ssh_error(None, exc):
                raise
            time.sleep(1.5 * (attempt + 1))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"ssh command failed without exception detail: {argv}")


def run_rsync(src: str, dst: str, *, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    argv = ["rsync", "-az", src, dst]
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            return run_local(argv, timeout=timeout)
        except subprocess.CalledProcessError as exc:
            last_exc = exc
            if attempt == 2 or not _is_transient_ssh_error(None, exc):
                raise
            time.sleep(1.5 * (attempt + 1))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"rsync command failed without exception detail: {argv}")


def remote_bash(cmd: str) -> str:
    return f"bash -lc {json.dumps(cmd)}"


def remote_python(
    script_path: Path,
    args: list[str],
    *,
    cwd: Path | None = None,
    pythonpath: list[Path] | None = None,
) -> str:
    workdir = cwd if cwd is not None else REMOTE_REPO_ROOT
    pythonpath_items = pythonpath if pythonpath is not None else [REMOTE_REPO_ROOT]
    pythonpath_str = ":".join(str(x) for x in pythonpath_items)
    cmd = f"cd {workdir} && PYTHONPATH={pythonpath_str} {REMOTE_PYTHON} {script_path}"
    if args:
        cmd += " " + " ".join(json.dumps(str(x)) for x in args)
    return cmd


def parse_gpu_list(raw: str) -> list[int]:
    gpus: list[int] = []
    for line in raw.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
            util = float(parts[1])
            mem = float(parts[2])
        except ValueError:
            continue
        if util < 10.0 and mem < 500.0:
            gpus.append(idx)
    return gpus


def pick_free_gpu(host: str) -> int:
    proc = run_ssh(
        host,
        remote_bash("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits"),
        timeout=20,
    )
    free = parse_gpu_list(proc.stdout)
    return free[0] if free else 0


def resolve_local_model_dir(local_clip_dir: Path) -> tuple[str, Path]:
    cad_info = local_clip_dir / "cad.info"
    raw = cad_info.read_text(encoding="utf-8").strip()
    raw_path = Path(raw)
    if raw_path.is_absolute():
        model_dir = raw_path
    else:
        resource_root = local_clip_dir.parents[2]
        model_dir = (resource_root / raw_path).resolve()
    if not model_dir.exists():
        raise FileNotFoundError(f"missing local model dir referenced by cad.info: {model_dir}")
    return raw, model_dir


@dataclass
class StageRecord:
    stage_name: str
    clip_name: str
    start_time: str
    end_time: str
    duration_sec: float
    status: str
    input_ready: bool
    output_ready: bool
    gpu_used: bool
    manual_ops: bool
    notes: str


@dataclass
class SmokeContext:
    host: str
    local_clip_dir: Path
    local_run_dir: Path
    remote_run_dir: Path
    remote_clip_dir: Path
    remote_gpu: int
    timings: list[StageRecord] = field(default_factory=list)
    failed_stage: str = ""
    failure_reason: str = ""


def append_stage(
    ctx: SmokeContext,
    *,
    stage_name: str,
    start_time: str,
    start_perf: float,
    status: str,
    input_ready: bool,
    output_ready: bool,
    gpu_used: bool,
    manual_ops: bool,
    notes: str,
) -> None:
    ctx.timings.append(
        StageRecord(
            stage_name=stage_name,
            clip_name=ctx.local_clip_dir.name,
            start_time=start_time,
            end_time=utc_now(),
            duration_sec=seconds_since(start_perf),
            status=status,
            input_ready=input_ready,
            output_ready=output_ready,
            gpu_used=gpu_used,
            manual_ops=manual_ops,
            notes=notes,
        )
    )


def write_local_summary(ctx: SmokeContext, extra: dict[str, object] | None = None) -> Path:
    payload = {
        "generated_at_utc": utc_now(),
        "host": ctx.host,
        "clip_name": ctx.local_clip_dir.name,
        "local_clip_dir": str(ctx.local_clip_dir),
        "local_run_dir": str(ctx.local_run_dir),
        "remote_run_dir": str(ctx.remote_run_dir),
        "gpu": ctx.remote_gpu,
        "failed_stage": ctx.failed_stage,
        "failure_reason": ctx.failure_reason,
        "timings": [record.__dict__ for record in ctx.timings],
    }
    if extra:
        payload.update(extra)
    out_path = ctx.local_run_dir / "smoke_summary.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (ctx.local_run_dir / "timing.json").write_text(json.dumps(payload["timings"], indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def sync_new_scripts_to_remote(host: str) -> None:
    files = [
        REPO_ROOT / "perception/datasets/generated_video/generated_video_pipeline.py",
        REPO_ROOT / "perception/runners/run_foundationpose_docker.py",
        REPO_ROOT / "piom/tools/run_single_sequence_inference.py",
        REPO_ROOT / "scripts/figures/render_generated_video_before_after.py",
    ]
    for file_path in files:
        rel = file_path.relative_to(REPO_ROOT)
        remote_path = REMOTE_REPO_ROOT / rel
        run_ssh(host, remote_bash(f"mkdir -p {remote_path.parent}"))
        run_rsync(str(file_path), f"{host}:{remote_path}")


def run_stage(ctx: SmokeContext, stage_name: str, func, *, gpu_used: bool = False, manual_ops: bool = False):
    start_time, start_perf = stage_now()
    try:
        notes = func()
        append_stage(
            ctx,
            stage_name=stage_name,
            start_time=start_time,
            start_perf=start_perf,
            status="pass",
            input_ready=True,
            output_ready=True,
            gpu_used=gpu_used,
            manual_ops=manual_ops,
            notes=notes,
        )
    except Exception as exc:
        ctx.failed_stage = stage_name
        ctx.failure_reason = str(exc)
        append_stage(
            ctx,
            stage_name=stage_name,
            start_time=start_time,
            start_perf=start_perf,
            status="fail",
            input_ready=True,
            output_ready=False,
            gpu_used=gpu_used,
            manual_ops=manual_ops,
            notes=str(exc),
        )
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a generated-video single-clip PIOM smoke test with remote timing")
    ap.add_argument("--local_clip_dir", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--skip_sync_scripts", action="store_true")
    args = ap.parse_args()

    local_clip_dir = Path(args.local_clip_dir).resolve()
    run_id = f"{local_clip_dir.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    local_run_dir = (LOCAL_RESULTS_ROOT / run_id).resolve()
    local_run_dir.mkdir(parents=True, exist_ok=True)
    remote_run_dir = REMOTE_RESULTS_ROOT / run_id
    remote_clip_dir = remote_run_dir / "source_clip" / local_clip_dir.name
    remote_gpu = pick_free_gpu(args.host)
    ctx = SmokeContext(
        host=args.host,
        local_clip_dir=local_clip_dir,
        local_run_dir=local_run_dir,
        remote_run_dir=remote_run_dir,
        remote_clip_dir=remote_clip_dir,
        remote_gpu=remote_gpu,
    )

    if not args.skip_sync_scripts:
        sync_new_scripts_to_remote(args.host)

    def stage_asset_check_local() -> str:
        rgb_dir = local_clip_dir / "rgb"
        if not rgb_dir.exists():
            raise FileNotFoundError(f"missing rgb dir: {rgb_dir}")
        frame_count = len(list(rgb_dir.glob("*.png")))
        for name in ("depth_000000.png", "cam_K.txt", "cad.info"):
            if not (local_clip_dir / name).exists():
                raise FileNotFoundError(f"missing {name}: {local_clip_dir / name}")
        return f"frame_count={frame_count}"

    def stage_upload_remote() -> str:
        run_ssh(args.host, remote_bash(f"mkdir -p {remote_clip_dir}"))
        run_rsync(f"{local_clip_dir}/", f"{args.host}:{remote_clip_dir}/")
        cad_raw, local_model_dir = resolve_local_model_dir(local_clip_dir)
        remote_model_dir = remote_clip_dir / cad_raw
        run_ssh(args.host, remote_bash(f"mkdir -p {remote_model_dir}"))
        run_rsync(f"{local_model_dir}/", f"{args.host}:{remote_model_dir}/")
        return f"uploaded_to={remote_clip_dir}; model_dir={remote_model_dir}"

    def stage_asset_check_remote() -> str:
        cmd = (
            f"test -d {remote_clip_dir/'rgb'} && "
            f"test -f {remote_clip_dir/'depth_000000.png'} && "
            f"test -f {remote_clip_dir/'cam_K.txt'} && "
            f"test -f {remote_clip_dir/'cad.info'}"
        )
        run_ssh(args.host, remote_bash(cmd))
        return "remote_assets_ok"

    remote_hand_scene = remote_run_dir / "hand_scene"
    remote_fp_scene = remote_run_dir / "foundationpose_scene"
    remote_artifacts = remote_run_dir / "artifacts"
    remote_package_root = remote_run_dir / "packages"
    remote_parsed_root = remote_run_dir / "parsed"
    remote_prediction_npz = remote_artifacts / "piom_prediction.npz"
    remote_proxy_json = remote_artifacts / "proxy_summary.json"
    remote_figure_png = remote_artifacts / "before_after_keyframes.png"
    remote_hand_sequence = remote_artifacts / "hand_sequence.npz"
    remote_object_sequence = remote_artifacts / "object_sequence.npz"
    remote_package_dir = remote_package_root / local_clip_dir.name
    remote_parsed_sequence = remote_parsed_root / f"{local_clip_dir.name}.npz"

    def stage_prepare_hand_scene() -> str:
        cmd = remote_python(
            REMOTE_REPO_ROOT / "perception/datasets/generated_video/generated_video_pipeline.py",
            [
                "prepare_hand_scene",
                "--clip_dir", remote_clip_dir,
                "--output_dir", remote_hand_scene,
                "--hand_side", "right",
            ],
        )
        proc = run_ssh(args.host, remote_bash(cmd), timeout=300)
        return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "hand_scene_prepared"

    def stage_hamer_infer() -> str:
        cmd = remote_python(
            REMOTE_REPO_ROOT / "perception/runners/hamer_bbox_side_runner.py",
            [
                "--img_folder", remote_hand_scene / "rgb",
                "--bbox_json", remote_hand_scene / "bbox.json",
                "--side_json", remote_hand_scene / "side.json",
                "--out_folder", remote_hand_scene / "hamer_raw_output",
                "--checkpoint", REMOTE_HAMER_CKPT,
                "--device", f"cuda:{ctx.remote_gpu}",
            ],
            cwd=REMOTE_HAMER_REPO,
            pythonpath=[REMOTE_REPO_ROOT, REMOTE_HAMER_REPO],
        )
        run_ssh(args.host, remote_bash(cmd), timeout=3600)
        return f"gpu={ctx.remote_gpu}"

    def stage_hamer_export() -> str:
        cmd1 = remote_python(
            REMOTE_REPO_ROOT / "perception/exporters/hamer_exporter.py",
            [
                "--seq_dir", remote_hand_scene,
                "--allow_placeholder",
            ],
        )
        cmd2 = remote_python(
            REMOTE_REPO_ROOT / "perception/datasets/generated_video/generated_video_pipeline.py",
            [
                "export_hand_sequence",
                "--scene_dir", remote_hand_scene,
                "--output_file", remote_hand_sequence,
            ],
        )
        run_ssh(args.host, remote_bash(f"{cmd1} && {cmd2}"), timeout=300)
        return f"hand_sequence={remote_hand_sequence}"

    def stage_prepare_fp_scene() -> str:
        cmd = remote_python(
            REMOTE_REPO_ROOT / "perception/datasets/generated_video/generated_video_pipeline.py",
            [
                "prepare_fp_scene",
                "--clip_dir", remote_clip_dir,
                "--output_dir", remote_fp_scene,
            ],
        )
        run_ssh(args.host, remote_bash(cmd), timeout=300)
        return "fp_scene_prepared"

    def stage_foundationpose_infer() -> str:
        cmd = remote_python(
            REMOTE_REPO_ROOT / "perception/runners/run_foundationpose_docker.py",
            [
                "--scene_dir", remote_fp_scene,
                "--gpus", f"device={ctx.remote_gpu}",
                "--run",
            ],
        )
        run_ssh(args.host, remote_bash(cmd), timeout=5400)
        return f"gpu={ctx.remote_gpu}"

    def stage_foundationpose_export() -> str:
        cmd1 = remote_python(
            REMOTE_REPO_ROOT / "perception/exporters/foundationpose_exporter.py",
            [
                "--seq_dir", remote_fp_scene,
                "--allow_placeholder",
            ],
        )
        cmd2 = remote_python(
            REMOTE_REPO_ROOT / "perception/datasets/generated_video/generated_video_pipeline.py",
            [
                "export_object_sequence",
                "--scene_dir", remote_fp_scene,
                "--output_file", remote_object_sequence,
            ],
        )
        run_ssh(args.host, remote_bash(f"{cmd1} && {cmd2}"), timeout=300)
        return f"object_sequence={remote_object_sequence}"

    def stage_build_package() -> str:
        cmd = remote_python(
            REMOTE_REPO_ROOT / "perception/datasets/generated_video/generated_video_pipeline.py",
            [
                "export_package",
                "--clip_dir", remote_clip_dir,
                "--foundationpose_scene_dir", remote_fp_scene,
                "--hand_sequence_file", remote_hand_sequence,
                "--object_sequence_file", remote_object_sequence,
                "--output_dir", remote_package_dir,
            ],
        )
        run_ssh(args.host, remote_bash(cmd), timeout=300)
        return f"package={remote_package_dir}"

    def stage_validate_package() -> str:
        cmd = remote_python(
            REMOTE_REPO_ROOT / "perception/validation/validate_piom_package.py",
            [
                "--package_dir", remote_package_dir,
                "--mode", "brief",
                "--strict-shape",
            ],
        )
        proc = run_ssh(args.host, remote_bash(cmd), timeout=300)
        return proc.stdout.strip()

    def stage_build_parsed() -> str:
        cmd = remote_python(
            REMOTE_REPO_ROOT / "piom/data/build_dexycb_parsed_sequences.py",
            [
                "--package_root", remote_package_root,
                "--output_root", remote_parsed_root,
                "--hand_semantics", "stored",
                "--limit", "1",
            ],
        )
        run_ssh(args.host, remote_bash(cmd), timeout=300)
        return f"parsed_sequence={remote_parsed_sequence}"

    def stage_piom_infer() -> str:
        cmd = remote_python(
            REMOTE_REPO_ROOT / "piom/tools/run_single_sequence_inference.py",
            [
                "infer",
                "--parsed_sequence", remote_parsed_sequence,
                "--checkpoint", REMOTE_PIOM_R16B,
                "--output_npz", remote_prediction_npz,
                "--device", f"cuda:{ctx.remote_gpu}",
            ],
        )
        run_ssh(args.host, remote_bash(cmd), timeout=1800)
        return f"prediction={remote_prediction_npz}"

    def stage_proxy_stats() -> str:
        cmd = remote_python(
            REMOTE_REPO_ROOT / "piom/tools/run_single_sequence_inference.py",
            [
                "proxy",
                "--prediction_npz", remote_prediction_npz,
                "--output_json", remote_proxy_json,
            ],
        )
        run_ssh(args.host, remote_bash(cmd), timeout=300)
        return f"proxy={remote_proxy_json}"

    def stage_figure_export() -> str:
        cmd = remote_python(
            REMOTE_REPO_ROOT / "scripts/figures/render_generated_video_before_after.py",
            [
                "--prediction_npz", remote_prediction_npz,
                "--output_png", remote_figure_png,
            ],
        )
        run_ssh(args.host, remote_bash(cmd), timeout=300)
        return f"figure={remote_figure_png}"

    def stage_manual_review() -> str:
        local_artifacts = ctx.local_run_dir / "remote_artifacts"
        local_artifacts.mkdir(parents=True, exist_ok=True)
        run_rsync(f"{args.host}:{remote_run_dir}/", f"{local_artifacts}/")
        return f"synced_to={local_artifacts}"

    extra: dict[str, object] = {}
    try:
        run_stage(ctx, "asset_check_local", stage_asset_check_local)
        run_stage(ctx, "upload_remote", stage_upload_remote)
        run_stage(ctx, "asset_check_remote", stage_asset_check_remote)
        run_stage(ctx, "prepare_hand_scene", stage_prepare_hand_scene)
        run_stage(ctx, "hamer_infer", stage_hamer_infer, gpu_used=True)
        run_stage(ctx, "hamer_export", stage_hamer_export)
        run_stage(ctx, "prepare_fp_scene", stage_prepare_fp_scene)
        run_stage(ctx, "foundationpose_infer", stage_foundationpose_infer, gpu_used=True)
        run_stage(ctx, "foundationpose_export", stage_foundationpose_export)
        run_stage(ctx, "build_piom_package", stage_build_package)
        run_stage(ctx, "validate_piom_package", stage_validate_package)
        run_stage(ctx, "build_parsed_sequence", stage_build_parsed)
        run_stage(ctx, "piom_infer", stage_piom_infer, gpu_used=True)
        run_stage(ctx, "proxy_stats", stage_proxy_stats)
        run_stage(ctx, "figure_export", stage_figure_export)
        run_stage(ctx, "manual_review", stage_manual_review)
        ctx.failed_stage = ""
        ctx.failure_reason = ""
        extra["smoke_pass"] = True
    except Exception:
        extra["smoke_pass"] = False
        try:
            stage_manual_review()
        except Exception:
            pass
        raise
    finally:
        summary_path = write_local_summary(ctx, extra=extra)
        try:
            run_ssh(args.host, remote_bash(f"mkdir -p {remote_run_dir}"))
            run_rsync(str(summary_path), f"{args.host}:{remote_run_dir / 'smoke_summary.json'}")
            run_rsync(str(ctx.local_run_dir / 'timing.json'), f"{args.host}:{remote_run_dir / 'timing.json'}")
        except Exception:
            pass
        print(summary_path)


if __name__ == "__main__":
    main()
