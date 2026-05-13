#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_ROOT = REPO_ROOT / "gen_dataset" / "gen_datas"
DEFAULT_BATCH_ROOT_PARENT = REPO_ROOT / "runs" / "generated_video_batch"
PIPELINE_SCRIPT = REPO_ROOT / "perception/datasets/generated_video/generated_video_pipeline.py"
HAMER_EXPORTER = REPO_ROOT / "perception/exporters/hamer_exporter.py"
FOUNDATIONPOSE_EXPORTER = REPO_ROOT / "perception/exporters/foundationpose_exporter.py"
HAMER_BATCH_RUNNER = REPO_ROOT / "perception/runners/ops/hamer_scene_batch_runner.py"
FOUNDATIONPOSE_BATCH_RUNNER = REPO_ROOT / "perception/runners/foundationpose_scene_batch_runner.py"
FOUNDATIONPOSE_DOCKER_RUNNER = REPO_ROOT / "perception/runners/run_foundationpose_docker.py"
PARSED_BUILDER = REPO_ROOT / "piom/data/build_dexycb_parsed_sequences.py"
PIOM_BATCH_RUNNER = REPO_ROOT / "piom/tools/run_batch_sequence_inference.py"
HAMER_REPO = REPO_ROOT / "third-party/handobj_pose/hands/external/hamer_depth"
DEFAULT_HAMER_CHECKPOINT = HAMER_REPO / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
DEFAULT_PIOM_CHECKPOINT = REPO_ROOT / "_DATA/paper_repro/dexycb/derived/piom_training_runs/engineering_exploratory_piom_v1_modalityfix_s0_pt5s_ft320_lr1e5_temporalplusscale_20260412_r16b/finetune_last.pt"
PYTHON_BIN = Path(sys.executable)

STAGES = (
    "prepare_hand_scene",
    "prepare_fp_scene",
    "hamer_infer",
    "export_hand_sequence",
    "foundationpose_infer",
    "export_object_sequence",
    "build_piom_package",
    "build_parsed_sequence",
    "piom_infer",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        check=check,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
    )


def clip_names_from_file(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.append(line)
    return out


def list_dataset_clips(dataset_root: Path) -> list[str]:
    return sorted(p.name for p in dataset_root.iterdir() if p.is_dir())


def batch_name_from_root(batch_root: Path) -> str:
    return batch_root.name


def ensure_stage_record(clip_state: dict, stage_name: str) -> dict:
    stages = clip_state.setdefault("stages", {})
    record = stages.get(stage_name)
    if record is None:
        record = {
            "status": "pending",
            "updated_at_utc": "",
            "duration_sec": 0.0,
            "notes": "",
        }
        stages[stage_name] = record
    return record


def compute_summary(status_payload: dict) -> dict:
    clips = status_payload.get("clips", {})
    summary: dict[str, dict[str, int]] = {}
    for stage_name in STAGES:
        counts = {"pending": 0, "pass": 0, "fail": 0, "skipped": 0}
        for clip_state in clips.values():
            stage = clip_state.get("stages", {}).get(stage_name)
            key = stage["status"] if stage else "pending"
            counts[key] = counts.get(key, 0) + 1
        summary[stage_name] = counts
    return summary


def load_manifest(batch_root: Path) -> dict:
    return read_json(batch_root / "manifest.json")


def load_status(batch_root: Path) -> dict:
    return read_json(batch_root / "status.json")


def save_status(batch_root: Path, payload: dict) -> None:
    payload["updated_at_utc"] = utc_now()
    payload["summary"] = compute_summary(payload)
    write_json(batch_root / "status.json", payload)


def resolve_clip_paths(batch_root: Path, dataset_root: Path, clip_name: str) -> dict[str, Path]:
    clip_run_root = batch_root / "clips" / clip_name
    artifacts_root = clip_run_root / "artifacts"
    return {
        "clip_dir": dataset_root / clip_name,
        "clip_run_root": clip_run_root,
        "hand_scene_dir": clip_run_root / "hand_scene",
        "fp_scene_dir": clip_run_root / "foundationpose_scene",
        "hamer_raw_output_dir": clip_run_root / "hand_scene" / "hamer_raw_output",
        "fp_raw_output_dir": clip_run_root / "foundationpose_scene" / "foundationpose_raw_output",
        "fp_export_dir": clip_run_root / "foundationpose_scene" / "foundationpose_output_mirror_fix",
        "artifacts_root": artifacts_root,
        "hand_sequence_file": artifacts_root / "hand_sequence.npz",
        "object_sequence_file": artifacts_root / "object_sequence.npz",
        "package_dir": batch_root / "packages" / clip_name,
        "parsed_file": batch_root / "parsed" / f"{clip_name}.npz",
        "piom_prediction_file": batch_root / "piom_predictions" / f"{clip_name}.npz",
    }


def validate_requested_clips(dataset_root: Path, requested: list[str]) -> list[str]:
    seen = set()
    ordered: list[str] = []
    for clip_name in requested:
        if clip_name in seen:
            continue
        clip_dir = dataset_root / clip_name
        if not clip_dir.is_dir():
            raise FileNotFoundError(f"missing clip under dataset_root: {clip_name}")
        ordered.append(clip_name)
        seen.add(clip_name)
    if not ordered:
        raise RuntimeError("no clips selected")
    return ordered


def pick_clips(manifest: dict, requested: list[str] | None) -> list[str]:
    clips = manifest["clip_names"]
    if not requested:
        return clips
    clip_set = set(clips)
    missing = [name for name in requested if name not in clip_set]
    if missing:
        raise RuntimeError(f"requested clips are not in this batch manifest: {missing}")
    return [name for name in clips if name in set(requested)]


def runtime_root(batch_root: Path) -> Path:
    root = batch_root / "_runtime"
    root.mkdir(parents=True, exist_ok=True)
    return root


def write_stage_list(batch_root: Path, stage_name: str, entries: list[str]) -> Path:
    path = runtime_root(batch_root) / f"{stage_name}_inputs.txt"
    path.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")
    return path


def build_hamer_env() -> dict[str, str]:
    env = dict(os.environ)
    pythonpath_items = [str(REPO_ROOT), str(HAMER_REPO)]
    existing = env.get("PYTHONPATH", "").strip()
    if existing:
        pythonpath_items.append(existing)
    env["PYTHONPATH"] = ":".join(pythonpath_items)
    return env


def build_repo_env() -> dict[str, str]:
    env = dict(os.environ)
    pythonpath_items = [str(REPO_ROOT)]
    existing = env.get("PYTHONPATH", "").strip()
    if existing:
        pythonpath_items.append(existing)
    env["PYTHONPATH"] = ":".join(pythonpath_items)
    return env


def parse_runner_summary(summary_path: Path, *, key_field: str = "scene_dir") -> dict[str, dict]:
    payload = read_json(summary_path)
    items = payload.get("items", [])
    summary_map: dict[str, dict] = {}
    for item in items:
        key = item.get(key_field)
        if isinstance(key, str):
            summary_map[str(Path(key).resolve())] = item
    return summary_map


def init_batch(args: argparse.Namespace) -> None:
    dataset_root = Path(args.dataset_root).resolve()
    batch_root = Path(args.batch_root).resolve()
    if (batch_root / "manifest.json").exists() and not args.overwrite:
        raise RuntimeError(f"batch already exists: {batch_root}")

    requested: list[str] = []
    if args.clip_list_file:
        requested.extend(clip_names_from_file(Path(args.clip_list_file).resolve()))
    requested.extend(args.clips)
    if args.all_clips:
        requested = list_dataset_clips(dataset_root)
    requested = validate_requested_clips(dataset_root, requested)

    batch_root.mkdir(parents=True, exist_ok=True)
    (batch_root / "clips").mkdir(parents=True, exist_ok=True)
    (batch_root / "packages").mkdir(parents=True, exist_ok=True)
    (batch_root / "parsed").mkdir(parents=True, exist_ok=True)

    manifest = {
        "created_at_utc": utc_now(),
        "batch_name": batch_name_from_root(batch_root),
        "batch_root": str(batch_root),
        "dataset_root": str(dataset_root),
        "clip_names": requested,
        "defaults": {
            "hand_side": args.hand_side,
            "anchor_frames": args.anchor_frames,
            "bbox_expand": args.bbox_expand,
            "hand_semantics": args.hand_semantics,
        },
        "stage_order": list(STAGES),
    }
    status = {
        "created_at_utc": utc_now(),
        "batch_name": manifest["batch_name"],
        "batch_root": str(batch_root),
        "dataset_root": str(dataset_root),
        "clips": {
            clip_name: {
                "clip_dir": str(dataset_root / clip_name),
                "stages": {},
            }
            for clip_name in requested
        },
    }
    save_status(batch_root, status)
    write_json(batch_root / "manifest.json", manifest)
    print(batch_root / "manifest.json")
    print(json.dumps({"clip_count": len(requested), "batch_root": str(batch_root)}, ensure_ascii=False))


def stage_prepare_hand_scene(manifest: dict, paths: dict[str, Path]) -> str:
    defaults = manifest["defaults"]
    cmd = [
        str(PYTHON_BIN),
        str(PIPELINE_SCRIPT),
        "prepare_hand_scene",
        "--clip_dir",
        str(paths["clip_dir"]),
        "--output_dir",
        str(paths["hand_scene_dir"]),
        "--hand_side",
        str(defaults["hand_side"]),
        "--anchor_frames",
        ",".join(str(x) for x in defaults["anchor_frames"]),
        "--bbox_expand",
        str(defaults["bbox_expand"]),
    ]
    proc = run_cmd(cmd)
    return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "hand_scene_prepared"


def stage_prepare_fp_scene(paths: dict[str, Path]) -> str:
    cmd = [
        str(PYTHON_BIN),
        str(PIPELINE_SCRIPT),
        "prepare_fp_scene",
        "--clip_dir",
        str(paths["clip_dir"]),
        "--output_dir",
        str(paths["fp_scene_dir"]),
    ]
    proc = run_cmd(cmd)
    return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "fp_scene_prepared"


def stage_export_hand_sequence(paths: dict[str, Path]) -> str:
    if not (paths["hand_scene_dir"] / "hamer_raw_output").exists():
        raise RuntimeError(f"missing hamer_raw_output for {paths['hand_scene_dir']}")
    run_cmd(
        [
            str(PYTHON_BIN),
            str(HAMER_EXPORTER),
            "--seq_dir",
            str(paths["hand_scene_dir"]),
            "--allow_placeholder",
        ]
    )
    proc = run_cmd(
        [
            str(PYTHON_BIN),
            str(PIPELINE_SCRIPT),
            "export_hand_sequence",
            "--scene_dir",
            str(paths["hand_scene_dir"]),
            "--output_file",
            str(paths["hand_sequence_file"]),
        ]
    )
    return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else str(paths["hand_sequence_file"])


def stage_export_object_sequence(paths: dict[str, Path]) -> str:
    if not (paths["fp_scene_dir"] / "foundationpose_raw_output").exists():
        raise RuntimeError(f"missing foundationpose_raw_output for {paths['fp_scene_dir']}")
    run_cmd(
        [
            str(PYTHON_BIN),
            str(FOUNDATIONPOSE_EXPORTER),
            "--seq_dir",
            str(paths["fp_scene_dir"]),
            "--allow_placeholder",
        ]
    )
    proc = run_cmd(
        [
            str(PYTHON_BIN),
            str(PIPELINE_SCRIPT),
            "export_object_sequence",
            "--scene_dir",
            str(paths["fp_scene_dir"]),
            "--output_file",
            str(paths["object_sequence_file"]),
        ]
    )
    return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else str(paths["object_sequence_file"])


def stage_build_piom_package(paths: dict[str, Path]) -> str:
    proc = run_cmd(
        [
            str(PYTHON_BIN),
            str(PIPELINE_SCRIPT),
            "export_package",
            "--clip_dir",
            str(paths["clip_dir"]),
            "--foundationpose_scene_dir",
            str(paths["fp_scene_dir"]),
            "--hand_sequence_file",
            str(paths["hand_sequence_file"]),
            "--object_sequence_file",
            str(paths["object_sequence_file"]),
            "--output_dir",
            str(paths["package_dir"]),
        ]
    )
    return proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else str(paths["package_dir"])


def stage_build_parsed_sequence(manifest: dict, batch_root: Path, selected_clips: list[str]) -> str:
    defaults = manifest["defaults"]
    package_root = batch_root / "packages"
    output_root = batch_root / "parsed"
    proc = run_cmd(
        [
            str(PYTHON_BIN),
            str(PARSED_BUILDER),
            "--package_root",
            str(package_root),
            "--output_root",
            str(output_root),
            "--skip_existing",
            "--hand_semantics",
            str(defaults["hand_semantics"]),
        ],
        cwd=REPO_ROOT,
        env=build_repo_env(),
    )
    return proc.stdout.strip()


def run_hamer_batch_stage(
    *,
    batch_root: Path,
    dataset_root: Path,
    selected_clips: list[str],
    args: argparse.Namespace,
) -> tuple[dict[str, dict], str]:
    scene_dirs: list[str] = []
    for clip_name in selected_clips:
        paths = resolve_clip_paths(batch_root, dataset_root, clip_name)
        if (paths["hand_scene_dir"] / "scene_manifest.json").exists():
            scene_dirs.append(str(paths["hand_scene_dir"].resolve()))
    scene_list_path = write_stage_list(batch_root, "hamer_infer", scene_dirs)
    summary_path = runtime_root(batch_root) / "hamer_infer_summary.json"
    cmd = [
        str(PYTHON_BIN),
        str(HAMER_BATCH_RUNNER),
        "--scene_list",
        str(scene_list_path),
        "--checkpoint",
        str(Path(args.hamer_checkpoint).resolve()),
        "--device",
        str(args.device),
        "--batch_size",
        str(args.hamer_batch_size),
        "--rescale_factor",
        str(args.hamer_rescale_factor),
        "--summary_path",
        str(summary_path),
    ]
    proc = run_cmd(cmd, cwd=HAMER_REPO, env=build_hamer_env(), check=False)
    if not summary_path.exists():
        stderr = proc.stderr.strip()
        stdout = proc.stdout.strip()
        detail = stderr or stdout or f"command failed with code {proc.returncode}"
        raise RuntimeError(detail)
    return parse_runner_summary(summary_path), (proc.stdout + "\n" + proc.stderr).strip()


def run_foundationpose_batch_stage(
    *,
    batch_root: Path,
    dataset_root: Path,
    selected_clips: list[str],
    args: argparse.Namespace,
) -> tuple[dict[str, dict], str]:
    scene_dirs: list[str] = []
    for clip_name in selected_clips:
        paths = resolve_clip_paths(batch_root, dataset_root, clip_name)
        if (paths["fp_scene_dir"] / "scene_manifest.json").exists():
            scene_dirs.append(str(paths["fp_scene_dir"].resolve()))
    scene_list_path = write_stage_list(batch_root, "foundationpose_infer", scene_dirs)
    summary_path = runtime_root(batch_root) / "foundationpose_infer_summary.json"
    persistent_name = args.persistent_container_name.strip() or f"foundationpose-genvideo-batch-gpu{args.gpu}"
    cmd = [
        str(PYTHON_BIN),
        str(FOUNDATIONPOSE_BATCH_RUNNER),
        "--scene_list",
        str(scene_list_path),
        "--python_bin",
        str(PYTHON_BIN),
        "--runner",
        str(FOUNDATIONPOSE_DOCKER_RUNNER),
        "--export_script",
        str(FOUNDATIONPOSE_EXPORTER),
        "--gpu",
        str(args.gpu),
        "--jobs",
        str(args.fp_jobs),
        "--persistent_container_name",
        persistent_name,
        "--summary_path",
        str(summary_path),
    ]
    if args.retry_failed_serially:
        cmd.append("--retry_failed_serially")
    proc = run_cmd(cmd, check=False)
    if not summary_path.exists():
        stderr = proc.stderr.strip()
        stdout = proc.stdout.strip()
        detail = stderr or stdout or f"command failed with code {proc.returncode}"
        raise RuntimeError(detail)
    return parse_runner_summary(summary_path), (proc.stdout + "\n" + proc.stderr).strip()


def run_piom_batch_stage(
    *,
    batch_root: Path,
    dataset_root: Path,
    selected_clips: list[str],
    args: argparse.Namespace,
) -> tuple[dict[str, dict], str]:
    parsed_files: list[str] = []
    for clip_name in selected_clips:
        paths = resolve_clip_paths(batch_root, dataset_root, clip_name)
        if paths["parsed_file"].exists():
            parsed_files.append(str(paths["parsed_file"].resolve()))
    parsed_list_path = write_stage_list(batch_root, "piom_infer", parsed_files)
    summary_path = runtime_root(batch_root) / "piom_infer_summary.json"
    cmd = [
        str(PYTHON_BIN),
        str(PIOM_BATCH_RUNNER),
        "--parsed_list",
        str(parsed_list_path),
        "--checkpoint",
        str(Path(args.piom_checkpoint).resolve()),
        "--output_root",
        str((batch_root / "piom_predictions").resolve()),
        "--proxy_output_root",
        str((batch_root / "piom_proxy").resolve()),
        "--device",
        str(args.piom_device),
        "--summary_path",
        str(summary_path),
    ]
    proc = run_cmd(cmd, cwd=REPO_ROOT, env=build_repo_env(), check=False)
    if not summary_path.exists():
        stderr = proc.stderr.strip()
        stdout = proc.stdout.strip()
        detail = stderr or stdout or f"command failed with code {proc.returncode}"
        raise RuntimeError(detail)
    return parse_runner_summary(summary_path, key_field="parsed_sequence"), (proc.stdout + "\n" + proc.stderr).strip()


def expected_output_exists(stage_name: str, paths: dict[str, Path]) -> bool:
    if stage_name == "prepare_hand_scene":
        return (paths["hand_scene_dir"] / "scene_manifest.json").exists()
    if stage_name == "prepare_fp_scene":
        return (paths["fp_scene_dir"] / "scene_manifest.json").exists()
    if stage_name == "hamer_infer":
        return paths["hamer_raw_output_dir"].exists() and any(paths["hamer_raw_output_dir"].glob("*_raw.npz"))
    if stage_name == "export_hand_sequence":
        return paths["hand_sequence_file"].exists()
    if stage_name == "foundationpose_infer":
        return paths["fp_raw_output_dir"].exists() and any(paths["fp_raw_output_dir"].iterdir())
    if stage_name == "export_object_sequence":
        return paths["object_sequence_file"].exists()
    if stage_name == "build_piom_package":
        return (paths["package_dir"] / "manifest.json").exists()
    if stage_name == "build_parsed_sequence":
        return paths["parsed_file"].exists()
    if stage_name == "piom_infer":
        return paths["piom_prediction_file"].exists()
    raise KeyError(stage_name)


def execute_clip_stage(stage_name: str, manifest: dict, paths: dict[str, Path]) -> str:
    if stage_name == "prepare_hand_scene":
        return stage_prepare_hand_scene(manifest, paths)
    if stage_name == "prepare_fp_scene":
        return stage_prepare_fp_scene(paths)
    if stage_name == "export_hand_sequence":
        return stage_export_hand_sequence(paths)
    if stage_name == "export_object_sequence":
        return stage_export_object_sequence(paths)
    if stage_name == "build_piom_package":
        return stage_build_piom_package(paths)
    raise KeyError(stage_name)


def mark_stage(status_payload: dict, clip_name: str, stage_name: str, *, stage_status: str, notes: str, duration_sec: float) -> None:
    clip_state = status_payload["clips"][clip_name]
    record = ensure_stage_record(clip_state, stage_name)
    record.update(
        {
            "status": stage_status,
            "updated_at_utc": utc_now(),
            "duration_sec": round(float(duration_sec), 3),
            "notes": notes,
        }
    )


def run_stage_command(args: argparse.Namespace) -> None:
    batch_root = Path(args.batch_root).resolve()
    manifest = load_manifest(batch_root)
    status_payload = load_status(batch_root)
    dataset_root = Path(manifest["dataset_root"]).resolve()
    selected_clips = pick_clips(manifest, args.clips)

    if args.stage in {"hamer_infer", "foundationpose_infer", "piom_infer"}:
        if not args.force:
            existing_ready = True
            for clip_name in selected_clips:
                paths = resolve_clip_paths(batch_root, dataset_root, clip_name)
                if not expected_output_exists(args.stage, paths):
                    existing_ready = False
                    break
            if existing_ready:
                for clip_name in selected_clips:
                    mark_stage(
                        status_payload,
                        clip_name,
                        args.stage,
                        stage_status="pass",
                        notes="existing_output_reconciled",
                        duration_sec=0.0,
                    )
                save_status(batch_root, status_payload)
                print(json.dumps({"stage": args.stage, "pass_count": len(selected_clips), "fail_count": 0, "reconciled": True}, ensure_ascii=False))
                return

        start = time.perf_counter()
        if args.stage == "hamer_infer":
            item_map, runner_output = run_hamer_batch_stage(
                batch_root=batch_root,
                dataset_root=dataset_root,
                selected_clips=selected_clips,
                args=args,
            )
        elif args.stage == "foundationpose_infer":
            item_map, runner_output = run_foundationpose_batch_stage(
                batch_root=batch_root,
                dataset_root=dataset_root,
                selected_clips=selected_clips,
                args=args,
            )
        else:
            item_map, runner_output = run_piom_batch_stage(
                batch_root=batch_root,
                dataset_root=dataset_root,
                selected_clips=selected_clips,
                args=args,
            )
        duration = time.perf_counter() - start
        ok_count = 0
        fail_count = 0
        for clip_name in selected_clips:
            paths = resolve_clip_paths(batch_root, dataset_root, clip_name)
            if args.stage == "hamer_infer" and not (paths["hand_scene_dir"] / "scene_manifest.json").exists():
                mark_stage(
                    status_payload,
                    clip_name,
                    args.stage,
                    stage_status="fail",
                    notes="missing hand scene manifest",
                    duration_sec=duration,
                )
                fail_count += 1
                continue
            if args.stage == "foundationpose_infer" and not (paths["fp_scene_dir"] / "scene_manifest.json").exists():
                mark_stage(
                    status_payload,
                    clip_name,
                    args.stage,
                    stage_status="fail",
                    notes="missing foundationpose scene manifest",
                    duration_sec=duration,
                )
                fail_count += 1
                continue
            if args.stage == "piom_infer" and not paths["parsed_file"].exists():
                mark_stage(
                    status_payload,
                    clip_name,
                    args.stage,
                    stage_status="fail",
                    notes="missing parsed sequence",
                    duration_sec=duration,
                )
                fail_count += 1
                continue

            if args.stage == "hamer_infer":
                stage_key = paths["hand_scene_dir"].resolve()
            elif args.stage == "foundationpose_infer":
                stage_key = paths["fp_scene_dir"].resolve()
            else:
                stage_key = paths["parsed_file"].resolve()
            item = item_map.get(str(stage_key), {})
            if not item and args.stage == "hamer_infer":
                item = item_map.get(str(paths["clip_dir"].resolve()), {})
            ok = item.get("status") == "done" and expected_output_exists(args.stage, paths)
            notes = json.dumps(item, ensure_ascii=False) if item else runner_output
            mark_stage(
                status_payload,
                clip_name,
                args.stage,
                stage_status="pass" if ok else "fail",
                notes=notes,
                duration_sec=duration,
            )
            ok_count += 1 if ok else 0
            fail_count += 0 if ok else 1
        save_status(batch_root, status_payload)
        print(json.dumps({"stage": args.stage, "pass_count": ok_count, "fail_count": fail_count}, ensure_ascii=False))
        return

    if args.stage == "build_parsed_sequence":
        start = time.perf_counter()
        notes = stage_build_parsed_sequence(manifest, batch_root, selected_clips)
        duration = time.perf_counter() - start
        for clip_name in selected_clips:
            paths = resolve_clip_paths(batch_root, dataset_root, clip_name)
            ok = expected_output_exists(args.stage, paths)
            mark_stage(
                status_payload,
                clip_name,
                args.stage,
                stage_status="pass" if ok else "fail",
                notes=notes if ok else f"parsed file missing after builder run: {paths['parsed_file']}",
                duration_sec=duration,
            )
        save_status(batch_root, status_payload)
        print(json.dumps({"stage": args.stage, "clip_count": len(selected_clips)}, ensure_ascii=False))
        return

    ok_count = 0
    fail_count = 0
    for clip_name in selected_clips:
        clip_state = status_payload["clips"][clip_name]
        stage_record = ensure_stage_record(clip_state, args.stage)
        if stage_record["status"] == "pass" and not args.force:
            mark_stage(
                status_payload,
                clip_name,
                args.stage,
                stage_status="skipped",
                notes="already_passed",
                duration_sec=0.0,
            )
            continue

        paths = resolve_clip_paths(batch_root, dataset_root, clip_name)
        start = time.perf_counter()
        try:
            notes = execute_clip_stage(args.stage, manifest, paths)
            ok = expected_output_exists(args.stage, paths)
            mark_stage(
                status_payload,
                clip_name,
                args.stage,
                stage_status="pass" if ok else "fail",
                notes=notes if ok else f"expected output missing for stage {args.stage}",
                duration_sec=time.perf_counter() - start,
            )
            ok_count += 1 if ok else 0
            fail_count += 0 if ok else 1
        except Exception as exc:
            mark_stage(
                status_payload,
                clip_name,
                args.stage,
                stage_status="fail",
                notes=f"{type(exc).__name__}: {exc}",
                duration_sec=time.perf_counter() - start,
            )
            fail_count += 1
            if args.fail_fast:
                save_status(batch_root, status_payload)
                raise
        save_status(batch_root, status_payload)

    print(json.dumps({"stage": args.stage, "pass_count": ok_count, "fail_count": fail_count}, ensure_ascii=False))


def summary_command(args: argparse.Namespace) -> None:
    batch_root = Path(args.batch_root).resolve()
    status_payload = load_status(batch_root)
    print(json.dumps(status_payload["summary"], indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Batch scaffold for generated-video parsing and packaging stages")
    sub = ap.add_subparsers(dest="cmd", required=True)

    init = sub.add_parser("init")
    init.add_argument("--dataset_root", default=str(DEFAULT_DATASET_ROOT))
    init.add_argument("--batch_root", required=True, help="Example: /path/to/runs/generated_video_batch/batch_30_v1")
    init.add_argument("--clip_list_file")
    init.add_argument("--all_clips", action="store_true")
    init.add_argument("--hand_side", default="right", choices=("right", "left"))
    init.add_argument("--anchor_frames", default="0,20,40,60,80,100,120,149")
    init.add_argument("--bbox_expand", type=float, default=1.15)
    init.add_argument("--hand_semantics", default="stored", choices=("stored", "mano_reconstructed"))
    init.add_argument("--overwrite", action="store_true")
    init.add_argument("clips", nargs="*")
    init.set_defaults(func=init_batch)

    run_stage_ap = sub.add_parser("run_stage")
    run_stage_ap.add_argument("--batch_root", required=True)
    run_stage_ap.add_argument("--stage", required=True, choices=STAGES)
    run_stage_ap.add_argument("--force", action="store_true")
    run_stage_ap.add_argument("--fail_fast", action="store_true")
    run_stage_ap.add_argument("--device", default="cuda:0")
    run_stage_ap.add_argument("--gpu", type=int, default=0)
    run_stage_ap.add_argument("--fp_jobs", type=int, default=1)
    run_stage_ap.add_argument("--persistent_container_name", default="")
    run_stage_ap.add_argument("--retry_failed_serially", action="store_true")
    run_stage_ap.add_argument("--hamer_checkpoint", default=str(DEFAULT_HAMER_CHECKPOINT))
    run_stage_ap.add_argument("--hamer_batch_size", type=int, default=8)
    run_stage_ap.add_argument("--hamer_rescale_factor", type=float, default=2.0)
    run_stage_ap.add_argument("--piom_checkpoint", default=str(DEFAULT_PIOM_CHECKPOINT))
    run_stage_ap.add_argument("--piom_device", default="auto")
    run_stage_ap.add_argument("clips", nargs="*")
    run_stage_ap.set_defaults(func=run_stage_command)

    summary = sub.add_parser("summary")
    summary.add_argument("--batch_root", required=True)
    summary.set_defaults(func=summary_command)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if hasattr(args, "anchor_frames") and isinstance(args.anchor_frames, str):
        args.anchor_frames = [int(x.strip()) for x in args.anchor_frames.split(",") if x.strip()]
    args.func(args)


if __name__ == "__main__":
    main()
