#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from typing import Any


DEFAULT_STAGE_ORDER = [
    "prepare_hand_scene",
    "prepare_fp_scene",
    "hamer_infer",
    "export_hand_sequence",
    "foundationpose_infer",
    "export_object_sequence",
    "build_piom_package",
    "build_parsed_sequence",
    "piom_infer",
]


METRIC_SPECS = [
    {
        "name": "hand_object_min_distance_mm",
        "before": "before_hand_object_min_distance_mm",
        "after": "after_hand_object_min_distance_mm",
        "lower_is_better": True,
        "unit": "mm",
    },
    {
        "name": "jk_hand_mm",
        "before": "before_jk_hand_mm",
        "after": "after_jk_hand_mm",
        "lower_is_better": True,
        "unit": "mm",
    },
    {
        "name": "jk_object_mm",
        "before": "before_jk_object_mm",
        "after": "after_jk_object_mm",
        "lower_is_better": True,
        "unit": "mm",
    },
    {
        "name": "pose_jump_ratio",
        "before": "before_pose_jump_ratio",
        "after": "after_pose_jump_ratio",
        "lower_is_better": True,
        "unit": "ratio",
    },
]


START_RE = re.compile(r"^\[(?P<ts>[^\]]+)\] START (?P<stage>[A-Za-z0-9_]+)$")
END_RE = re.compile(r"^\[(?P<ts>[^\]]+)\] END (?P<stage>[A-Za-z0-9_]+)$")
RUN_START_RE = re.compile(r"^\[(?P<ts>[^\]]+)\] (?P<name>.+) start$")
RUN_DONE_RE = re.compile(r"^\[(?P<ts>[^\]]+)\] (?P<name>.+) done$")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def object_name_from_sequence(sequence_id: str) -> str:
    return sequence_id.split("_above_")[0]


def parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def round_float(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def stat_block(values: list[float], digits: int = 4) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(values),
        "mean": round_float(mean(values), digits),
        "median": round_float(median(values), digits),
        "min": round_float(min(values), digits),
        "max": round_float(max(values), digits),
    }


def parse_full_run_log(log_path: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "run_name": None,
        "start_time": None,
        "end_time": None,
        "total_duration_sec": None,
        "stages": {},
    }
    if not log_path.exists():
        return payload

    stage_start: dict[str, datetime] = {}
    run_start_dt: datetime | None = None
    run_end_dt: datetime | None = None
    run_name: str | None = None

    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m = START_RE.match(line)
        if m:
            stage = m.group("stage")
            stage_start[stage] = parse_ts(m.group("ts"))
            continue

        m = END_RE.match(line)
        if m:
            stage = m.group("stage")
            end_dt = parse_ts(m.group("ts"))
            start_dt = stage_start.get(stage)
            duration_sec = (end_dt - start_dt).total_seconds() if start_dt else None
            payload["stages"][stage] = {
                "start_time": start_dt.isoformat() if start_dt else None,
                "end_time": end_dt.isoformat(),
                "duration_sec": round_float(duration_sec, 3) if duration_sec is not None else None,
            }
            continue

        m = RUN_START_RE.match(line)
        if m and not line.endswith("START " + m.group("name")):
            run_name = m.group("name")
            run_start_dt = parse_ts(m.group("ts"))
            continue

        m = RUN_DONE_RE.match(line)
        if m and not line.endswith("END " + m.group("name")):
            run_name = m.group("name")
            run_end_dt = parse_ts(m.group("ts"))
            continue

    payload["run_name"] = run_name
    payload["start_time"] = run_start_dt.isoformat() if run_start_dt else None
    payload["end_time"] = run_end_dt.isoformat() if run_end_dt else None
    if run_start_dt and run_end_dt:
        payload["total_duration_sec"] = round_float((run_end_dt - run_start_dt).total_seconds(), 3)
    return payload


def first_failure(stage_order: list[str], clip_state: dict[str, Any]) -> tuple[str | None, str | None]:
    stages = clip_state.get("stages", {})
    for stage_name in stage_order:
        stage = stages.get(stage_name)
        if stage and stage.get("status") == "fail":
            return stage_name, stage.get("notes")
    return None, None


def collect_failures(status_payload: dict[str, Any], stage_order: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    clips = status_payload.get("clips", {})
    for sequence_id, clip_state in sorted(clips.items()):
        stage_name, notes = first_failure(stage_order, clip_state)
        if not stage_name:
            continue
        rows.append(
            {
                "sequence_id": sequence_id,
                "object_name": object_name_from_sequence(sequence_id),
                "first_failure_stage": stage_name,
                "failure_note": (notes or "").strip(),
            }
        )
    return rows


def load_proxy_rows(proxy_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(proxy_root.glob("*.json")):
        row = read_json(path)
        row["proxy_json"] = str(path)
        row["object_name"] = row.get("object_name") or object_name_from_sequence(str(row["sequence_id"]))
        row["sequence_id"] = str(row["sequence_id"])
        for spec in METRIC_SPECS:
            before_key = spec["before"]
            after_key = spec["after"]
            before_value = float(row[before_key])
            after_value = float(row[after_key])
            row[before_key] = before_value
            row[after_key] = after_value
            row[f"{spec['name']}_delta_after_minus_before"] = after_value - before_value
            row[f"{spec['name']}_reduction"] = before_value - after_value
            row[f"{spec['name']}_improved"] = bool(after_value < before_value)
        row["valid_frame_ratio"] = float(row["valid_frame_ratio"])
        row["num_frames"] = int(row["num_frames"])
        rows.append(row)
    return rows


def summarize_proxy_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "proxy_count": len(rows),
        "valid_frame_ratio": stat_block([row["valid_frame_ratio"] for row in rows], digits=4),
        "valid_frame_ratio_counts": {
            "eq_1_0": int(sum(row["valid_frame_ratio"] >= 0.999999 for row in rows)),
            "ge_0_9": int(sum(row["valid_frame_ratio"] >= 0.9 for row in rows)),
            "lt_0_5": int(sum(row["valid_frame_ratio"] < 0.5 for row in rows)),
        },
        "metrics": {},
    }

    for spec in METRIC_SPECS:
        before_key = spec["before"]
        after_key = spec["after"]
        reduction_key = f"{spec['name']}_reduction"
        improved_key = f"{spec['name']}_improved"
        summary["metrics"][spec["name"]] = {
            "unit": spec["unit"],
            "before": stat_block([row[before_key] for row in rows]),
            "after": stat_block([row[after_key] for row in rows]),
            "reduction": stat_block([row[reduction_key] for row in rows]),
            "improved_count": int(sum(bool(row[improved_key]) for row in rows)),
            "not_improved_count": int(sum(not bool(row[improved_key]) for row in rows)),
        }
    return summary


def summarize_by_object(
    proxy_rows: list[dict[str, Any]],
    requested_counts: dict[str, int],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in proxy_rows:
        grouped[row["object_name"]].append(row)

    rows: list[dict[str, Any]] = []
    all_objects = sorted(set(requested_counts) | set(grouped))
    for object_name in all_objects:
        items = grouped.get(object_name, [])
        out: dict[str, Any] = {
            "object_name": object_name,
            "requested_count": int(requested_counts.get(object_name, 0)),
            "successful_count": len(items),
            "success_rate": round_float(len(items) / requested_counts[object_name], 4) if requested_counts.get(object_name) else None,
            "valid_frame_ratio_mean": round_float(mean([x["valid_frame_ratio"] for x in items]), 4) if items else None,
            "valid_frame_ratio_median": round_float(median([x["valid_frame_ratio"] for x in items]), 4) if items else None,
            "valid_frame_ratio_eq_1_0_count": int(sum(x["valid_frame_ratio"] >= 0.999999 for x in items)),
            "valid_frame_ratio_ge_0_9_count": int(sum(x["valid_frame_ratio"] >= 0.9 for x in items)),
        }
        for spec in METRIC_SPECS:
            before_key = spec["before"]
            after_key = spec["after"]
            reduction_key = f"{spec['name']}_reduction"
            improved_key = f"{spec['name']}_improved"
            out[f"{spec['name']}_before_mean"] = round_float(mean([x[before_key] for x in items]), 4) if items else None
            out[f"{spec['name']}_after_mean"] = round_float(mean([x[after_key] for x in items]), 4) if items else None
            out[f"{spec['name']}_reduction_mean"] = round_float(mean([x[reduction_key] for x in items]), 4) if items else None
            out[f"{spec['name']}_improved_count"] = int(sum(bool(x[improved_key]) for x in items))
        rows.append(out)
    return rows


def top_cases(
    rows: list[dict[str, Any]],
    reduction_key: str,
    *,
    limit: int = 10,
    valid_frame_ratio_min: float = 0.0,
) -> list[dict[str, Any]]:
    filtered = [row for row in rows if row["valid_frame_ratio"] >= valid_frame_ratio_min]
    ranked = sorted(
        filtered,
        key=lambda row: (
            float(row[reduction_key]),
            float(row["valid_frame_ratio"]),
        ),
        reverse=True,
    )
    out = []
    for row in ranked[:limit]:
        out.append(
            {
                "sequence_id": row["sequence_id"],
                "object_name": row["object_name"],
                "valid_frame_ratio": round_float(row["valid_frame_ratio"], 4),
                reduction_key: round_float(float(row[reduction_key]), 4),
                "hand_object_min_distance_mm_reduction": round_float(float(row["hand_object_min_distance_mm_reduction"]), 4),
                "jk_hand_mm_reduction": round_float(float(row["jk_hand_mm_reduction"]), 4),
                "jk_object_mm_reduction": round_float(float(row["jk_object_mm_reduction"]), 4),
                "pose_jump_ratio_reduction": round_float(float(row["pose_jump_ratio_reduction"]), 6),
            }
        )
    return out


def to_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(
    output_path: Path,
    *,
    batch_name: str,
    batch_root: str,
    dataset_root: str,
    requested_count: int,
    status_summary: dict[str, Any],
    runtime_summary: dict[str, Any],
    proxy_summary: dict[str, Any],
    per_object_rows: list[dict[str, Any]],
    failure_rows: list[dict[str, Any]],
    top_min_distance: list[dict[str, Any]],
    top_hand_jerk: list[dict[str, Any]],
) -> None:
    lines: list[str] = []
    lines.append(f"# {batch_name} 汇总")
    lines.append("")
    lines.append(f"- `batch_root`: `{batch_root}`")
    lines.append(f"- `dataset_root`: `{dataset_root}`")
    lines.append(f"- 请求样本数: `{requested_count}`")
    piom_pass = status_summary["piom_infer"]["pass"]
    lines.append(f"- 最终 PIOM 成功数: `{piom_pass}` / `{requested_count}`")
    if runtime_summary.get("total_duration_sec") is not None:
        total_min = runtime_summary["total_duration_sec"] / 60.0
        lines.append(f"- 总 wall time: `{runtime_summary['total_duration_sec']:.1f}s` (`{total_min:.2f} min`)")  # noqa: E501
    lines.append("")

    lines.append("## Stage Summary")
    lines.append("")
    lines.append("| stage | pass | fail |")
    lines.append("| --- | ---: | ---: |")
    for stage_name in DEFAULT_STAGE_ORDER:
        stage = status_summary[stage_name]
        lines.append(f"| {stage_name} | {stage['pass']} | {stage['fail']} |")
    lines.append("")

    lines.append("## Proxy Summary")
    lines.append("")
    lines.append(
        f"- `valid_frame_ratio` mean/median: `{proxy_summary['valid_frame_ratio']['mean']}` / `{proxy_summary['valid_frame_ratio']['median']}`"
    )
    lines.append(
        f"- `valid_frame_ratio == 1.0`: `{proxy_summary['valid_frame_ratio_counts']['eq_1_0']}`"
    )
    lines.append(
        f"- `valid_frame_ratio >= 0.9`: `{proxy_summary['valid_frame_ratio_counts']['ge_0_9']}`"
    )
    for metric_name, metric_payload in proxy_summary["metrics"].items():
        lines.append(
            f"- `{metric_name}` reduction mean/median: `{metric_payload['reduction']['mean']}` / `{metric_payload['reduction']['median']}`, improved `{metric_payload['improved_count']}`"
        )
    lines.append("")

    lines.append("## Per Object")
    lines.append("")
    lines.append("| object | requested | success | min_distance_reduction_mean_mm | jk_hand_reduction_mean_mm | valid_frame_ratio_mean |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in per_object_rows:
        lines.append(
            "| {object_name} | {requested_count} | {successful_count} | {hand_object_min_distance_mm_reduction_mean} | {jk_hand_mm_reduction_mean} | {valid_frame_ratio_mean} |".format(
                **row
            )
        )
    lines.append("")

    if failure_rows:
        lines.append("## Failed Clips")
        lines.append("")
        lines.append("| sequence_id | first_failure_stage |")
        lines.append("| --- | --- |")
        for row in failure_rows:
            lines.append(f"| {row['sequence_id']} | {row['first_failure_stage']} |")
        lines.append("")

    if top_min_distance:
        lines.append("## Top Stable Cases By Min-Distance Reduction")
        lines.append("")
        lines.append("| sequence_id | valid_frame_ratio | min_distance_reduction_mm | jk_hand_reduction_mm |")
        lines.append("| --- | ---: | ---: | ---: |")
        for row in top_min_distance:
            lines.append(
                f"| {row['sequence_id']} | {row['valid_frame_ratio']} | {row['hand_object_min_distance_mm_reduction']} | {row['jk_hand_mm_reduction']} |"
            )
        lines.append("")

    if top_hand_jerk:
        lines.append("## Top Stable Cases By Hand-Jerk Reduction")
        lines.append("")
        lines.append("| sequence_id | valid_frame_ratio | jk_hand_reduction_mm | min_distance_reduction_mm |")
        lines.append("| --- | ---: | ---: | ---: |")
        for row in top_hand_jerk:
            lines.append(
                f"| {row['sequence_id']} | {row['valid_frame_ratio']} | {row['jk_hand_mm_reduction']} | {row['hand_object_min_distance_mm_reduction']} |"
            )
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def compact_runner_summary(payload: dict[str, Any]) -> dict[str, Any]:
    keep = {}
    for key in [
        "generated_at_utc",
        "scene_count",
        "parsed_count",
        "failed_count",
        "device",
        "gpu",
        "checkpoint",
    ]:
        if key in payload:
            keep[key] = payload[key]
    item_key = "items"
    if item_key in payload and isinstance(payload[item_key], list):
        keep["item_count"] = len(payload[item_key])
    return keep


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Summarize a generated-video batch run")
    ap.add_argument("--batch_root", required=True, help="Local batch root or synced review root")
    ap.add_argument("--output_dir", default=None, help="Where to write summary artifacts; default is <batch_root>/summary")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    batch_root = Path(args.batch_root).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else (batch_root / "summary")

    manifest = read_json(batch_root / "manifest.json")
    status_payload = read_json(batch_root / "status.json")
    stage_order = manifest.get("stage_order") or DEFAULT_STAGE_ORDER
    requested_clip_names = list(manifest.get("clip_names", []))
    requested_count = len(requested_clip_names) if requested_clip_names else len(status_payload.get("clips", {}))

    runtime_root = batch_root / "_runtime"
    full_run_log = runtime_root / "full_run.log"
    runtime_summary = parse_full_run_log(full_run_log)
    for name in ["hamer_infer_summary.json", "foundationpose_infer_summary.json", "piom_infer_summary.json"]:
        path = runtime_root / name
        if path.exists():
            runtime_summary[name.replace(".json", "")] = compact_runner_summary(read_json(path))

    proxy_rows = load_proxy_rows(batch_root / "piom_proxy")
    proxy_summary = summarize_proxy_rows(proxy_rows)

    requested_counts: dict[str, int] = Counter(object_name_from_sequence(x) for x in requested_clip_names)
    per_object_rows = summarize_by_object(proxy_rows, requested_counts)
    failure_rows = collect_failures(status_payload, stage_order)

    top_min_distance = top_cases(
        proxy_rows,
        "hand_object_min_distance_mm_reduction",
        limit=10,
        valid_frame_ratio_min=0.9,
    )
    top_hand_jerk = top_cases(
        proxy_rows,
        "jk_hand_mm_reduction",
        limit=10,
        valid_frame_ratio_min=0.9,
    )

    overall_summary = {
        "batch_name": manifest.get("batch_name"),
        "batch_root": manifest.get("batch_root"),
        "dataset_root": manifest.get("dataset_root"),
        "requested_clip_count": requested_count,
        "status_summary": status_payload.get("summary", {}),
        "runtime_summary": runtime_summary,
        "proxy_summary": proxy_summary,
        "failure_summary": {
            "failed_clip_count": len(failure_rows),
            "failed_clips": failure_rows,
        },
        "top_cases": {
            "stable_by_min_distance_reduction": top_min_distance,
            "stable_by_hand_jerk_reduction": top_hand_jerk,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "overall_summary.json", overall_summary)
    write_json(output_dir / "per_object_summary.json", per_object_rows)
    write_json(output_dir / "failed_clips.json", failure_rows)

    per_sequence_fieldnames = [
        "sequence_id",
        "object_name",
        "num_frames",
        "valid_frame_ratio",
        "before_hand_object_min_distance_mm",
        "after_hand_object_min_distance_mm",
        "hand_object_min_distance_mm_reduction",
        "before_jk_hand_mm",
        "after_jk_hand_mm",
        "jk_hand_mm_reduction",
        "before_jk_object_mm",
        "after_jk_object_mm",
        "jk_object_mm_reduction",
        "before_pose_jump_ratio",
        "after_pose_jump_ratio",
        "pose_jump_ratio_reduction",
        "proxy_json",
    ]
    to_csv(output_dir / "per_sequence_metrics.csv", proxy_rows, per_sequence_fieldnames)

    per_object_fieldnames = [
        "object_name",
        "requested_count",
        "successful_count",
        "success_rate",
        "valid_frame_ratio_mean",
        "valid_frame_ratio_median",
        "valid_frame_ratio_eq_1_0_count",
        "valid_frame_ratio_ge_0_9_count",
        "hand_object_min_distance_mm_before_mean",
        "hand_object_min_distance_mm_after_mean",
        "hand_object_min_distance_mm_reduction_mean",
        "hand_object_min_distance_mm_improved_count",
        "jk_hand_mm_before_mean",
        "jk_hand_mm_after_mean",
        "jk_hand_mm_reduction_mean",
        "jk_hand_mm_improved_count",
        "jk_object_mm_before_mean",
        "jk_object_mm_after_mean",
        "jk_object_mm_reduction_mean",
        "jk_object_mm_improved_count",
        "pose_jump_ratio_before_mean",
        "pose_jump_ratio_after_mean",
        "pose_jump_ratio_reduction_mean",
        "pose_jump_ratio_improved_count",
    ]
    to_csv(output_dir / "per_object_summary.csv", per_object_rows, per_object_fieldnames)

    failure_fieldnames = ["sequence_id", "object_name", "first_failure_stage", "failure_note"]
    to_csv(output_dir / "failed_clips.csv", failure_rows, failure_fieldnames)

    write_markdown(
        output_path=output_dir / "summary.md",
        batch_name=str(manifest.get("batch_name")),
        batch_root=str(manifest.get("batch_root")),
        dataset_root=str(manifest.get("dataset_root")),
        requested_count=requested_count,
        status_summary=status_payload.get("summary", {}),
        runtime_summary=runtime_summary,
        proxy_summary=proxy_summary,
        per_object_rows=per_object_rows,
        failure_rows=failure_rows,
        top_min_distance=top_min_distance,
        top_hand_jerk=top_hand_jerk,
    )

    print(json.dumps(overall_summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
