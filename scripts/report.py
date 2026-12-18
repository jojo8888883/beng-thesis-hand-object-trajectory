#!/usr/bin/env python3
"""Verify the published tables and build an offline viewer. No ML runtime required."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import struct
import zlib
from collections import Counter
from datetime import datetime
from pathlib import Path

if __package__:
    from .ops.generated_video import summarize_generated_video_batch as batch
else:
    from ops.generated_video import summarize_generated_video_batch as batch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "paper_repro_artifacts/generated_video_full_batch"
FIGURES = ROOT / "thesis_figures/final"
CASES = FIGURES / "topick/fig4_6__genvideo_rgb_parsed_optimized_2case__candidate.png"
VIEWER = ROOT / "docs/explorer"
IMAGES = (
    CASES,
    FIGURES / "topick/fig4_3__keyframe_comparison__formal.png",
    FIGURES / "topick/图3-1pipeline_01.png",
    FIGURES / "topick/图4-1piom.png",
    FIGURES / "topick/图4-2两阶段训练.png",
    FIGURES / "fig3_1_pipeline_overview_final.png",
    FIGURES / "fig4_3_keyframe_comparison_compact_v1.png",
    FIGURES / "fig4_3_keyframe_comparison_final.png",
    FIGURES / "fig4_piom_run_comparison.png",
    FIGURES / "fig_genvideo_proxy_overview_candidate.png",
)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_png(path: Path) -> None:
    """Check PNG framing and chunk checksums, including binary newline damage."""
    with path.open("rb") as fh:
        check(fh.read(8) == b"\x89PNG\r\n\x1a\n", f"{path.name}: invalid PNG signature")
        seen = set()
        while True:
            header = fh.read(8)
            check(len(header) == 8, f"{path.name}: missing PNG chunk")
            length, kind = struct.unpack(">I4s", header)
            check(length <= path.stat().st_size, f"{path.name}: invalid chunk length")
            data = fh.read(length)
            actual = zlib.crc32(data, zlib.crc32(kind))
            check(fh.read(4) == struct.pack(">I", actual), f"{path.name}: bad {kind!r} checksum")
            if not seen:
                check(kind == b"IHDR" and length == 13, f"{path.name}: missing header")
                if path == CASES:
                    check(struct.unpack(">II", data[:8]) == (2605, 3849), "Case layout changed")
            seen.add(kind)
            if kind == b"IEND":
                check(length == 0 and b"IDAT" in seen and not fh.read(1), f"{path.name}: invalid end")
                return


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_batch(folder: Path) -> dict:
    """Use the original aggregation code, starting from exported before/after pairs."""
    overall = json.loads((folder / "overall_summary.json").read_text(encoding="utf-8"))
    rows = read_csv(folder / "per_sequence_metrics.csv")
    failed = read_csv(folder / "failed_clips.csv")
    objects = read_csv(folder / "per_object_summary.csv")
    requested = overall["requested_clip_count"]
    check(len(rows) + len(failed) == requested, "Requested count disagrees with the two CSV files")
    check({"008_pudding_box_above_015", "005_tomato_soup_can_above_010"} <=
          {row["sequence_id"] for row in rows}, "Missing an illustrated example")
    seen = set()
    counts = Counter()
    for row in rows + failed:
        name = row["sequence_id"]
        check(name not in seen, f"Duplicate sequence: {name}")
        check(row["object_name"] == batch.object_name_from_sequence(name), f"Wrong object: {name}")
        seen.add(name)
        counts[row["object_name"]] += 1

    for row in rows:
        name = row["sequence_id"]
        row.pop("proxy_json")
        row["num_frames"] = int(row["num_frames"])
        row["valid_frame_ratio"] = float(row["valid_frame_ratio"])
        check(row["num_frames"] > 0 and 0 <= row["valid_frame_ratio"] <= 1, f"Bad frame data: {name}")
        for spec in batch.METRIC_SPECS:
            metric = spec["name"]
            before, after = spec["before"], spec["after"]
            row[before], row[after] = float(row[before]), float(row[after])
            reduction = row[before] - row[after]
            reported = float(row[f"{metric}_reduction"])
            check(math.isfinite(reduction) and math.isclose(reported, reduction, abs_tol=1e-10),
                  f"{name}: {metric} does not equal before minus after")
            row[f"{metric}_reduction"] = reduction
            row[f"{metric}_improved"] = reduction > 0

    proxy = batch.summarize_proxy_rows(rows)
    check(proxy == overall["proxy_summary"], "Proxy aggregates disagree with overall_summary.json")
    groups = batch.summarize_by_object(rows, counts)
    check(len(groups) == len(objects), "Object count mismatch")
    by_name = {row["object_name"]: row for row in objects}
    for group in groups:
        name = group["object_name"]
        check(name in by_name, f"Missing object: {name}")
        for key, value in group.items():
            if key != "object_name":
                check(float(by_name[name][key]) == value, f"{name}: inconsistent {key}")

    def failed_ids(items):
        return sorted((r["sequence_id"], r["object_name"], r["first_failure_stage"]) for r in items)

    failures = overall["failure_summary"]
    check(failures["failed_clip_count"] == len(failed)
          and failed_ids(failed) == failed_ids(failures["failed_clips"]), "Failure list mismatch")
    status = overall["status_summary"]
    for stage in batch.DEFAULT_STAGE_ORDER:
        check(sum(status[stage].values()) == requested, f"Stage count mismatch: {stage}")
    check(status["piom_infer"]["pass"] == len(rows) and status["piom_infer"]["fail"] == len(failed),
          "PIOM completion counts disagree")
    runtime = overall["runtime_summary"]
    elapsed = datetime.fromisoformat(runtime["end_time"]) - datetime.fromisoformat(runtime["start_time"])
    check(elapsed.total_seconds() == runtime["total_duration_sec"], "Inconsistent runtime")
    return dict(rows=rows, failed=failed, groups=groups, proxy=proxy, seconds=elapsed.total_seconds())


def read_dexycb() -> list[dict]:
    """Read the reported experiment rows, not a fresh evaluation of model weights."""
    runs = []
    for line in (ROOT / "PIOM_RESULTS_INDEX.md").read_text(encoding="utf-8").splitlines():
        cells = [s.strip() for s in line.strip("|").split("|")]
        if len(cells) == 7 and cells[0] in ("baseline", "r16", "r16b", "r18", "r19"):
            runs.append(dict(run=cells[0], convention=cells[2], values=list(map(float, cells[3:]))))
    check([r["run"] for r in runs] == ["baseline", "r16", "r16b", "r18", "baseline", "r19"],
          "Expected two separate baseline groups in PIOM_RESULTS_INDEX.md")
    check([r["convention"] for r in runs] == ["mixed-semantics"] * 4 + ["MANO-aligned"] * 2,
          "Unexpected DexYCB grouping")
    return runs


def render(report: dict) -> str:
    template = (VIEWER / "template.html").read_text(encoding="utf-8")
    # No file:// fetches, web fonts or external scripts, even when shared as one file.
    payload = json.dumps(report, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    parts = {
        "{{STYLE}}": (VIEWER / "style.css").read_text(encoding="utf-8"),
        "{{SCRIPT}}": (VIEWER / "viewer.js").read_text(encoding="utf-8"),
        "{{CASES}}": base64.b64encode(CASES.read_bytes()).decode("ascii"),
        "{{DATA}}": payload,
    }
    for name, value in parts.items():
        check(template.count(name) == 1, f"Missing or repeated template field {name}")
        template = template.replace(name, value)
    return template


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify the release without writing a report")
    mode.add_argument("--output", type=Path, help="HTML destination (default: runs/report.html)")
    args = ap.parse_args()
    try:
        report = read_batch(DATA)
        report["dex"] = read_dexycb()
        for path in IMAGES:
            check_png(path)
        page = render(report)
        rows = report["rows"]
        metrics = report["proxy"]["metrics"]["hand_object_min_distance_mm"]
        print(f'DexYCB: {len(report["dex"])} reported rows, two baselines (not re-evaluated)')
        print(f'Generated video: {len(rows)} completed + {len(report["failed"])} failed, '
              f'{len(report["groups"])} objects, {report["seconds"]/60:.1f} minutes')
        print(f'Smaller gap on {metrics["improved_count"]}/{len(rows)} clips, '
              f'median reduction {metrics["reduction"]["median"]:.4f} mm (no ground truth)')
        print(f'Clips with no paired frames: {sum(r["valid_frame_ratio"] == 0 for r in rows)}')
        print(f'Verified CSV aggregates, failure IDs, stage totals and {len(IMAGES)} thesis PNGs.')
        if not args.check:
            output = args.output or ROOT / "runs/report.html"
            check(output.suffix.lower() == ".html", "Output must be an .html file")
            check(output.resolve() != VIEWER / "template.html", "Cannot overwrite the report template")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(page, encoding="utf-8")
            print(f"Open {output.resolve()} in a browser.")
    except (ValueError, KeyError, OSError, csv.Error) as error:
        ap.exit(1, f"Report error: {error}\n")


if __name__ == "__main__":
    main()
