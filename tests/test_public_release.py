"""Offline checks for the public repository. No model or dataset imports."""

import csv
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts import report


class PublicRelease(unittest.TestCase):
    def test_data_sources_in_checkout(self):
        folder = report.ROOT / "piom/data"
        names = {
            "build_dexycb_gt_sequences.py", "build_dexycb_parsed_sequences.py",
            "build_dexycb_split_index.py", "build_dexycb_parsed_split_index.py",
            "build_dexycb_perturbed_sequences.py", "build_dexycb_training_manifests.py",
            "dexycb_training_dataset.py", "hand_semantics_utils.py",
            "refresh_dexycb_training_state.py", "refresh_dexycb_training_state_manoaligned.py",
        }
        for name in names:
            self.assertTrue((folder / name).is_file(), name)
        if (report.ROOT / ".git").exists():
            files = subprocess.check_output(
                ["git", "ls-files", "--", "piom/data"], cwd=report.ROOT, text=True
            ).splitlines()
            self.assertFalse({"piom/data/" + name for name in names} - set(files))

    def test_published_rows_and_report(self):
        data = report.read_batch(report.DATA)
        data["dex"] = report.read_dexycb()
        self.assertEqual((len(data["rows"]), len(data["failed"]), len(data["groups"])), (245, 7, 6))
        self.assertEqual(sum(r["valid_frame_ratio"] == 0 for r in data["rows"]), 1)
        gap = data["proxy"]["metrics"]["hand_object_min_distance_mm"]
        self.assertEqual((gap["improved_count"], gap["reduction"]["median"]), (207, 7.7052))
        self.assertEqual([r["values"][0] for r in data["dex"] if r["run"] == "baseline"],
                         [170.01, 151.62])
        page = report.render(data)
        payload = page.split('<script id="payload" type="application/json">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(payload), data)
        self.assertIn('src="data:image/png;base64,', page)
        self.assertNotIn("<script src=", page)

    def test_detect_stale_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("overall_summary.json", "per_sequence_metrics.csv",
                         "per_object_summary.csv", "failed_clips.csv"):
                shutil.copyfile(report.DATA / name, folder / name)
            path = folder / "per_sequence_metrics.csv"
            rows = report.read_csv(path)
            rows[0]["after_hand_object_min_distance_mm"] = "0"
            with path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "before minus after"):
                report.read_batch(folder)

    def test_figure_integrity(self):
        for path in (*report.IMAGES, report.ROOT / "docs/preview.png"):
            with self.subTest(image=path.name):
                report.check_png(path)
        with tempfile.TemporaryDirectory() as temp:
            corrupted = Path(temp) / "bad.png"
            corrupted.write_bytes(report.CASES.read_bytes().replace(b"\r\n", b"\n"))
            with self.assertRaisesRegex(ValueError, "invalid PNG signature"):
                report.check_png(corrupted)
