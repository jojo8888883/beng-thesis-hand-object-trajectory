# Generated-Video Full-Batch Lightweight Artifacts

This directory contains the lightweight summary files for the generated-video supplementary line.

The full runtime outputs are intentionally not committed. They live externally under the experiment tree used during execution:

```text
runs/generated_video_batch/full_batch_252_remote_20260422_r16b/
```

The raw generated-video clips are also external:

```text
gen_dataset/gen_datas/
```

Included files:

- `overall_summary.json`: overall batch status, runtime, proxy summary, and failure summary.
- `per_object_summary.csv`: per-object generated-video success and proxy summary.
- `per_sequence_metrics.csv`: per-sequence no-GT proxy metrics for successful PIOM inference clips.
- `failed_clips.csv`: failed clip list.
- `summary.md`: compact human-readable summary.

Frozen facts represented by these files:

- 252 requested generated-video clips.
- 245 clips completed PIOM inference.
- 7 clips failed.
- Total wall time was about 11821 seconds, or 197.0 minutes.
