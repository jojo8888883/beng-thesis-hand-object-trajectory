# From a camera view to a trajectory package

[Project](../README.md) · [External files](../PAPER_REPRO_INDEX.md#external-files) · [Next: PIOM](../piom/README.md)

The hand and object estimators can miss different frames. The adapter keeps
the original frame IDs, camera coordinates and separate validity flags
instead of assuming that two lists of detections line up.

## Two sources, different assumptions

| | Labeled DexYCB views | Generated clips |
| :--- | :--- | :--- |
| Hand input | Hand boxes and side from dataset labels; HaMeR estimates the pose | Background-based foreground heuristic at selected frames, interpolated boxes and a fixed side |
| Object input | FoundationPose initialized on the first visible labeled mask; mapped back to original frame IDs | Foreground mask on the first frame; no per-frame labels |
| Depth | Sensor depth and hand segmentation for [rigid refinement](datasets/dexycb/refine_hamer_hand_sequence_with_depth.py) | First-frame depth only. The same file is linked for later frames for input compatibility |
| Supervision | Reference data exists for the same camera view | No ground truth; inference and diagnostic metrics only |

The DexYCB branch is **annotation-assisted**, not detection from arbitrary
RGB alone. The generated branch is a constrained adapter, not a general
hand detector. It expects `rgb/`, `cam_K.txt`, `depth_000000.png` and
`cad.info` pointing to a mesh. In [the exporter](datasets/generated_video/generated_video_pipeline.py),
`has_gt` and `has_dense_depth` are false and only the first depth flag can
be true. A [DAV wrapper](wrappers/wrap_dav.py) exists separately; the batch
path above does not supply independent dense video depth.

## Files for one view

| File | Core fields |
| :--- | :--- |
| `manifest.json` | Sequence and object identity, mesh path, frame count, units and source |
| `camera.npz` | `frame_ids`, intrinsics `K`, image size |
| `hand.npz` | `cam_T_wrist`, `mano_pose`, `mano_shape`, `hand_joints_3d`, `hand_valid_mask` |
| `object.npz` | `cam_T_object`, `object_valid_mask`, object identity |
| `points.npz` | `hand_pcd`, `object_pcd`, `depth_valid_mask` |

Translations and point coordinates are in meters in the camera frame.
The generated adapter transforms mesh vertices by the recovered rigid pose.
For a local package, set `PACKAGE` to its directory and run:

```bash
python perception/validation/validate_piom_package.py --package_dir "${PACKAGE:?set PACKAGE}" --strict-shape
```

This [validator](validation/validate_piom_package.py) checks structure, not
pose quality. Use [the DexYCB sequence walkthrough](datasets/dexycb/README.md)
or [the generated-video batch commands](../PAPER_REPRO_INDEX.md#process-generated-video)
before building [parsed sequences](../piom/data/build_dexycb_parsed_sequences.py).
