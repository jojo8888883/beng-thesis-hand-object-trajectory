# Inside the trajectory optimizer

[Project](../README.md) · [Diagram](../thesis_figures/final/topick/图4-1piom.png) · [Run it](../PAPER_REPRO_INDEX.md) · [Metrics](../PIOM_RESULTS_INDEX.md)

The Physics-aware Interaction Optimization Model (PIOM) follows [Gen2Real](https://arxiv.org/abs/2509.14178).
This page describes the implementation in [`PIOMModel.forward`](models/piom_model.py),
not an assertion that every setting matches the original paper. The network takes
**poses and point clouds**, not pixels. It predicts corrections, not a grasp policy.

## One example through the network

For a batch of two clips with 4 and 6 frames, `collate_piom_batch` pads the shorter
clip to 6. `time_mask` is true on 4 and 6 positions respectively. This padding mask
is different from the hand/object validity flags. With the default configuration:

| Input key | Shape | Meaning |
| :--- | :--- | :--- |
| `input_cam_T_wrist` | `[B,T,4,4]` | Wrist transform in camera coordinates |
| `input_mano_pose` | `[B,T,48]` | Root rotation and 45 articulation values; the pose projection takes the last 45 |
| `input_cam_T_object` | `[B,T,4,4]` | Rigid object transform in the same camera frame |
| `input_hand_pcd` | `[B,T,778,3]` | MANO hand vertices, not 21 joint coordinates |
| `input_object_pcd` | `[B,T,N,3]` or a list | Object vertices; different meshes need not have equal vertex counts |
| `time_mask` | `[B,T]` | Non-padding positions for temporal attention |

`B` counts sequences and `T` is the time dimension. For the example above, the
hand tensor is `[2,6,778,3]`. Unequal object point counts stay separate until
the encoder produces a fixed number of tokens. See the [dataset and collation](data/dexycb_training_dataset.py).

1. **Encode local geometry.** One `TokenPointNetEncoder` processes each cloud separately with the same weights. It samples centers, gathers up to 32 neighbors within radius 0.05, and pools neighborhood features. Each stream gives `[B,T,32,128]`. Sharing fixes a common feature extractor; it does not force the two clouds to correspond point by point.
2. **Exchange information.** `CrossAttentionBlock` lets hand features query the object and vice versa. It still returns two streams. A separate projection embeds `3 + 3 + 45 + 3 + 3 = 57` pose values into one 128-dimensional token.
3. **Relate pose to geometry.** `PGCABlock` performs self-attention over all `32 + 32 + 1 = 65` tokens in a single frame. This allows the pose to condition the geometric representation without an explicit contact label. It does not output a physical contact map.
4. **Use neighboring frames.** Flattening gives `[B,T,8320]`. A projection to 256 channels, positional encoding and four temporal Transformer layers with four heads give `[B,T,256]`. The padding mask is inverted for the Transformer. The default maximum is 120 frames.
5. **Add corrections.** Separate zero-initialized final layers predict the changes below. Rotation vectors are added in axis-angle coordinates and converted back to matrices. Wrist translation is scaled by 1000 inside the model and converted back on output.

| Head | Per-frame values | Returned fields |
| :--- | :--- | :--- |
| Hand, 51 | Wrist rotation 3 + translation 3 + articulation 45 | `cam_T_wrist`, `mano_pose` |
| Object, 6 | Rotation vector 3 + translation 3, **not** a six-component rotation encoding | `cam_T_object` |

The returned `hand_latent` contains the temporal features. The
[inference wrapper](tools/run_single_sequence_inference.py) also reconstructs 3D geometry
and writes `pred_cam_T_wrist`, `pred_mano_pose`, `pred_cam_T_object`, `pred_hand_pcd`,
`pred_hand_joints` and `pred_object_pcd`. It keeps the first 120 frames of a longer input.

## Two supervised stages

| Stage | Input in the [manifest](data/build_dexycb_training_manifests.py) | Target |
| :--- | :--- | :--- |
| Pretrain | `perturbed_sequence_file` from [perturbed DexYCB references](data/build_dexycb_perturbed_sequences.py) | `gt_sequence_file` |
| Fine-tune | `parsed_sequence_file` from the matching DexYCB view | `gt_sequence_file` |

The generated videos go through **inference only**. Their reported distances
are diagnostics, not supervision. The [two-stage diagram](../thesis_figures/final/topick/图4-2两阶段训练.png)
illustrates the training path.

[`PIOMLoss`](losses/piom_losses.py) reconstructs the predicted geometry before
comparing it to the target. Its three parts are:

- **Reconstruction:** corresponding hand/object point distances and a squared articulation penalty.
- **Smoothness:** penalize reversals in successive rotation-vector and translation increments across valid triples. This does not directly minimize the reported jerk diagnostic.
- **Penetration proxy:** sign the distance to the nearest object point using its normal, then penalize negative values where both modalities are valid. This is not a contact solver.

The six coefficients in `PIOMLossWeights` default to 1. Stage-specific object
and articulation weights are configurable. [`get_mano_layer`](geometry/reconstruction.py)
uses the right-hand MANO layer with 45 PCA components. Rebuilding references
with that layer is not a guarantee of correct handedness in every clip.
See [the audit](../PIOM_FIG4_R18_R19_AUDIT_20260416.md) and [historical pilot notes](../docs/history/piom-pilots.md).
