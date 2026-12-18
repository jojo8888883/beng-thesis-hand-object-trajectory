"""Trace one untrained PIOM forward pass on synthetic data, without MANO or weights."""

from __future__ import annotations

import argparse


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    import torch
    from piom.data.dexycb_training_dataset import collate_piom_batch
    from piom.models.piom_model import PIOMModel

    torch.manual_seed(17)
    torch.set_num_threads(1)

    def sample(frames: int, points: int) -> dict:
        wrist = torch.eye(4).repeat(frames, 1, 1)
        wrist[:, 2, 3] = 0.5
        wrist[:, 0, 3] = torch.linspace(-0.06, 0, frames)
        obj = torch.eye(4).repeat(frames, 1, 1)
        obj[:, 2, 3] = 0.55
        return {
            "stage": "finetune", "split_name": "synthetic",
            "frame_ids": torch.arange(frames),
            "input_cam_T_wrist": wrist, "input_cam_T_object": obj,
            "input_mano_pose": torch.zeros(frames, 48),
            "input_hand_pcd": torch.randn(1, 778, 3) * 0.02 + wrist[:, None, :3, 3],
            "input_object_pcd": torch.randn(1, points, 3) * 0.03 + obj[:, None, :3, 3],
        }

    batch = collate_piom_batch([sample(4, 37), sample(6, 40)])
    print("Synthetic inputs | CPU | no trained weights")
    print("Valid lengths:", batch["time_mask"].sum(dim=1).tolist())
    print("Hand cloud:", list(batch["input_hand_pcd"].shape))
    print("Object clouds:", [list(x.shape) for x in batch["input_object_pcd"]])

    model = PIOMModel().eval()

    def show(module, inputs, output):
        values = output if isinstance(output, tuple) else (output,)
        print(type(module).__name__ + ":", *(list(v.shape) for v in values))

    for layer in (model.cross_attention, model.pose_projection, model.pgca, model.temporal):
        layer.register_forward_hook(show)

    with torch.no_grad():
        pred = model(batch)
    valid = batch["time_mask"]
    for name in ("cam_T_wrist", "mano_pose", "cam_T_object"):
        print(name + ":", list(pred[name].shape))
        # Both residual heads start at zero. Padded transforms are not poses.
        torch.testing.assert_close(pred[name][valid], batch["input_" + name][valid])
    print("Zero residual on unpadded poses: OK. This checks wiring, not accuracy.")


if __name__ == "__main__":
    main()
