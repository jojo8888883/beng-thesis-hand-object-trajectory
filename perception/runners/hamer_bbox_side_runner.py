#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from hamer.datasets.vitdet_dataset import ViTDetDataset, DEFAULT_MEAN, DEFAULT_STD
from hamer.configs import get_config
from hamer.models import DEFAULT_CHECKPOINT, HAMER
from hamer.utils import recursive_to
from hamer.utils.renderer import Renderer, cam_crop_to_full

LIGHT_BLUE=(0.65098039,0.74117647,0.85882353)


def _load_json(p):
    with open(p,'r',encoding='utf-8') as f:
        return json.load(f)


def _get_boxes_for_name(bbox_data, name):
    v = bbox_data.get(name)
    if v is None:
        v = bbox_data.get(Path(name).stem)
    if v is None:
        return np.zeros((0,4), dtype=np.float32)
    arr = np.array(v, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr[:, :4]


def _get_side_for_name(side_data, name, n):
    v = side_data.get(name)
    if v is None:
        v = side_data.get(Path(name).stem)
    if v is None:
        return np.ones((n,), dtype=np.float32)
    if isinstance(v, str):
        return np.ones((n,), dtype=np.float32) if v.lower().startswith('r') else np.zeros((n,), dtype=np.float32)
    arr = np.array(v)
    if arr.ndim == 0:
        arr = np.array([arr])
    if arr.dtype.kind in ('U','S','O'):
        arr = np.array([1.0 if str(x).lower().startswith('r') else 0.0 for x in arr], dtype=np.float32)
    else:
        arr = arr.astype(np.float32)
    if len(arr) == 1 and n > 1:
        arr = np.repeat(arr, n)
    return arr[:n]


def build_model_bundle(checkpoint: str, device: str | None, need_renderer: bool):
    checkpoint_path = Path(checkpoint).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f'missing HaMeR checkpoint: {checkpoint_path}')
    model_cfg_path = checkpoint_path.parent.parent / 'model_config.yaml'
    model_cfg = get_config(str(model_cfg_path), update_cachedir=True)
    if (model_cfg.MODEL.BACKBONE.TYPE == 'vit') and ('BBOX_SHAPE' not in model_cfg.MODEL):
        model_cfg.defrost()
        assert model_cfg.MODEL.IMAGE_SIZE == 256, f"MODEL.IMAGE_SIZE ({model_cfg.MODEL.IMAGE_SIZE}) should be 256 for ViT backbone"
        model_cfg.MODEL.BBOX_SHAPE = [192, 256]
        model_cfg.freeze()
    if 'PRETRAINED_WEIGHTS' in model_cfg.MODEL.BACKBONE:
        model_cfg.defrost()
        model_cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS')
        model_cfg.freeze()
    # Force checkpoint deserialization onto CPU first; otherwise Lightning
    # restores directly onto a CUDA device during load_from_checkpoint and can
    # OOM before we ever move the model to the requested target device.
    orig_torch_load = torch.load
    def _cpu_torch_load(*args, **kwargs):
        # Lightning can pass a non-None map_location during checkpoint restore.
        # Force CPU deserialization unconditionally, then move the model once.
        kwargs['map_location'] = 'cpu'
        return orig_torch_load(*args, **kwargs)
    torch.load = _cpu_torch_load
    try:
        model = HAMER.load_from_checkpoint(
            str(checkpoint_path),
            strict=False,
            cfg=model_cfg,
            map_location='cpu',
        )
    finally:
        torch.load = orig_torch_load
    if device is None:
        torch_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        torch_device = torch.device(device)
    model = model.to(torch_device).eval()
    renderer = Renderer(model_cfg, faces=model.mano.faces) if need_renderer else None
    return model, model_cfg, renderer, torch_device


def process_scene(
    model,
    model_cfg,
    renderer,
    device,
    img_folder,
    bbox_json,
    side_json,
    out_folder,
    rescale_factor=2.0,
    batch_size=8,
    save_mesh=False,
    write_vis=False,
):
    out_folder = Path(out_folder)
    os.makedirs(out_folder, exist_ok=True)
    bbox_data = _load_json(bbox_json)
    side_data = _load_json(side_json)

    img_paths = sorted([p for p in Path(img_folder).glob('*.png')] + [p for p in Path(img_folder).glob('*.jpg')])
    processed_frames = 0

    for img_path in img_paths:
        img_cv2 = cv2.imread(str(img_path))
        if img_cv2 is None:
            continue
        name = img_path.name
        boxes = _get_boxes_for_name(bbox_data, name)
        if len(boxes) == 0:
            continue
        right = _get_side_for_name(side_data, name, len(boxes))

        dataset = ViTDetDataset(model_cfg, img_cv2, boxes, right, rescale_factor=rescale_factor)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        pred_dump = []
        for batch in dataloader:
            batch = recursive_to(batch, device)
            with torch.no_grad():
                out = model(batch)

            multiplier = (2 * batch['right'] - 1)
            pred_cam = out['pred_cam']
            pred_cam[:, 1] = multiplier * pred_cam[:, 1]
            box_center = batch['box_center'].float()
            box_size = batch['box_size'].float()
            img_size = batch['img_size'].float()
            scaled_focal_length = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
            pred_cam_t_full = cam_crop_to_full(
                pred_cam, box_center, box_size, img_size, scaled_focal_length
            ).detach().cpu().numpy()

            bs = batch['img'].shape[0]
            for n in range(bs):
                img_fn = Path(name).stem
                person_id = int(batch['personid'][n])
                verts = out['pred_vertices'][n].detach().cpu().numpy()
                keypoints_3d = out['pred_keypoints_3d'][n].detach().cpu().numpy()
                is_right = float(batch['right'][n].cpu().numpy())
                verts[:, 0] = (2 * is_right - 1) * verts[:, 0]
                keypoints_3d[:, 0] = (2 * is_right - 1) * keypoints_3d[:, 0]
                cam_t = pred_cam_t_full[n]

                pred_dump.append({
                    'image': name,
                    'personid': person_id,
                    'right': is_right,
                    'pred_cam': out['pred_cam'][n].detach().cpu().numpy(),
                    'pred_cam_t_full': cam_t,
                    'pred_vertices': verts,
                    'pred_keypoints_3d': keypoints_3d,
                    'pred_mano_params': {
                        k: out['pred_mano_params'][k][n].detach().cpu().numpy()
                        for k in out['pred_mano_params']
                    },
                })

                if write_vis:
                    if renderer is None:
                        raise RuntimeError('renderer required when write_vis=True')
                    input_patch = batch['img'][n].cpu() * (DEFAULT_STD[:, None, None] / 255) + (DEFAULT_MEAN[:, None, None] / 255)
                    input_patch = input_patch.permute(1, 2, 0).numpy()
                    regression_img = renderer(
                        out['pred_vertices'][n].detach().cpu().numpy(),
                        out['pred_cam_t'][n].detach().cpu().numpy(),
                        batch['img'][n],
                        mesh_base_color=LIGHT_BLUE,
                        scene_bg_color=(1, 1, 1),
                    )
                    final_img = np.concatenate([input_patch, regression_img], axis=1)
                    cv2.imwrite(str(out_folder / f'{img_fn}_{person_id}.png'), 255 * final_img[:, :, ::-1])

                if save_mesh:
                    if renderer is None:
                        raise RuntimeError('renderer required when save_mesh=True')
                    tmesh = renderer.vertices_to_trimesh(verts, cam_t.copy(), LIGHT_BLUE, is_right=is_right)
                    tmesh.export(str(out_folder / f'{img_fn}_{person_id}.obj'))

        if len(pred_dump) > 0:
            processed_frames += 1
            np.savez_compressed(out_folder / f'{Path(name).stem}_raw.npz', pred_dump=np.array(pred_dump, dtype=object))

    return {'processed_frames': processed_frames, 'scene_dir': str(Path(img_folder).resolve().parent)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img_folder', required=True)
    ap.add_argument('--bbox_json', required=True)
    ap.add_argument('--side_json', required=True)
    ap.add_argument('--out_folder', required=True)
    ap.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT)
    ap.add_argument('--device', default=None)
    ap.add_argument('--rescale_factor', type=float, default=2.0)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--save_mesh', action='store_true')
    ap.add_argument('--write_vis', action='store_true')
    args = ap.parse_args()

    model, model_cfg, renderer, device = build_model_bundle(
        checkpoint=args.checkpoint,
        device=args.device,
        need_renderer=bool(args.save_mesh or args.write_vis),
    )
    summary = process_scene(
        model=model,
        model_cfg=model_cfg,
        renderer=renderer,
        device=device,
        img_folder=args.img_folder,
        bbox_json=args.bbox_json,
        side_json=args.side_json,
        out_folder=args.out_folder,
        rescale_factor=args.rescale_factor,
        batch_size=args.batch_size,
        save_mesh=args.save_mesh,
        write_vis=args.write_vis,
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
