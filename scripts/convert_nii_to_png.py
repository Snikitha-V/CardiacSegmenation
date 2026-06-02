#!/usr/bin/env python3
import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
import cv2

def save_slices(nii_path, gt_path, out_img_dir, out_mask_dir, prefix):
    img = nib.load(str(nii_path)).get_fdata()
    gt = nib.load(str(gt_path)).get_fdata()
    # Normalize handling for different dims. Use robust normalization to (T,H,W,S)
    try:
        from generate_ACDC import normalize_to_thws
        img = normalize_to_thws(img)
        gt = normalize_to_thws(gt)
    except Exception:
        # conservative fallback: leave as-is
        pass
    # Possible img shapes now: (T,H,W,S), (T,H,W), (H,W,S), (H,W)
    def get_frame_and_mask(t, s):
        # frame selection
        if img.ndim == 4:
            frame = img[t, ..., s]
        elif img.ndim == 3:
            # ambiguous: could be (T,H,W) or (H,W,S)
            if img.shape[0] <= 30 and img.shape[2] <= 30:
                # treat as (T,H,W)
                frame = img[t]
            else:
                # treat as (H,W,S)
                frame = img[..., s]
        elif img.ndim == 2:
            frame = img
        else:
            raise ValueError(f'Unsupported image dims: {img.shape}')

        # mask selection with graceful fallbacks
        if gt.ndim == img.ndim:
            try:
                if gt.ndim == 4:
                    mask = gt[t, ..., s]
                elif gt.ndim == 3:
                    if gt.shape == img.shape:
                        mask = gt[t, ..., s] if gt.shape[0] == img.shape[0] else gt[..., s]
                    else:
                        # try to match by indexing
                        try:
                            mask = gt[t]
                        except Exception:
                            mask = gt[..., s]
                elif gt.ndim == 2:
                    mask = gt
                else:
                    mask = gt
            except IndexError:
                # fallback: pick nearest available index
                try:
                    tt = min(t, gt.shape[0]-1) if gt.ndim >= 1 else 0
                    ss = min(s, gt.shape[-1]-1) if gt.ndim >= 3 else 0
                    if gt.ndim == 4:
                        mask = gt[tt, ..., ss]
                    elif gt.ndim == 3:
                        if gt.shape[0] == img.shape[0]:
                            mask = gt[tt]
                        else:
                            mask = gt[..., ss]
                    elif gt.ndim == 2:
                        mask = gt
                    else:
                        mask = np.zeros_like(frame)
                except Exception:
                    mask = np.zeros_like(frame)
        else:
            # fallback attempts
            if gt.ndim == 3 and img.ndim == 4:
                # gt might be (H,W,S) or (T,H,W)
                if gt.shape[0] == img.shape[0]:
                    mask = gt[t]
                else:
                    mask = gt[..., s]
            elif gt.ndim == 2:
                mask = gt
            else:
                # last resort: try indexing with t and s if possible
                try:
                    mask = gt[t, ..., s]
                except Exception:
                    mask = np.zeros_like(frame)

        return frame, mask

    # determine loop ranges
    if img.ndim == 4:
        T, H, W, S = img.shape
    elif img.ndim == 3:
        # assume time dim if first dim small
        if img.shape[0] <= 30:
            T = img.shape[0]
            H, W = img.shape[1], img.shape[2]
            S = 1
        else:
            H, W, S = img.shape
            T = 1
    elif img.ndim == 2:
        T, H, W, S = 1, img.shape[0], img.shape[1], 1
    else:
        raise ValueError(f'Unexpected image dims: {img.shape}')

    for t in range(T):
        for s in range(S):
            frame, mask = get_frame_and_mask(t, s)

            # normalize frame to 0-255
            if np.nanmax(frame) > np.nanmin(frame):
                frame_n = (frame - np.nanmin(frame)) / (np.nanmax(frame) - np.nanmin(frame))
            else:
                frame_n = frame
            frame_u8 = (255.0 * np.nan_to_num(frame_n)).astype(np.uint8)

            # ensure mask is integer class 0..3
            mask_u8 = np.clip(np.round(mask), 0, 3).astype(np.uint8)

            name = f"{prefix}_t{t:03d}_s{s:03d}.png"
            cv2.imwrite(str(out_img_dir / name), frame_u8)
            cv2.imwrite(str(out_mask_dir / name), mask_u8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=Path, required=True)
    parser.add_argument('--output_png_dir', type=Path, required=True)
    parser.add_argument('--split', type=str, default='train')
    args = parser.parse_args()

    out_img_dir = args.output_png_dir / args.split / 'img'
    out_mask_dir = args.output_png_dir / args.split / 'mask'
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    # collect nii files: clean and corrupted
    for variant_dir in args.input_dir.glob('**'):
        if variant_dir.is_dir():
            for nii_file in variant_dir.glob('*.nii.gz'):
                if nii_file.name.endswith('_gt.nii.gz'):
                    continue
                # find gt file
                gt_file = variant_dir / (nii_file.stem + '_gt.nii.gz')
                if not gt_file.exists():
                    # try common alternative names
                    possible = list(variant_dir.glob('*_gt.nii.gz'))
                    if possible:
                        gt_file = possible[0]
                    else:
                        print(f'No GT found for {nii_file}, skipping')
                        continue
                prefix = nii_file.stem
                save_slices(nii_file, gt_file, out_img_dir, out_mask_dir, prefix)

if __name__ == '__main__':
    main()
