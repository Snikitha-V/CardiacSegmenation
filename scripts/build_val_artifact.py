#!/usr/bin/env python3
"""Build artifact-only validation set from held-out patients in generated_motion."""
from pathlib import Path
import nibabel as nib
import numpy as np
import cv2

def normalize_to_thws(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr[np.newaxis, :, :, np.newaxis].astype(np.float32)
    if arr.ndim == 3:
        return arr[np.newaxis, :, :, :].astype(np.float32)
    if arr.ndim == 4:
        shapes = list(arr.shape)
        t_candidates = [i for i, s in enumerate(shapes) if s <= 60]
        if t_candidates:
            t_axis = min(t_candidates, key=lambda i: shapes[i])
        else:
            t_axis = np.argmin(shapes)
        axes = [i for i in range(4) if i != t_axis]
        new_order = [t_axis] + axes
        return np.transpose(arr, new_order).astype(np.float32)
    return arr.astype(np.float32)

def save_slices(img, gt, out_img_dir, out_mask_dir, prefix):
    img = normalize_to_thws(img)
    gt = normalize_to_thws(gt)
    T, H, W, S = img.shape
    if gt.shape[0] != T:
        gt = np.repeat(gt, T, axis=0)[:T]
    for t in range(T):
        for s in range(S):
            frame = img[t, :, :, s]
            mask = gt[t, :, :, s] if s < gt.shape[3] else gt[t, :, :, 0]
            if frame.max() > frame.min():
                frame = (frame - frame.min()) / (frame.max() - frame.min())
            frame_u8 = (255 * frame).astype(np.uint8)
            mask_u8 = np.clip(mask, 0, 3).astype(np.uint8)
            name = f"{prefix}_t{t:03d}_s{s:03d}.png"
            cv2.imwrite(str(out_img_dir / name), frame_u8)
            cv2.imwrite(str(out_mask_dir / name), mask_u8)

def main():
    # Read heldout patients from clean val split
    heldout_file = Path('data/png/val_clean/heldout_patients.txt')
    heldout = set(line.strip() for line in heldout_file.read_text().splitlines())
    print(f'Heldout patients: {heldout}')
    
    out_img = Path('data/png/val_artifact/img')
    out_mask = Path('data/png/val_artifact/mask')
    out_img.mkdir(parents=True, exist_ok=True)
    out_mask.mkdir(parents=True, exist_ok=True)
    
    # Process corrupted variants of heldout patients
    corrupted_dir = Path('data/generated_motion/train/corrupted')
    count = 0
    for patient_dir in corrupted_dir.iterdir():
        if patient_dir.is_dir() and patient_dir.name in heldout:
            for nii_file in patient_dir.glob('*.nii.gz'):
                # Skip GT files
                if '_gt' in nii_file.name:
                    continue
                # Only process variant files (corrupted)
                if '_variant_' not in nii_file.name:
                    continue
                # Handle double extension .nii.gz
                base_name = nii_file.name.replace('.nii.gz', '')
                gt_file = nii_file.parent / f"{base_name}_gt.nii.gz"
                if not gt_file.exists():
                    print(f'No GT for {nii_file.name}, expected {gt_file.name}')
                    continue
                
                img = nib.load(str(nii_file)).get_fdata()
                gt = nib.load(str(gt_file)).get_fdata()
                save_slices(img, gt, out_img, out_mask, base_name)
                count += 1
    
    print(f'Processed {count} artifact NIfTIs')
    print(f'Val artifact: {len(list(out_img.glob("*.png")))} images')

if __name__ == '__main__':
    main()