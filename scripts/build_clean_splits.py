#!/usr/bin/env python3
"""Build clean train/val PNGs from raw ACDC data with patient-level split."""
import random
from pathlib import Path
import nibabel as nib
import numpy as np
import cv2

def normalize_to_thws(arr):
    """Normalize array to (T, H, W, S) format."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr[np.newaxis, :, :, np.newaxis].astype(np.float32)
    if arr.ndim == 3:
        # Assume (H, W, S) for 3D
        return arr[np.newaxis, :, :, :].astype(np.float32)
    if arr.ndim == 4:
        # Detect time axis (smallest dim <= 60)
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
    """Save 2D slices as PNGs."""
    img = normalize_to_thws(img)
    gt = normalize_to_thws(gt)
    
    T, H, W, S = img.shape
    
    # Expand gt to match img time dimension if needed
    if gt.shape[0] != T:
        gt = np.repeat(gt, T, axis=0)[:T]
    
    for t in range(T):
        for s in range(S):
            frame = img[t, :, :, s]
            mask = gt[t, :, :, s] if s < gt.shape[3] else gt[t, :, :, 0]
            
            # Normalize frame to 0-255
            if frame.max() > frame.min():
                frame = (frame - frame.min()) / (frame.max() - frame.min())
            frame_u8 = (255 * frame).astype(np.uint8)
            mask_u8 = np.clip(mask, 0, 3).astype(np.uint8)
            
            name = f"{prefix}_t{t:03d}_s{s:03d}.png"
            cv2.imwrite(str(out_img_dir / name), frame_u8)
            cv2.imwrite(str(out_mask_dir / name), mask_u8)

def main():
    random.seed(42)
    
    raw_dir = Path('data/raw/database/training')
    patient_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir() and d.name.startswith('patient')])
    
    # Hold out 10 patients for validation
    val_patients = random.sample(patient_dirs, 10)
    train_patients = [p for p in patient_dirs if p not in val_patients]
    
    print(f'Train patients: {len(train_patients)}')
    print(f'Val patients: {len(val_patients)}')
    print(f'Val patient IDs: {[p.name for p in val_patients]}')
    
    # Save heldout patients list
    Path('data/png/val_clean').mkdir(parents=True, exist_ok=True)
    with open('data/png/val_clean/heldout_patients.txt', 'w') as f:
        for p in val_patients:
            f.write(p.name + '\n')
    
    # Process train patients
    train_img = Path('data/png/train_clean/img')
    train_mask = Path('data/png/train_clean/mask')
    train_img.mkdir(parents=True, exist_ok=True)
    train_mask.mkdir(parents=True, exist_ok=True)
    
    for pd in train_patients:
        patient_id = pd.name
        img_path = pd / f'{patient_id}_4d.nii.gz'
        
        if not img_path.exists():
            continue
        
        img = nib.load(str(img_path)).get_fdata()
        
        # Find GT (per-frame or full)
        gt_path = pd / f'{patient_id}_gt.nii.gz'
        if gt_path.exists():
            gt = nib.load(str(gt_path)).get_fdata()
        else:
            # Try per-frame GT
            frame_gts = sorted(pd.glob(f'{patient_id}_frame*_gt.nii.gz'))
            if frame_gts:
                gt = np.stack([nib.load(str(f)).get_fdata() for f in frame_gts], axis=0)
            else:
                continue
        
        save_slices(img, gt, train_img, train_mask, patient_id)
    
    # Process val patients
    val_img = Path('data/png/val_clean/img')
    val_mask = Path('data/png/val_clean/mask')
    val_img.mkdir(parents=True, exist_ok=True)
    val_mask.mkdir(parents=True, exist_ok=True)
    
    for pd in val_patients:
        patient_id = pd.name
        img_path = pd / f'{patient_id}_4d.nii.gz'
        
        if not img_path.exists():
            continue
        
        img = nib.load(str(img_path)).get_fdata()
        
        gt_path = pd / f'{patient_id}_gt.nii.gz'
        if gt_path.exists():
            gt = nib.load(str(gt_path)).get_fdata()
        else:
            frame_gts = sorted(pd.glob(f'{patient_id}_frame*_gt.nii.gz'))
            if frame_gts:
                gt = np.stack([nib.load(str(f)).get_fdata() for f in frame_gts], axis=0)
            else:
                continue
        
        save_slices(img, gt, val_img, val_mask, patient_id)
    
    print(f'Train clean: {len(list(train_img.glob("*.png")))} images')
    print(f'Val clean: {len(list(val_img.glob("*.png")))} images')

if __name__ == '__main__':
    main()