#!/usr/bin/env python3
from pathlib import Path
import nibabel as nib
import numpy as np
import cv2

root = Path('data/raw/database/training')
out_img = Path('data/png/train/img')
out_mask = Path('data/png/train/mask')
out_img.mkdir(parents=True, exist_ok=True)
out_mask.mkdir(parents=True, exist_ok=True)

count = 0
for patient_dir in sorted(root.iterdir()):
    if not patient_dir.is_dir():
        continue
    pid = patient_dir.name
    # pair image frames with their corresponding *_gt.nii.gz files
    gt_files = sorted(patient_dir.glob(f'{pid}_frame*_gt.nii.gz'))
    for gt in gt_files:
        # derive image filename by removing the '_gt' suffix
        img_name = gt.name.replace('_gt', '')
        f = patient_dir / img_name
        if not f.exists():
            print(f'No image file for GT {gt}, skipping')
            continue
        try:
            img = nib.load(str(f)).get_fdata()
            mask = nib.load(str(gt)).get_fdata()
        except Exception as e:
            print('Error loading', f, e)
            continue

        # img could be 2D or 3D; handle 2D and single-slice
        if img.ndim == 2:
            frame = img
            msk = mask
            name = f.name.replace('.nii.gz', '.png')
            # normalize
            if frame.max() > frame.min():
                fn = (frame - frame.min()) / (frame.max() - frame.min())
            else:
                fn = frame
            fn_u8 = (255*fn).astype('uint8')
            msk_u8 = np.clip(np.round(msk), 0, 3).astype('uint8')
            cv2.imwrite(str(out_img / name), fn_u8)
            cv2.imwrite(str(out_mask / name), msk_u8)
            count += 1
        elif img.ndim == 3:
            # assume (H,W,S) or (T,H,W)
            if img.shape[0] <= 10 and img.shape[2] <= 10:
                # treat as (T,H,W) unlikely; fallback to taking middle slice
                for idx in range(img.shape[0]):
                    frame = img[idx]
                    msk = mask[idx]
                    name = f.stem + f'_t{idx:03d}.png'
                    if frame.max() > frame.min():
                        fn = (frame - frame.min()) / (frame.max() - frame.min())
                    else:
                        fn = frame
                    cv2.imwrite(str(out_img / name), (255*fn).astype('uint8'))
                    cv2.imwrite(str(out_mask / name), np.clip(np.round(msk),0,3).astype('uint8'))
                    count += 1
            else:
                # assume (H,W,S) -> save each slice
                H,W,S = img.shape
                for s in range(S):
                    frame = img[..., s]
                    msk = mask[..., s]
                    name = f.stem + f'_s{s:03d}.png'
                    if frame.max() > frame.min():
                        fn = (frame - frame.min()) / (frame.max() - frame.min())
                    else:
                        fn = frame
                    cv2.imwrite(str(out_img / name), (255*fn).astype('uint8'))
                    cv2.imwrite(str(out_mask / name), np.clip(np.round(msk),0,3).astype('uint8'))
                    count += 1
        else:
            print('Unsupported dim', img.shape)

print('Wrote', count, 'PNG pairs to data/png/train')
