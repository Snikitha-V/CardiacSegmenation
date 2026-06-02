#!/usr/bin/env python3
"""Extract clean NIfTIs from generated_motion/train/clean and convert to PNGs."""
import shutil
from pathlib import Path
from scripts.convert_nii_to_png import save_slices

out_img = Path('data/png/train_clean/img')
out_mask = Path('data/png/train_clean/mask')
out_img.mkdir(parents=True, exist_ok=True)
out_mask.mkdir(parents=True, exist_ok=True)

clean_dir = Path('data/generated_motion/train/clean')
count = 0
for patient_dir in clean_dir.iterdir():
    if patient_dir.is_dir():
        for nii_file in patient_dir.glob('*_clean.nii.gz'):
            if '_gt' in nii_file.name:
                continue
            gt_file = nii_file.parent / f"{nii_file.stem}_gt.nii.gz"
            if not gt_file.exists():
                # Try alternative GT name
                alt_gt = list(nii_file.parent.glob('*_clean_gt.nii.gz'))
                if alt_gt:
                    gt_file = alt_gt[0]
                else:
                    continue
            save_slices(nii_file, gt_file, out_img, out_mask, prefix=nii_file.stem)
            count += 1

print(f'Converted {count} clean NIfTIs')
print(f'Train_clean size: {len(list(out_img.glob("*.png")))}')