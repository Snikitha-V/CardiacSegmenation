#!/usr/bin/env python3
"""Extract only corrupted (artifact) images from held-out validation patients."""
from pathlib import Path
import shutil

# Read heldout patients
heldout = set()
heldout_file = Path('data/png/val/heldout_patients.txt')
if heldout_file.exists():
    heldout = set(line.strip() for line in heldout_file.read_text().splitlines())
else:
    print('No heldout_patients.txt found')
    raise SystemExit(1)

print('Heldout patients:', heldout)

out_img = Path('data/png/val_artifact_only/img')
out_mask = Path('data/png/val_artifact_only/mask')
out_img.mkdir(parents=True, exist_ok=True)
out_mask.mkdir(parents=True, exist_ok=True)

# Copy only corrupted images (variant_000, not clean)
val_src_img = Path('data/png/val/img')
val_src_mask = Path('data/png/val/mask')
count = 0
for fn in val_src_img.glob('*.png'):
    # Check if it's an artifact (contains variant)
    if '_variant_' in fn.name or '_corrupted_' in fn.name:
        # Check if it matches a heldout patient
        patient = fn.name.split('_')[0]
        if patient in heldout:
            shutil.copy(fn, out_img / fn.name)
            mask = val_src_mask / fn.name
            if mask.exists():
                shutil.copy(mask, out_mask / fn.name)
            count += 1

print(f'Copied {count} artifact images to val_artifact_only')
print(f'Val_artifact_only size: {len(list(out_img.glob("*.png")))}')