#!/usr/bin/env python3
"""Create a patient-level validation split by moving all PNGs for selected
patients from training folders to a validation folder.
"""
import argparse
import random
from pathlib import Path
import shutil

parser = argparse.ArgumentParser()
parser.add_argument('--n_patients', type=int, default=10)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--generated_dir', type=Path, default=Path('data/generated_motion/train'))
parser.add_argument('--train_dir', type=Path, default=Path('data/png/train'))
parser.add_argument('--art_dir', type=Path, default=Path('data/png/train_artifact'))
parser.add_argument('--dst', type=Path, default=Path('data/png/val'))
args = parser.parse_args()

random.seed(args.seed)
# discover patient ids from generated_dir/corrupted (fallback to corrupted names)
corrupted_dir = args.generated_dir / 'corrupted'
if corrupted_dir.exists():
    patient_dirs = [p.name for p in corrupted_dir.iterdir() if p.is_dir()]
else:
    # fallback: scan filenames in art_dir
    patient_dirs = list({fn.split('_')[0] for fn in (args.art_dir / 'img').glob('*.png')})

if not patient_dirs:
    raise SystemExit('No patients found to select')

selected = random.sample(patient_dirs, min(args.n_patients, len(patient_dirs)))
print('Selected patients for val:', selected)

# ensure dst structure
img_out = args.dst / 'img'
mask_out = args.dst / 'mask'
img_out.mkdir(parents=True, exist_ok=True)
mask_out.mkdir(parents=True, exist_ok=True)

moved = {'img':0, 'mask':0}

# helper to move files from a source dir if they start with patient id
def move_matching(src_dir: Path, dst_dir: Path, patient: str):
    if not src_dir.exists():
        return 0
    count = 0
    for fn in src_dir.glob('*.png'):
        name = fn.name
        if name.startswith(f'{patient}_') or name.startswith(f'{patient}__') or name.startswith(f'{patient}.') or name.startswith(f'{patient}t') or name.startswith(f'{patient}t'):
            dest = dst_dir / name
            shutil.move(str(fn), str(dest))
            count += 1
    return count

# Also match files like patient001_t000_s000.png
for p in selected:
    # art dir
    moved['img'] += move_matching(args.art_dir / 'img', img_out, p)
    moved['mask'] += move_matching(args.art_dir / 'mask', mask_out, p)
    # original train dir
    moved['img'] += move_matching(args.train_dir / 'img', img_out, p)
    moved['mask'] += move_matching(args.train_dir / 'mask', mask_out, p)

print('Moved counts:', moved)
print('Validation set size:', len(list(img_out.glob('*.png'))))

# Verify no overlap remains
train_files = set([f.name for f in (args.train_dir / 'img').glob('*.png')]) if (args.train_dir / 'img').exists() else set()
art_files = set([f.name for f in (args.art_dir / 'img').glob('*.png')]) if (args.art_dir / 'img').exists() else set()
val_files = set([f.name for f in (img_out).glob('*.png')])
common_train_val = len(train_files & val_files)
common_art_val = len(art_files & val_files)
print('Common train/val:', common_train_val)
print('Common art/val:', common_art_val)

# write selected patients to file
with open(args.dst / 'heldout_patients.txt', 'w') as f:
    for p in selected:
        f.write(p + '\n')
print('Wrote heldout patient list to', args.dst / 'heldout_patients.txt')