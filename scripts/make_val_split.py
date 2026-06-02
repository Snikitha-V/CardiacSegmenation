#!/usr/bin/env python3
"""Create a small validation split by sampling PNG pairs from an image folder."""
import argparse
import random
from pathlib import Path
import shutil

parser = argparse.ArgumentParser()
parser.add_argument('--src_img', type=Path, default=Path('data/png/train_artifact/img'))
parser.add_argument('--src_mask', type=Path, default=Path('data/png/train_artifact/mask'))
parser.add_argument('--dst', type=Path, default=Path('data/png/val'))
parser.add_argument('--n', type=int, default=200)
args = parser.parse_args()

args.dst.mkdir(parents=True, exist_ok=True)
img_out = args.dst / 'img'
mask_out = args.dst / 'mask'
img_out.mkdir(parents=True, exist_ok=True)
mask_out.mkdir(parents=True, exist_ok=True)

images = sorted(args.src_img.glob('*.png'))
if len(images) == 0:
    print('No images found in', args.src_img)
    raise SystemExit(1)

selected = random.sample(images, min(len(images), args.n))
for img in selected:
    mask = args.src_mask / img.name
    if not mask.exists():
        # try fallback mask name patterns
        alt = args.src_mask.glob(img.stem + '*.png')
        alt = list(alt)
        if alt:
            mask = alt[0]
        else:
            continue
    shutil.copy(img, img_out / img.name)
    shutil.copy(mask, mask_out / img.name)

print('Copied', len(list(img_out.glob('*.png'))), 'images to', img_out)