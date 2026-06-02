#!/usr/bin/env python3
"""Experiment runner: sweep artifact types and severities, generate artifacts,
convert to PNGs, run short training and collect results.

Designed for quick E2E tests (small patient subset, few epochs) to measure
impact of specific artifact types on segmentation accuracy.
"""
import argparse
import subprocess
import csv
import shutil
from pathlib import Path
import random
import time

from scripts.inject_artifacts import process_patient_args
from scripts.convert_nii_to_png import save_slices


def convert_generated_to_pngs(generated_dir: Path, out_png_dir: Path):
    out_img_dir = out_png_dir / 'img'
    out_mask_dir = out_png_dir / 'mask'
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    for variant_dir in generated_dir.glob('**'):
        if variant_dir.is_dir():
            for nii_file in variant_dir.glob('*.nii.gz'):
                if nii_file.name.endswith('_gt.nii.gz'):
                    continue
                gt_file = variant_dir / (nii_file.stem + '_gt.nii.gz')
                if not gt_file.exists():
                    possible = list(variant_dir.glob('*_gt.nii.gz'))
                    if possible:
                        gt_file = possible[0]
                    else:
                        continue
                prefix = f"{nii_file.parent.name}__{nii_file.stem}"
                save_slices(nii_file, gt_file, out_img_dir, out_mask_dir, prefix)


def run_training(python_exe: str, train_dir: str, val_dir: str, extra_train_dir: str, epochs: int, batch_size: int):
    cmd = [python_exe, 'src/02_train.py', '--epochs', str(epochs), '--batch_size', str(batch_size), '--train_dir', train_dir, '--val_dir', val_dir]
    if extra_train_dir:
        cmd += ['--extra_train_dir', extra_train_dir]
    print('Running training:', ' '.join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + '\n' + p.stderr
    # parse best val dice
    best = None
    for line in out.splitlines():
        if 'Best val dice' in line:
            try:
                best = float(line.strip().split()[-1])
            except Exception:
                pass
    return best, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('data/raw/database/training'))
    parser.add_argument('--output_root', type=Path, default=Path('data/generated_experiments'))
    parser.add_argument('--artifacts', type=str, default='noise,motion,misalign,bias')
    parser.add_argument('--severities', type=str, default='mild')
    parser.add_argument('--n_variants', type=int, default=1)
    parser.add_argument('--n_patients', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--python_exe', type=str, default=str(Path('venv') / 'Scripts' / 'python.exe'))
    parser.add_argument('--val_dir', type=str, default='data/png/val')
    args = parser.parse_args()

    artifacts = [a.strip() for a in args.artifacts.split(',') if a.strip()]
    severities = [s.strip() for s in args.severities.split(',') if s.strip()]

    patient_dirs = [d for d in args.input.iterdir() if d.is_dir() and d.name.startswith('patient')]
    random.seed(args.seed)
    selected = random.sample(patient_dirs, min(args.n_patients, len(patient_dirs)))

    results = []
    for art in artifacts:
        for sev in severities:
            stamp = int(time.time())
            outdir = args.output_root / f"{art}_{sev}_{stamp}"
            outdir.mkdir(parents=True, exist_ok=True)

            # Generate artifacts for selected patients
            all_meta = []
            for pd in selected:
                meta = process_patient_args((pd, outdir, args.n_variants, sev, [art], args.seed + hash(pd.name) % (2**16)))
                all_meta.extend(meta)

            # Convert to PNGs
            png_dir = Path('data/png') / f"exp_{art}_{sev}_{stamp}"
            if png_dir.exists():
                shutil.rmtree(png_dir)
            convert_generated_to_pngs(outdir, png_dir)

            # Train (use current dataset as extra training)
            best, out = run_training(str(args.python_exe), 'data/png/train', args.val_dir, str(png_dir), args.epochs, args.batch_size)

            results.append({'artifact': art, 'severity': sev, 'best_val_dice': best, 'outdir': str(outdir), 'png_dir': str(png_dir)})

    # write results csv
    csvp = args.output_root / 'experiment_results.csv'
    with open(csvp, 'w', newline='') as cf:
        writer = csv.DictWriter(cf, fieldnames=list(results[0].keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print('Wrote results to', csvp)

if __name__ == '__main__':
    main()