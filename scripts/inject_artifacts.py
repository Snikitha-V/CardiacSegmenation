#!/usr/bin/env python3
"""Inject selected artifacts into ACDC dataset with reproducible parameters.

This script builds on `generate_ACDC.py` internals (ACDCMotionInjector, ArtifactConfig)
but allows selecting which artifacts to enable per-run, controlling n_variants and
severity. It avoids heavy radial undersampling by default (opt-in).
"""
import argparse
import json
from pathlib import Path
import multiprocessing as mp
from typing import List

from generate_ACDC import (
    ACDCMotionInjector,
    ArtifactConfig,
    generate_artifact_params,
    load_acdc_patient,
)
import nibabel as nib


def zero_out_unselected(params: ArtifactConfig, enabled: List[str]) -> ArtifactConfig:
    p = ArtifactConfig(**asdict(params) if 'asdict' in globals() else params.__dict__)
    # List of artifact parameter names mapping to enabled flags
    mapping = {
        'noise': 'noise_snr',
        'motion': 'motion_sigma',
        'misalign': 'misalign_px',
        'bias': 'bias_level',
        'radial': 'radial_undersample_factor',
        'epi': 'epi_factor',
        't2star': 't2star_blur',
        'ghost': 'ghost_intensity',
        'arrhythmia': 'arrhythmia_jitter',
    }
    for k, v in mapping.items():
        if k not in enabled:
            # set to neutral value
            if isinstance(getattr(p, v), float):
                # bias_level and radial_undersample_factor are multiplicative; neutral=1.0
                if v in ('bias_level', 'radial_undersample_factor'):
                    setattr(p, v, 1.0)
                elif 'level' in v or 'bias' in v:
                    setattr(p, v, 1.0)
                else:
                    setattr(p, v, 0.0)
            else:
                setattr(p, v, 0)
    return p


def process_patient_args(args):
    patient_dir, output_dir, n_variants, severity, enabled, seed = args
    image, label, affine, patient_id = load_acdc_patient(patient_dir)
    injector = ACDCMotionInjector(seed=seed)

    # Save clean variant
    clean_dir = output_dir / "clean" / patient_id
    clean_dir.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(image, affine), clean_dir / f"{patient_id}_clean.nii.gz")
    nib.save(nib.Nifti1Image(label, affine), clean_dir / f"{patient_id}_clean_gt.nii.gz")

    metadata = []
    metadata.append({
        'patient_id': patient_id,
        'variant_id': f"{patient_id}_clean",
        'artifact_type': 'clean',
        'severity': 0.0,
        'file_path': str(clean_dir / f"{patient_id}_clean.nii.gz"),
        'gt_path': str(clean_dir / f"{patient_id}_clean_gt.nii.gz"),
    })

    for i in range(n_variants):
        params = generate_artifact_params(severity)
        params = zero_out_unselected(params, enabled)
        corrupted = injector.corrupt_patient(image, params)

        variant_id = f"{patient_id}_variant_{i:03d}"
        corrupted_dir = output_dir / "corrupted" / patient_id
        corrupted_dir.mkdir(parents=True, exist_ok=True)

        nib.save(nib.Nifti1Image(corrupted, affine), corrupted_dir / f"{variant_id}.nii.gz")
        nib.save(nib.Nifti1Image(label, affine), corrupted_dir / f"{variant_id}_gt.nii.gz")
        with open(corrupted_dir / f"{variant_id}_params.json", "w") as f:
            json.dump(params.__dict__, f, indent=2)

        severity_score = sum([
            (30 - params.noise_snr) / 30 if hasattr(params, 'noise_snr') else 0,
            min(params.motion_sigma / 5.0, 1.0),
            min(params.misalign_px / 15.0, 1.0),
            (1.0 - params.bias_level),
            min(params.radial_undersample_factor - 1.0, 1.0),
            params.epi_factor,
            min(params.t2star_blur / 4.0, 1.0)
        ]) / 7.0

        metadata.append({
            'patient_id': patient_id,
            'variant_id': variant_id,
            'artifact_type': 'mixed',
            'severity': severity_score,
            'file_path': str(corrupted_dir / f"{variant_id}.nii.gz"),
            'gt_path': str(corrupted_dir / f"{variant_id}_gt.nii.gz"),
            **params.__dict__,
        })

    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True, help='Path to ACDC patient folders')
    parser.add_argument('--output', type=Path, required=True, help='Output dir')
    parser.add_argument('--n_variants', type=int, default=1)
    parser.add_argument('--severity', choices=['random', 'mild', 'severe'], default='mild')
    parser.add_argument('--artifacts', type=str, default='noise,motion,misalign,bias',
                        help='Comma separated list: noise,motion,misalign,bias,radial,epi,t2star,ghost,arrhythmia')
    parser.add_argument('--n_workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    patient_dirs = [d for d in args.input.iterdir() if d.is_dir() and d.name.startswith('patient')]

    pool_args = []
    enabled = [a.strip() for a in args.artifacts.split(',') if a.strip()]
    for pd in patient_dirs:
        pool_args.append((pd, args.output, args.n_variants, args.severity, enabled, args.seed + hash(pd.name) % (2**16)))

    all_metadata = []
    with mp.Pool(args.n_workers) as pool:
        for batch in pool.imap_unordered(process_patient_args, pool_args):
            all_metadata.extend(batch)

    import pandas as pd
    pd.DataFrame(all_metadata).to_csv(args.output / 'motion_dataset_metadata.csv', index=False)
    print(f"Wrote metadata to {args.output / 'motion_dataset_metadata.csv'}")


if __name__ == '__main__':
    from dataclasses import asdict
    main()
