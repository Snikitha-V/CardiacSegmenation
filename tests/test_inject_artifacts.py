import numpy as np
import nibabel as nib
from pathlib import Path
from scripts.inject_artifacts import process_patient_args


def make_nifti(array, affine=None):
    if affine is None:
        affine = np.eye(4)
    return nib.Nifti1Image(array, affine)


def test_process_patient_noise_only(tmp_path):
    # Make patient
    patient_dir = tmp_path / 'patient001'
    patient_dir.mkdir()

    # Create small image (T,H,W,S) in X,Y,Z,T ordering initially
    img = np.random.rand(64, 64, 1, 10).astype(np.float32)  # X,Y,S,T
    lab = (np.random.randint(0, 2, size=(64, 64, 1))).astype(np.uint8)

    nib.save(make_nifti(img), patient_dir / 'patient001_4d.nii.gz')
    nib.save(make_nifti(lab), patient_dir / 'patient001_gt.nii.gz')

    outdir = tmp_path / 'out'
    outdir.mkdir()

    metadata = process_patient_args((patient_dir, outdir, 1, 'mild', ['noise'], 123))

    # Expect 2 entries (clean + 1 variant)
    assert len(metadata) == 2
    variant = [m for m in metadata if m['artifact_type'] == 'mixed'][0]
    # Radial undersample should be neutral (1.0) since not selected
    assert float(variant['radial_undersample_factor']) == 1.0
    # Noise_snr should be present and likely < 30 (mild sets to 25)
    assert 'noise_snr' in variant
    assert outdir.exists()