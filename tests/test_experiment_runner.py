import nibabel as nib
import numpy as np
from pathlib import Path
import subprocess


def make_nifti(array, affine=None):
    import numpy as np
    if affine is None:
        affine = np.eye(4)
    return nib.Nifti1Image(array, affine)


def test_experiment_runner_minimal(tmp_path):
    # Setup minimal patient
    data_raw = tmp_path / 'data' / 'raw' / 'database' / 'training'
    patient_dir = data_raw / 'patient001'
    patient_dir.mkdir(parents=True)

    img = np.random.rand(64, 64, 1, 10).astype(np.float32)
    lab = (np.random.randint(0, 2, size=(64, 64, 1))).astype(np.uint8)
    nib.save(make_nifti(img), patient_dir / 'patient001_4d.nii.gz')
    nib.save(make_nifti(lab), patient_dir / 'patient001_gt.nii.gz')

    out_root = tmp_path / 'outroot'

    python_exe = str(Path('venv') / 'Scripts' / 'python.exe')
    cmd = [python_exe, 'scripts/experiment_runner.py', '--input', str(data_raw), '--output_root', str(out_root), '--artifacts', 'noise', '--severities', 'mild', '--n_variants', '1', '--n_patients', '1', '--epochs', '1', '--batch_size', '1']

    import os
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path.cwd())
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stdout + '\n' + p.stderr

    # check results csv
    csvp = out_root / 'experiment_results.csv'
    assert csvp.exists()

    # ensure png dir was created
    # find any png dir created under data/png
    pngs = list(Path('data/png').glob('exp_*'))
    assert len(pngs) >= 1