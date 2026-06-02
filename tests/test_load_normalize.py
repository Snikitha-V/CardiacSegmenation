import numpy as np
import nibabel as nib
from pathlib import Path
from generate_ACDC import load_acdc_patient, normalize_to_thws


def make_nifti(array, affine=None):
    if affine is None:
        affine = np.eye(4)
    return nib.Nifti1Image(array, affine)


def test_load_with_misaligned_axes(tmp_path):
    # Create a fake patient dir
    patient_dir = tmp_path / "patient001"
    patient_dir.mkdir()

    # Image in X,Y,Z,T ordering -> shape (216,256,10,30)
    img = np.random.rand(216, 256, 10, 30).astype(np.float32)
    lab = (np.random.randint(0, 2, size=(216, 256, 10))).astype(np.uint8)

    nib.save(make_nifti(img), patient_dir / "patient001_4d.nii.gz")
    nib.save(make_nifti(lab), patient_dir / "patient001_gt.nii.gz")

    image, label, affine, pid = load_acdc_patient(patient_dir)

    # After normalization image should be (T, H, W, S)
    assert image.ndim == 4
    assert label.ndim == 4
    assert image.shape[0] == 30  # time
    assert image.shape[3] == 10  # slices
    # Label should be replicated across time
    assert label.shape == image.shape


def test_normalize_to_thws_various_shapes():
    a = np.random.rand(30, 216, 256)
    out = normalize_to_thws(a)
    assert out.shape == (30, 216, 256, 1)

    b = np.random.rand(216, 256, 10, 30)
    out2 = normalize_to_thws(b)
    assert out2.shape == (30, 216, 256, 10)

    c = np.random.rand(216, 256)
    out3 = normalize_to_thws(c)
    assert out3.shape == (1, 216, 256, 1)