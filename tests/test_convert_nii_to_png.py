import numpy as np
import nibabel as nib
from pathlib import Path
from scripts.convert_nii_to_png import save_slices


def make_nifti(array, affine=None):
    if affine is None:
        affine = np.eye(4)
    return nib.Nifti1Image(array, affine)


def test_convert_4d_xyzt(tmp_path):
    # image in X,Y,Z,T ordering initially (216,256,10,30)
    img = np.random.rand(216, 256, 10, 30).astype(np.float32)
    # label as (H,W,S)
    lab = (np.random.randint(0, 3, size=(216, 256, 10))).astype(np.uint8)

    patient_dir = tmp_path / 'patient001'
    patient_dir.mkdir()
    img_path = patient_dir / 'patient001_4d.nii.gz'
    lab_path = patient_dir / 'patient001_gt.nii.gz'
    nib.save(make_nifti(img), img_path)
    nib.save(make_nifti(lab), lab_path)

    out_img_dir = tmp_path / 'out' / 'img'
    out_mask_dir = tmp_path / 'out' / 'mask'
    out_img_dir.mkdir(parents=True)
    out_mask_dir.mkdir(parents=True)

    save_slices(img_path, lab_path, out_img_dir, out_mask_dir, prefix='patient001')

    imgs = list(out_img_dir.glob('*.png'))
    masks = list(out_mask_dir.glob('*.png'))

    # Expect T * S images: 30 * 10 = 300
    assert len(imgs) == 30 * 10
    assert len(masks) == 30 * 10


def test_convert_3d_static(tmp_path):
    img = np.random.rand(256, 256, 10).astype(np.float32)  # H,W,S
    lab = (np.random.randint(0, 3, size=(256, 256, 10))).astype(np.uint8)

    patient_dir = tmp_path / 'patient002'
    patient_dir.mkdir()
    img_path = patient_dir / 'patient002_4d.nii.gz'
    lab_path = patient_dir / 'patient002_gt.nii.gz'
    nib.save(make_nifti(img), img_path)
    nib.save(make_nifti(lab), lab_path)

    out_img_dir = tmp_path / 'out2' / 'img'
    out_mask_dir = tmp_path / 'out2' / 'mask'
    out_img_dir.mkdir(parents=True)
    out_mask_dir.mkdir(parents=True)

    save_slices(img_path, lab_path, out_img_dir, out_mask_dir, prefix='patient002')

    imgs = list(out_img_dir.glob('*.png'))
    masks = list(out_mask_dir.glob('*.png'))

    # Expect S slices only (T=1): 1 * 10 = 10
    assert len(imgs) == 10
    assert len(masks) == 10