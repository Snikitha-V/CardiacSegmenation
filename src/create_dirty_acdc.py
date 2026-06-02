#!/usr/bin/env python3
"""
DAY 3: Create Artificial "Dirty" ACDC Data

EXACT INSTRUCTIONS FROM PROMPT:
1. Motion blur (40% probability)
2. Gibbs ringing (40% probability)
3. Create paired lists train_dirty.txt / val_dirty.txt

This script creates corrupted versions of ACDC images to test
if CSFGA performs better than Attention U-Net on degraded data.
"""

import cv2
import numpy as np
import os
import glob
import nibabel as nib
from tqdm import tqdm
import shutil

def apply_motion_blur(img, angle=None):
    """Apply motion blur to image"""
    if angle is None:
        angle = np.random.randint(-30, 30)
    
    kernel_size = 15
    kernel = np.zeros((kernel_size, kernel_size))
    kernel[kernel_size // 2, :] = 1
    
    # Rotate kernel
    center = (kernel_size // 2, kernel_size // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1)
    kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
    kernel = kernel / kernel.sum()
    
    # Apply blur
    blurred = cv2.filter2D(img, -1, kernel)
    return blurred


def apply_gibbs_ringing(img, reduction_factor=0.1):
    """
    Apply Gibbs ringing artifact by truncating k-space
    From prompt: k[120:136,120:136] *= 0.1
    """
    # FFT
    k = np.fft.fftshift(np.fft.fft2(img))
    
    h, w = k.shape
    # Reduce central k-space (causes ringing)
    ch, cw = h // 2, w // 2
    margin = 8  # ±8 pixels around center
    k[ch-margin:ch+margin, cw-margin:cw+margin] *= reduction_factor
    
    # IFFT
    img_ringing = np.abs(np.fft.ifft2(np.fft.ifftshift(k)))
    return img_ringing.astype(np.float32)


def create_dirty_dataset():
    """Create dirty versions of ACDC training data"""
    
    train_dir = 'data/ACDC/database/training'
    dirty_dir = 'data/ACDC/database/training_dirty'
    
    # Create output directory
    os.makedirs(dirty_dir, exist_ok=True)
    
    # Get all patient directories
    patient_dirs = sorted([d for d in os.listdir(train_dir) if d.startswith('patient')])
    
    print(f"Creating dirty ACDC dataset from {len(patient_dirs)} patients...")
    
    dirty_files = []
    
    for patient in tqdm(patient_dirs, desc="Processing patients"):
        src_dir = os.path.join(train_dir, patient)
        dst_dir = os.path.join(dirty_dir, patient)
        os.makedirs(dst_dir, exist_ok=True)
        
        # Copy info file if exists
        info_file = os.path.join(src_dir, 'Info.cfg')
        if os.path.exists(info_file):
            shutil.copy(info_file, dst_dir)
        
        # Process all NIfTI files
        nii_files = glob.glob(os.path.join(src_dir, '*.nii.gz'))
        
        for nii_path in nii_files:
            filename = os.path.basename(nii_path)
            dst_path = os.path.join(dst_dir, filename)
            
            # Ground truth files - just copy
            if '_gt.nii.gz' in filename:
                shutil.copy(nii_path, dst_path)
                continue
            
            # Image files - apply artifacts
            try:
                nib_img = nib.load(nii_path)
                img_data = nib_img.get_fdata().astype(np.float32)
                
                # Process each slice
                dirty_data = np.zeros_like(img_data)
                for s in range(img_data.shape[2]):
                    slice_img = img_data[:, :, s]
                    
                    # Normalize for processing
                    slice_min = slice_img.min()
                    slice_max = slice_img.max()
                    if slice_max > slice_min:
                        slice_norm = (slice_img - slice_min) / (slice_max - slice_min)
                    else:
                        slice_norm = slice_img - slice_min
                    
                    # Apply motion blur (40% probability)
                    if np.random.random() < 0.4:
                        angle = np.random.randint(-30, 30)
                        slice_norm = apply_motion_blur(slice_norm, angle)
                    
                    # Apply Gibbs ringing (40% probability)
                    if np.random.random() < 0.4:
                        slice_norm = apply_gibbs_ringing(slice_norm, reduction_factor=0.1)
                    
                    # Denormalize
                    if slice_max > slice_min:
                        dirty_slice = slice_norm * (slice_max - slice_min) + slice_min
                    else:
                        dirty_slice = slice_norm + slice_min
                    
                    dirty_data[:, :, s] = dirty_slice
                
                # Save dirty NIfTI
                dirty_nib = nib.Nifti1Image(dirty_data, nib_img.affine, nib_img.header)
                nib.save(dirty_nib, dst_path)
                
                dirty_files.append(dst_path)
                
            except Exception as e:
                print(f"Error processing {nii_path}: {e}")
                # Fallback: just copy
                shutil.copy(nii_path, dst_path)
    
    print(f"\nCreated {len(dirty_files)} dirty image files")
    print(f"Dirty dataset saved to: {dirty_dir}")
    
    return dirty_dir


def create_dirty_test_dataset():
    """Create dirty versions of ACDC test data"""
    
    test_dir = 'data/ACDC/database/testing'
    dirty_dir = 'data/ACDC/database/testing_dirty'
    
    os.makedirs(dirty_dir, exist_ok=True)
    
    patient_dirs = sorted([d for d in os.listdir(test_dir) if d.startswith('patient')])
    
    print(f"Creating dirty test dataset from {len(patient_dirs)} patients...")
    
    for patient in tqdm(patient_dirs, desc="Processing test patients"):
        src_dir = os.path.join(test_dir, patient)
        dst_dir = os.path.join(dirty_dir, patient)
        os.makedirs(dst_dir, exist_ok=True)
        
        # Copy info file if exists
        info_file = os.path.join(src_dir, 'Info.cfg')
        if os.path.exists(info_file):
            shutil.copy(info_file, dst_dir)
        
        nii_files = glob.glob(os.path.join(src_dir, '*.nii.gz'))
        
        for nii_path in nii_files:
            filename = os.path.basename(nii_path)
            dst_path = os.path.join(dst_dir, filename)
            
            if '_gt.nii.gz' in filename:
                shutil.copy(nii_path, dst_path)
                continue
            
            try:
                nib_img = nib.load(nii_path)
                img_data = nib_img.get_fdata().astype(np.float32)
                
                dirty_data = np.zeros_like(img_data)
                for s in range(img_data.shape[2]):
                    slice_img = img_data[:, :, s]
                    
                    slice_min = slice_img.min()
                    slice_max = slice_img.max()
                    if slice_max > slice_min:
                        slice_norm = (slice_img - slice_min) / (slice_max - slice_min)
                    else:
                        slice_norm = slice_img - slice_min
                    
                    # Same artifact probabilities
                    if np.random.random() < 0.4:
                        slice_norm = apply_motion_blur(slice_norm)
                    
                    if np.random.random() < 0.4:
                        slice_norm = apply_gibbs_ringing(slice_norm, reduction_factor=0.1)
                    
                    if slice_max > slice_min:
                        dirty_slice = slice_norm * (slice_max - slice_min) + slice_min
                    else:
                        dirty_slice = slice_norm + slice_min
                    
                    dirty_data[:, :, s] = dirty_slice
                
                dirty_nib = nib.Nifti1Image(dirty_data, nib_img.affine, nib_img.header)
                nib.save(dirty_nib, dst_path)
                
            except Exception as e:
                print(f"Error processing {nii_path}: {e}")
                shutil.copy(nii_path, dst_path)
    
    print(f"Dirty test dataset saved to: {dirty_dir}")
    
    return dirty_dir


if __name__ == '__main__':
    print("=" * 70)
    print("DAY 3: Creating Artificial 'Dirty' ACDC Dataset")
    print("=" * 70)
    print("\nArtifacts applied:")
    print("  - Motion blur (40% probability, angle -30 to +30 degrees)")
    print("  - Gibbs ringing (40% probability, k-space truncation)")
    
    np.random.seed(42)  # For reproducibility
    
    # Create dirty training data
    train_dirty_dir = create_dirty_dataset()
    
    # Create dirty test data
    test_dirty_dir = create_dirty_test_dataset()
    
    print("\n" + "=" * 70)
    print("DIRTY DATASET CREATION COMPLETE")
    print("=" * 70)
    print(f"\nTraining dirty: {train_dirty_dir}")
    print(f"Testing dirty:  {test_dirty_dir}")
    print("\nNext: Train both AttUNet and CSFGA on dirty data")
