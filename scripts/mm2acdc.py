#!/usr/bin/env python
"""
mm2acdc.py — Convert M&M-AI dataset to ACDC-compatible format.

M&M-AI stores 4D NIfTI (X, Y, Slices, TimeFrames).
ACDC stores 3D NIfTI per ED/ES frame (X, Y, Slices).

This script:
  1. Reads the M&M CSV for ED/ES frame indices + vendor info
  2. Extracts ED and ES frames from 4D volumes
  3. Saves as 3D NIfTI in ACDC-like directory structure
"""
import os
import sys
import csv
import numpy as np
import nibabel as nib
from pathlib import Path

# ── Paths ───────────────────────────────────────────────────────
MMM_ROOT = r"C:\Users\student\Downloads\OpenDataset\OpenDataset"
MMM_CSV  = os.path.join(MMM_ROOT, "211230_M&Ms_Dataset_information_diagnosis_opendataset.csv")

DST_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "MnM")
os.makedirs(DST_ROOT, exist_ok=True)

# ── Read CSV metadata ──────────────────────────────────────────
def read_metadata(csv_path):
    """Read M&M CSV → dict[external_code] = {ED, ES, Vendor, Centre, ...}"""
    meta = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            code = row['External code'].strip()
            meta[code] = {
                'ED': int(row['ED']),
                'ES': int(row['ES']),
                'Vendor': row['VendorName'].strip(),
                'VendorCode': row['Vendor'].strip(),
                'Centre': row['Centre'].strip(),
                'Pathology': row.get('Pathology', '').strip(),
            }
    return meta

# ── Convert one patient ────────────────────────────────────────
def convert_patient(src_dir, code, ed_frame, es_frame, dst_dir):
    """Extract ED/ES frames from 4D M&M volume → 3D ACDC-like NIfTI."""
    img_path = os.path.join(src_dir, f"{code}_sa.nii.gz")
    gt_path  = os.path.join(src_dir, f"{code}_sa_gt.nii.gz")

    if not os.path.exists(img_path):
        return False, "image not found"
    if not os.path.exists(gt_path):
        return False, "gt not found"

    img_nii = nib.load(img_path)
    gt_nii  = nib.load(gt_path)
    img_data = img_nii.get_fdata()
    gt_data  = gt_nii.get_fdata()

    # Validate dimensions
    if img_data.ndim != 4:
        return False, f"image is {img_data.ndim}D, expected 4D"
    
    n_frames = img_data.shape[3]
    
    os.makedirs(dst_dir, exist_ok=True)
    saved = 0

    for frame_idx, frame_name in [(ed_frame, 'ED'), (es_frame, 'ES')]:
        if frame_idx >= n_frames:
            continue
        
        img_3d = img_data[:, :, :, frame_idx].astype(np.float32)
        gt_3d  = gt_data[:, :, :, frame_idx].astype(np.int16)
        
        # Clip GT labels to 0-3
        gt_3d = np.clip(gt_3d, 0, 3)
        
        # CRITICAL: M&M-AI uses 1=LV, 2=MYO, 3=RV
        # but ACDC uses 1=RV, 2=MYO, 3=LV
        # Swap labels 1 <-> 3 to match ACDC convention
        gt_remapped = gt_3d.copy()
        gt_remapped[gt_3d == 1] = 3   # M&M LV(1) -> ACDC LV(3)
        gt_remapped[gt_3d == 3] = 1   # M&M RV(3) -> ACDC RV(1)
        gt_3d = gt_remapped
        
        # Save as 3D NIfTI with same affine
        affine = img_nii.affine.copy()
        
        img_out = nib.Nifti1Image(img_3d, affine)
        gt_out  = nib.Nifti1Image(gt_3d, affine)
        
        fname_img = f"{code}_frame{frame_name}.nii.gz"
        fname_gt  = f"{code}_frame{frame_name}_gt.nii.gz"
        
        nib.save(img_out, os.path.join(dst_dir, fname_img))
        nib.save(gt_out, os.path.join(dst_dir, fname_gt))
        saved += 1

    return True, f"saved {saved} frames"

# ── Main ───────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("  M&M-AI → ACDC Format Converter")
    print("=" * 70)
    
    meta = read_metadata(MMM_CSV)
    print(f"  CSV metadata: {len(meta)} patients")
    
    # Process each split
    splits = {
        'Testing':    os.path.join(MMM_ROOT, 'Testing'),
        'Validation': os.path.join(MMM_ROOT, 'Validation'),
        'Training_Labeled': os.path.join(MMM_ROOT, 'Training', 'Labeled'),
    }
    
    vendor_info = {}  # code → vendor
    total_ok = 0
    total_fail = 0
    
    for split_name, split_src in splits.items():
        if not os.path.isdir(split_src):
            print(f"  SKIP {split_name}: not found")
            continue
        
        patient_dirs = sorted([
            d for d in os.listdir(split_src)
            if os.path.isdir(os.path.join(split_src, d))
        ])
        
        dst_split = os.path.join(DST_ROOT, split_name.lower())
        os.makedirs(dst_split, exist_ok=True)
        
        ok, fail = 0, 0
        for code in patient_dirs:
            src_dir = os.path.join(split_src, code)
            dst_dir = os.path.join(dst_split, code)
            
            if code not in meta:
                # No metadata — try to just use frame 0 and frame 1
                ed, es = 0, 1
                vendor = 'Unknown'
            else:
                ed = meta[code]['ED']
                es = meta[code]['ES']
                vendor = meta[code]['Vendor']
            
            vendor_info[code] = vendor
            success, msg = convert_patient(src_dir, code, ed, es, dst_dir)
            if success:
                ok += 1
            else:
                fail += 1
                print(f"    FAIL {code}: {msg}")
        
        total_ok += ok
        total_fail += fail
        print(f"  {split_name}: {ok} OK, {fail} FAIL (of {len(patient_dirs)})")
    
    # Save vendor mapping
    vendor_csv = os.path.join(DST_ROOT, 'vendor_info.csv')
    with open(vendor_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['code', 'vendor', 'centre', 'pathology'])
        for code in sorted(vendor_info.keys()):
            if code in meta:
                writer.writerow([
                    code, meta[code]['Vendor'],
                    meta[code]['Centre'], meta[code]['Pathology']
                ])
            else:
                writer.writerow([code, 'Unknown', '', ''])
    
    print(f"\n  Total: {total_ok} patients converted, {total_fail} failed")
    print(f"  Output: {DST_ROOT}")
    print(f"  Vendor CSV: {vendor_csv}")
    
    # Vendor summary
    from collections import Counter
    vc = Counter(vendor_info.values())
    print(f"\n  Vendor distribution:")
    for v, c in vc.most_common():
        print(f"    {v}: {c} patients")

if __name__ == '__main__':
    main()
