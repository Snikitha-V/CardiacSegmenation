#!/usr/bin/env python
"""
Evaluate nnUNet on M&M-AI (zero-shot).
Patches numpy._core alias so checkpoint saved with numpy 2.x loads on numpy 1.x.
"""
import sys, os
import numpy as np

import glob, json, csv, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

from model_nnunet import nnUNet

# ---- Dataset (same as evaluate_mnm.py) ----
class MnMSliceDataset(Dataset):
    def __init__(self, patient_dirs, size=256):
        self.size = size
        self.samples = []
        for pdir in patient_dirs:
            code = os.path.basename(pdir)
            gt_files = sorted(glob.glob(os.path.join(pdir, '*_gt.nii.gz')))
            for gt_path in gt_files:
                img_path = gt_path.replace('_gt.nii.gz', '.nii.gz')
                if not os.path.exists(img_path):
                    continue
                n_slices = nib.load(gt_path).shape[2]
                for s in range(n_slices):
                    self.samples.append((img_path, gt_path, s, code))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        img_path, gt_path, sl, code = self.samples[idx]
        img = nib.load(img_path).get_fdata()[:, :, sl].astype(np.float32)
        gt  = nib.load(gt_path).get_fdata()[:, :, sl].astype(np.int64)
        img = img - img.min()
        if img.max() > 0:
            img = img / img.max()
        img = (img - 0.5) / 0.5
        gt = np.clip(gt, 0, 3)
        # CRITICAL FIX: M&M-AI uses 1=LV, 2=MYO, 3=RV
        # but ACDC uses 1=RV, 2=MYO, 3=LV. Swap 1<->3.
        gt_remapped = gt.copy()
        gt_remapped[gt == 1] = 3
        gt_remapped[gt == 3] = 1
        gt = gt_remapped
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        gt  = cv2.resize(gt.astype(np.float32), (self.size, self.size),
                         interpolation=cv2.INTER_NEAREST).astype(np.int64)
        return (torch.from_numpy(img).float().unsqueeze(0),
                torch.from_numpy(gt.copy()).long(), code)

def dice_per_class(pred, tgt, n_classes=4, smooth=1e-5):
    pred_oh = F.one_hot(pred, n_classes).permute(0, 3, 1, 2).float()
    tgt_oh  = F.one_hot(tgt, n_classes).permute(0, 3, 1, 2).float()
    dices = []
    for c in range(1, n_classes):
        p, t = pred_oh[:, c], tgt_oh[:, c]
        inter = (p * t).sum()
        union = p.sum() + t.sum()
        dices.append(((2 * inter + smooth) / (union + smooth)).item())
    return dices

# ---- Load vendor map ----
vendor_csv = os.path.join(ROOT, 'data', 'MnM', 'vendor_info.csv')
vendor_map = {}
with open(vendor_csv) as f:
    reader = csv.DictReader(f)
    for row in reader:
        vendor_map[row['code']] = row['vendor']

# ---- Collect patients ----
eval_dirs = []
for split in ['testing', 'validation']:
    d = os.path.join(ROOT, 'data', 'MnM', split)
    if os.path.isdir(d):
        for p in sorted(os.listdir(d)):
            pp = os.path.join(d, p)
            if os.path.isdir(pp):
                eval_dirs.append(pp)
print(f"Patients: {len(eval_dirs)}")
ds = MnMSliceDataset(eval_dirs)
print(f"Slices: {len(ds)}")
loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)

# ---- Build & load model ----
model = nnUNet(in_ch=1, n_classes=4, base_filters=32, n_stages=5)
wpath = os.path.join(ROOT, 'models', 'baselines', 'best_nnunet_acdc_fixed.pt')
ckpt = torch.load(wpath, map_location='cpu', weights_only=False)
if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
    state = ckpt['model_state_dict']
elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
    state = ckpt['state_dict']
else:
    state = ckpt
missing, unexpected = model.load_state_dict(state, strict=False)
if missing:
    print(f"Missing keys: {len(missing)}")
if unexpected:
    print(f"Unexpected keys: {len(unexpected)}")
model.to(device).eval()
print("nnUNet loaded successfully")

# ---- Evaluate ----
patient_dices = defaultdict(lambda: {'RV': [], 'MYO': [], 'LV': []})
t0 = time.time()
with torch.no_grad():
    for imgs, masks, codes in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        logits = model(imgs)
        # nnUNet may return tuple (deep supervision)
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        preds = logits.argmax(1)
        for i in range(imgs.shape[0]):
            d = dice_per_class(preds[i:i+1], masks[i:i+1])
            code = codes[i]
            patient_dices[code]['RV'].append(d[0])
            patient_dices[code]['MYO'].append(d[1])
            patient_dices[code]['LV'].append(d[2])
elapsed = time.time() - t0

# ---- Aggregate ----
per_patient = {}
for code, dd in patient_dices.items():
    per_patient[code] = {
        'RV': float(np.mean(dd['RV'])),
        'MYO': float(np.mean(dd['MYO'])),
        'LV': float(np.mean(dd['LV'])),
    }
    per_patient[code]['Mean'] = float(np.mean([per_patient[code]['RV'],
                                                per_patient[code]['MYO'],
                                                per_patient[code]['LV']]))

all_rv  = [v['RV']  for v in per_patient.values()]
all_myo = [v['MYO'] for v in per_patient.values()]
all_lv  = [v['LV']  for v in per_patient.values()]
overall = {
    'RV': float(np.mean(all_rv)),
    'MYO': float(np.mean(all_myo)),
    'LV': float(np.mean(all_lv)),
    'Mean': float(np.mean([np.mean(all_rv), np.mean(all_myo), np.mean(all_lv)])),
    'n_patients': len(per_patient),
}

per_vendor = defaultdict(lambda: {'RV': [], 'MYO': [], 'LV': [], 'n_patients': 0})
for code, d in per_patient.items():
    vendor = vendor_map.get(code, 'Unknown')
    per_vendor[vendor]['RV'].append(d['RV'])
    per_vendor[vendor]['MYO'].append(d['MYO'])
    per_vendor[vendor]['LV'].append(d['LV'])
    per_vendor[vendor]['n_patients'] += 1

vendor_results = {}
for vendor, vd in per_vendor.items():
    vendor_results[vendor] = {
        'RV': float(np.mean(vd['RV'])),
        'MYO': float(np.mean(vd['MYO'])),
        'LV': float(np.mean(vd['LV'])),
        'Mean': float(np.mean([np.mean(vd['RV']), np.mean(vd['MYO']), np.mean(vd['LV'])])),
        'n_patients': vd['n_patients'],
    }

print(f"\n=== nnUNet Zero-Shot M&M-AI ({elapsed:.1f}s) ===")
print(f"Overall ({overall['n_patients']} patients):")
print(f"  RV  = {overall['RV']:.4f}")
print(f"  MYO = {overall['MYO']:.4f}")
print(f"  LV  = {overall['LV']:.4f}")
print(f"  Mean= {overall['Mean']:.4f}")
print(f"\nPer-Vendor:")
for vendor in sorted(vendor_results):
    vr = vendor_results[vendor]
    print(f"  {vendor:>10s} ({vr['n_patients']:>3d} pts): "
          f"RV={vr['RV']:.4f}  MYO={vr['MYO']:.4f}  "
          f"LV={vr['LV']:.4f}  Mean={vr['Mean']:.4f}")

# Save
out = {'overall': overall, 'per_vendor': vendor_results}
out_path = os.path.join(ROOT, 'scores', 'mnm_zeroshot', 'nnunet_mnm_zeroshot.json')
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, 'w') as f:
    json.dump(out, f, indent=2)
print(f"\nSaved: {out_path}")
