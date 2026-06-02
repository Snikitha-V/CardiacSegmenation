#!/usr/bin/env python
"""
Emergency Debug: Why is M&M-AI zero-shot so bad?
Tests FixedEffFrozenCSFGAUNet on ACDC vs M&M-AI with identical preprocessing.

Checks:
  1. Label mapping (0=BG, 1=RV, 2=MYO, 3=LV) in both datasets
  2. Label distribution in GT vs predictions
  3. Intensity statistics (raw and normalized)
  4. Slice orientation / spatial resolution
  5. Per-class Dice on ACDC with SAME preprocessing pipeline
  6. Per-class Dice on M&M-AI
  7. Visual comparison (saves PNG overlays)
"""
import os, sys, glob, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import nibabel as nib
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}\n")

# ================================================================
# 1. LOAD MODEL (FixedEffFrozenCSFGAUNet)
# ================================================================
print("=" * 70)
print("  LOADING FixedEffFrozenCSFGAUNet")
print("=" * 70)

# We need to import the full model definition from run_efficientnetfix.py
# But it's a script, not a module. Let's just copy the minimal needed parts.
import timm

class FrozenEffEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 3, 1, bias=False)
        self.net = timm.create_model('tf_efficientnetv2_m', pretrained=True, features_only=True)
        for p in self.net.parameters():
            p.requires_grad = False
        self.net.eval()
        self.chans = [24, 48, 80, 176, 512]
    def train(self, mode=True):
        super().train(mode)
        self.net.eval()
        return self
    def forward(self, x):
        return self.net(self.stem(x))

class BandpassFrequencyEnhancer(nn.Module):
    def __init__(self, channels, keep_low=0.9, keep_high=0.1):
        super().__init__()
        self.keep_low, self.keep_high = keep_low, keep_high
        self.edge_strength = nn.Parameter(torch.tensor(0.05))
        self.refine = nn.Sequential(nn.Conv2d(channels*2, channels, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
    def _bandpass_mask(self, h, w, device):
        y = torch.arange(h, device=device, dtype=torch.float32).view(-1,1) - h/2
        x = torch.arange(w, device=device, dtype=torch.float32).view(1,-1) - w/2
        r = torch.sqrt(x**2 + y**2)
        r_max = torch.sqrt(torch.tensor(h**2+w**2, dtype=torch.float32, device=device)/4)
        mask = self.keep_low + (self.keep_high - self.keep_low) * r / (r_max+1e-8)
        return torch.clamp(mask, 0.0, 1.0)
    def forward(self, x):
        B,C,H,W = x.shape
        x_fft = torch.fft.rfft2(x)
        fft_h, fft_w = x_fft.shape[-2], x_fft.shape[-1]
        mask = self._bandpass_mask(fft_h, fft_w, x.device)
        filtered = torch.abs(x_fft) * mask.view(1,1,fft_h,fft_w)
        x_bp = filtered * torch.exp(1j * torch.angle(x_fft))
        edge = torch.fft.irfft2(x_bp, s=(H,W))
        blended = x + self.edge_strength.abs() * (edge - x)
        return self.refine(torch.cat([x, blended], dim=1))

class SoftmaxCrossStructureGate(nn.Module):
    def __init__(self, lv_ch, tgt_ch):
        super().__init__()
        self.lv_proj = nn.Sequential(nn.Conv2d(lv_ch, tgt_ch, 1, bias=False), nn.BatchNorm2d(tgt_ch))
        self.lv_gate = nn.Sequential(nn.Conv2d(tgt_ch, tgt_ch, 3, padding=1, bias=False),
                                      nn.BatchNorm2d(tgt_ch), nn.ReLU(inplace=True),
                                      nn.Conv2d(tgt_ch, tgt_ch, 1, bias=False))
    def forward(self, lv, tgt):
        if lv.shape[2:] != tgt.shape[2:]:
            lv = F.interpolate(lv, size=tgt.shape[2:], mode='bilinear', align_corners=False)
        return tgt * F.softmax(self.lv_gate(self.lv_proj(lv)), dim=1) * tgt.shape[1]

class FixedCSFGABlock(nn.Module):
    def __init__(self, lv_ch, tgt_ch, residual_scale=0.1):
        super().__init__()
        self.rs = residual_scale
        self.freq = BandpassFrequencyEnhancer(tgt_ch)
        self.cross = SoftmaxCrossStructureGate(lv_ch, tgt_ch)
        self.attn = nn.Sequential(nn.Conv2d(tgt_ch, tgt_ch, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(tgt_ch), nn.ReLU(inplace=True),
                                   nn.Conv2d(tgt_ch, tgt_ch, 1, bias=False), nn.Sigmoid())
    def forward(self, lv_skip, tgt_skip):
        identity = tgt_skip
        return identity + self.rs * (tgt_skip * self.attn(self.cross(lv_skip, self.freq(tgt_skip))))

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.Wg = nn.Sequential(nn.Conv2d(F_g, F_int, 1), nn.BatchNorm2d(F_int))
        self.Wx = nn.Sequential(nn.Conv2d(F_l, F_int, 1), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
    def forward(self, g, x):
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        return x * self.psi(torch.relu(self.Wg(g) + self.Wx(x)))

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, drop=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch//2, 2, stride=2)
        self.att = AttentionGate(in_ch//2, skip_ch, in_ch//4)
        layers = [nn.Conv2d(in_ch//2+skip_ch, out_ch, 3, padding=1, bias=False),
                  nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
        if drop > 0: layers.append(nn.Dropout2d(drop))
        layers += [nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                   nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
        self.conv = nn.Sequential(*layers)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, self.att(g=x, x=skip)], dim=1))

class FixedEffFrozenCSFGAUNet(nn.Module):
    def __init__(self, n_classes=4, base=64, dropout=0.1):
        super().__init__()
        self.encoder = FrozenEffEncoder()
        ch = self.encoder.chans
        self.c1 = nn.Conv2d(ch[0], base, 1)
        self.c2 = nn.Conv2d(ch[1], base*2, 1)
        self.c3 = nn.Conv2d(ch[2], base*4, 1)
        self.c4 = nn.Conv2d(ch[3], base*8, 1)
        self.c5 = nn.Conv2d(ch[4], base*16, 1)
        self.csfga_s3 = FixedCSFGABlock(base*8, base*4, 0.1)
        self.csfga_s2 = FixedCSFGABlock(base*4, base*2, 0.1)
        self.csfga_s1 = FixedCSFGABlock(base*2, base, 0.1)
        self.u5 = DecoderBlock(base*16, base*8, base*8, drop=dropout)
        self.u4 = DecoderBlock(base*8, base*4, base*4, drop=dropout)
        self.u3 = DecoderBlock(base*4, base*2, base*2, drop=dropout)
        self.u2 = DecoderBlock(base*2, base, base, drop=dropout)
        self.u1 = DecoderBlock(base, base, base, drop=dropout)
        self.head = nn.Conv2d(base, n_classes, 1)
    def forward(self, x):
        sz = x.shape[2:]
        feats = self.encoder(x)
        s1,s2,s3,s4,b = self.c1(feats[0]),self.c2(feats[1]),self.c3(feats[2]),self.c4(feats[3]),self.c5(feats[4])
        s3 = self.csfga_s3(s4, s3); s2 = self.csfga_s2(s3, s2); s1 = self.csfga_s1(s2, s1)
        d5 = self.u5(b, s4); d4 = self.u4(d5, s3); d3 = self.u3(d4, s2)
        d2 = self.u2(d3, s1); d1 = self.u1(d2, s1)
        logits = self.head(d1)
        if logits.shape[2:] != sz:
            logits = F.interpolate(logits, size=sz, mode='bilinear', align_corners=False)
        return logits

model = FixedEffFrozenCSFGAUNet(n_classes=4, base=64, dropout=0.1)
wpath = os.path.join(ROOT, 'models', 'frozen_csfga', 'best_fixed_frozen_csfga_scratch.pt')
ckpt = torch.load(wpath, map_location='cpu', weights_only=False)
state = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
model.load_state_dict(state, strict=False)
model.to(device).eval()
print("Model loaded OK\n")

# ================================================================
# 2. HELPER: preprocess a single slice (same as training)
# ================================================================
def preprocess_slice(img_2d, gt_2d, size=256):
    """Exact same preprocessing as ACDCSliceDataset.__getitem__"""
    img = img_2d.astype(np.float32)
    gt  = gt_2d.astype(np.int64)
    # Normalize to [-1, 1]
    img = img - img.min()
    if img.max() > 0:
        img = img / img.max()
    img = (img - 0.5) / 0.5   # now in [-1, 1]
    gt = np.clip(gt, 0, 3)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    gt  = cv2.resize(gt.astype(np.float32), (size, size),
                     interpolation=cv2.INTER_NEAREST).astype(np.int64)
    return img, gt

def dice_single_class(pred_mask, gt_mask, smooth=1e-5):
    inter = (pred_mask * gt_mask).sum()
    return float((2*inter + smooth) / (pred_mask.sum() + gt_mask.sum() + smooth))

# ================================================================
# 3. CHECK: ACDC ground truth labels
# ================================================================
print("=" * 70)
print("  CHECK 1: ACDC Label Distribution (raw GT values)")
print("=" * 70)
acdc_train = os.path.join(ROOT, 'data', 'ACDC', 'database', 'training')
acdc_test  = os.path.join(ROOT, 'data', 'ACDC', 'database', 'testing')

acdc_label_counts = Counter()
acdc_files_checked = 0
for base_dir in [acdc_test]:
    for pdir in sorted(os.listdir(base_dir))[:5]:  # first 5 patients
        ppath = os.path.join(base_dir, pdir)
        if not os.path.isdir(ppath): continue
        for gt_file in sorted(glob.glob(os.path.join(ppath, '*_gt.nii.gz'))):
            gt_data = nib.load(gt_file).get_fdata()
            unique = np.unique(gt_data.astype(int))
            for u in unique:
                acdc_label_counts[int(u)] += int((gt_data == u).sum())
            acdc_files_checked += 1
            if acdc_files_checked <= 3:
                print(f"  {os.path.basename(gt_file)}: shape={gt_data.shape}, "
                      f"unique={sorted(unique)}, dtype={gt_data.dtype}")

print(f"  ACDC label pixel counts: {dict(sorted(acdc_label_counts.items()))}")
total_acdc = sum(acdc_label_counts.values())
for lab in sorted(acdc_label_counts):
    print(f"    Label {lab}: {acdc_label_counts[lab]:>10d} ({100*acdc_label_counts[lab]/total_acdc:.1f}%)")

# ================================================================
# 4. CHECK: M&M-AI ground truth labels
# ================================================================
print(f"\n{'=' * 70}")
print("  CHECK 2: M&M-AI Label Distribution (raw GT values)")
print("=" * 70)
mnm_test = os.path.join(ROOT, 'data', 'MnM', 'testing')

mnm_label_counts = Counter()
mnm_files_checked = 0
mnm_spatial_info = []
for pdir in sorted(os.listdir(mnm_test))[:5]:
    ppath = os.path.join(mnm_test, pdir)
    if not os.path.isdir(ppath): continue
    for gt_file in sorted(glob.glob(os.path.join(ppath, '*_gt.nii.gz'))):
        gt_nii = nib.load(gt_file)
        gt_data = gt_nii.get_fdata()
        unique = np.unique(gt_data.astype(int))
        for u in unique:
            mnm_label_counts[int(u)] += int((gt_data == u).sum())
        mnm_files_checked += 1
        
        # Also check spatial info
        img_file = gt_file.replace('_gt.nii.gz', '.nii.gz')
        if os.path.exists(img_file):
            img_nii = nib.load(img_file)
            img_data = img_nii.get_fdata()
            mnm_spatial_info.append({
                'file': os.path.basename(gt_file),
                'gt_shape': gt_data.shape,
                'img_shape': img_data.shape,
                'pixdim': img_nii.header.get_zooms(),
                'gt_unique': sorted(unique),
                'img_min': float(img_data.min()),
                'img_max': float(img_data.max()),
                'img_mean': float(img_data.mean()),
            })
        if mnm_files_checked <= 4:
            print(f"  {os.path.basename(gt_file)}: shape={gt_data.shape}, "
                  f"unique={sorted(unique)}, dtype={gt_data.dtype}")

print(f"  M&M-AI label pixel counts: {dict(sorted(mnm_label_counts.items()))}")
total_mnm = sum(mnm_label_counts.values())
for lab in sorted(mnm_label_counts):
    print(f"    Label {lab}: {mnm_label_counts[lab]:>10d} ({100*mnm_label_counts[lab]/total_mnm:.1f}%)")

# ================================================================
# 5. CHECK: Spatial resolution / orientation comparison
# ================================================================
print(f"\n{'=' * 70}")
print("  CHECK 3: Spatial Resolution / Orientation")
print("=" * 70)

# ACDC
for pdir in sorted(os.listdir(acdc_test))[:2]:
    ppath = os.path.join(acdc_test, pdir)
    if not os.path.isdir(ppath): continue
    for img_file in sorted(glob.glob(os.path.join(ppath, '*_frame*.nii.gz')))[:1]:
        if '_gt' in img_file: continue
        nii = nib.load(img_file)
        print(f"  ACDC: {os.path.basename(img_file)}")
        print(f"    shape={nii.shape}, pixdim={nii.header.get_zooms()}")
        print(f"    affine diag={np.diag(nii.affine)[:3]}")
        d = nii.get_fdata()
        print(f"    intensity: min={d.min():.2f}, max={d.max():.2f}, mean={d.mean():.2f}")

# M&M-AI
for info in mnm_spatial_info[:2]:
    print(f"  M&M-AI: {info['file'].replace('_gt', '')}")
    print(f"    shape={info['img_shape']}, pixdim={info['pixdim']}")
    print(f"    intensity: min={info['img_min']:.2f}, max={info['img_max']:.2f}, mean={info['img_mean']:.2f}")

# ================================================================
# 6. CHECK: Intensity after preprocessing
# ================================================================
print(f"\n{'=' * 70}")
print("  CHECK 4: Intensity After Preprocessing ([-1,1] norm)")
print("=" * 70)

# Pick one ACDC slice
acdc_sample_found = False
for pdir in sorted(os.listdir(acdc_test))[:3]:
    ppath = os.path.join(acdc_test, pdir)
    if not os.path.isdir(ppath): continue
    for gt_file in sorted(glob.glob(os.path.join(ppath, '*_gt.nii.gz')))[:1]:
        img_file = gt_file.replace('_gt.nii.gz', '.nii.gz')
        if not os.path.exists(img_file): continue
        img_vol = nib.load(img_file).get_fdata()
        gt_vol  = nib.load(gt_file).get_fdata()
        mid_sl = img_vol.shape[2] // 2
        img_sl = img_vol[:,:,mid_sl]
        gt_sl  = gt_vol[:,:,mid_sl]
        img_pp, gt_pp = preprocess_slice(img_sl, gt_sl)
        print(f"  ACDC slice (patient {pdir}, sl {mid_sl}):")
        print(f"    Raw: shape={img_sl.shape}, min={img_sl.min():.2f}, max={img_sl.max():.2f}")
        print(f"    After preprocess: shape={img_pp.shape}, min={img_pp.min():.4f}, max={img_pp.max():.4f}")
        print(f"    GT unique (raw): {np.unique(gt_sl.astype(int))}")
        print(f"    GT unique (pp) : {np.unique(gt_pp)}")
        acdc_sample_found = True
        break
    if acdc_sample_found: break

# Pick one M&M-AI slice
mnm_sample_found = False
for pdir in sorted(os.listdir(mnm_test))[:3]:
    ppath = os.path.join(mnm_test, pdir)
    if not os.path.isdir(ppath): continue
    for gt_file in sorted(glob.glob(os.path.join(ppath, '*_gt.nii.gz')))[:1]:
        img_file = gt_file.replace('_gt.nii.gz', '.nii.gz')
        if not os.path.exists(img_file): continue
        img_vol = nib.load(img_file).get_fdata()
        gt_vol  = nib.load(gt_file).get_fdata()
        mid_sl = img_vol.shape[2] // 2
        img_sl = img_vol[:,:,mid_sl]
        gt_sl  = gt_vol[:,:,mid_sl]
        img_pp, gt_pp = preprocess_slice(img_sl, gt_sl)
        print(f"  M&M-AI slice (patient {pdir}, sl {mid_sl}):")
        print(f"    Raw: shape={img_sl.shape}, min={img_sl.min():.2f}, max={img_sl.max():.2f}")
        print(f"    After preprocess: shape={img_pp.shape}, min={img_pp.min():.4f}, max={img_pp.max():.4f}")
        print(f"    GT unique (raw): {np.unique(gt_sl.astype(int))}")
        print(f"    GT unique (pp) : {np.unique(gt_pp)}")
        mnm_sample_found = True
        break
    if mnm_sample_found: break

# ================================================================
# 7. CRITICAL TEST: Run model on ACDC with SAME preprocess pipeline
# ================================================================
print(f"\n{'=' * 70}")
print("  CHECK 5: Model on ACDC Test (same preprocessing as M&M eval)")
print("=" * 70)

@torch.no_grad()
def eval_dataset(model, base_dir, max_patients=10):
    """Evaluate on NIfTI patients using EXACT same preprocessing."""
    patient_dices = defaultdict(lambda: {'RV': [], 'MYO': [], 'LV': []})
    pred_label_counts = Counter()
    gt_label_counts = Counter()
    n_slices = 0
    
    patients = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    if max_patients:
        patients = patients[:max_patients]
    
    for pdir in patients:
        ppath = os.path.join(base_dir, pdir)
        for gt_file in sorted(glob.glob(os.path.join(ppath, '*_gt.nii.gz'))):
            img_file = gt_file.replace('_gt.nii.gz', '.nii.gz')
            if not os.path.exists(img_file): continue
            
            img_vol = nib.load(img_file).get_fdata()
            gt_vol  = nib.load(gt_file).get_fdata()
            
            for sl in range(img_vol.shape[2]):
                img_sl = img_vol[:,:,sl]
                gt_sl  = gt_vol[:,:,sl]
                
                img_pp, gt_pp = preprocess_slice(img_sl, gt_sl)
                
                # To tensor
                img_t = torch.from_numpy(img_pp).float().unsqueeze(0).unsqueeze(0).to(device)
                
                logits = model(img_t)
                pred = logits.argmax(1).squeeze().cpu().numpy()
                
                # Count labels
                for val in np.unique(pred):
                    pred_label_counts[int(val)] += int((pred == val).sum())
                for val in np.unique(gt_pp):
                    gt_label_counts[int(val)] += int((gt_pp == val).sum())
                
                # Per-class dice
                for cls, name in [(1, 'RV'), (2, 'MYO'), (3, 'LV')]:
                    p_mask = (pred == cls).astype(float)
                    g_mask = (gt_pp == cls).astype(float)
                    d = dice_single_class(p_mask, g_mask)
                    patient_dices[pdir][name].append(d)
                
                n_slices += 1
    
    # Average per patient
    results = {}
    for pdir, dd in patient_dices.items():
        results[pdir] = {k: np.mean(v) for k, v in dd.items()}
        results[pdir]['Mean'] = np.mean([results[pdir]['RV'], results[pdir]['MYO'], results[pdir]['LV']])
    
    overall = {
        'RV': np.mean([v['RV'] for v in results.values()]),
        'MYO': np.mean([v['MYO'] for v in results.values()]),
        'LV': np.mean([v['LV'] for v in results.values()]),
    }
    overall['Mean'] = np.mean([overall['RV'], overall['MYO'], overall['LV']])
    
    return overall, results, pred_label_counts, gt_label_counts, n_slices

# Test on ACDC
print("  Running on ACDC test (first 10 patients)...")
acdc_overall, acdc_per_patient, acdc_pred_labels, acdc_gt_labels, acdc_n = eval_dataset(
    model, acdc_test, max_patients=10
)
print(f"  ACDC ({acdc_n} slices, {len(acdc_per_patient)} patients):")
print(f"    RV  = {acdc_overall['RV']:.4f}")
print(f"    MYO = {acdc_overall['MYO']:.4f}")
print(f"    LV  = {acdc_overall['LV']:.4f}")
print(f"    Mean= {acdc_overall['Mean']:.4f}")
print(f"  ACDC GT label counts:   {dict(sorted(acdc_gt_labels.items()))}")
print(f"  ACDC Pred label counts: {dict(sorted(acdc_pred_labels.items()))}")

# Percentages
total_pred = sum(acdc_pred_labels.values())
total_gt = sum(acdc_gt_labels.values())
print(f"  ACDC GT  %: " + ", ".join(f"{k}={100*v/total_gt:.1f}%" for k,v in sorted(acdc_gt_labels.items())))
print(f"  ACDC Pred%: " + ", ".join(f"{k}={100*v/total_pred:.1f}%" for k,v in sorted(acdc_pred_labels.items())))

# ================================================================
# 8. Test on M&M-AI
# ================================================================
print(f"\n{'=' * 70}")
print("  CHECK 6: Model on M&M-AI Test (same preprocessing)")
print("=" * 70)

print("  Running on M&M-AI test (first 10 patients)...")
mnm_overall, mnm_per_patient, mnm_pred_labels, mnm_gt_labels, mnm_n = eval_dataset(
    model, mnm_test, max_patients=10
)
print(f"  M&M-AI ({mnm_n} slices, {len(mnm_per_patient)} patients):")
print(f"    RV  = {mnm_overall['RV']:.4f}")
print(f"    MYO = {mnm_overall['MYO']:.4f}")
print(f"    LV  = {mnm_overall['LV']:.4f}")
print(f"    Mean= {mnm_overall['Mean']:.4f}")
print(f"  M&M GT label counts:   {dict(sorted(mnm_gt_labels.items()))}")
print(f"  M&M Pred label counts: {dict(sorted(mnm_pred_labels.items()))}")

total_pred_m = sum(mnm_pred_labels.values())
total_gt_m = sum(mnm_gt_labels.values())
print(f"  M&M GT  %: " + ", ".join(f"{k}={100*v/total_gt_m:.1f}%" for k,v in sorted(mnm_gt_labels.items())))
print(f"  M&M Pred%: " + ", ".join(f"{k}={100*v/total_pred_m:.1f}%" for k,v in sorted(mnm_pred_labels.items())))

# ================================================================
# 9. VISUAL DEBUG: Save prediction overlays for comparison
# ================================================================
print(f"\n{'=' * 70}")
print("  CHECK 7: Visual Debug (saving PNGs)")
print("=" * 70)

debug_dir = os.path.join(ROOT, 'debug_mnm')
os.makedirs(debug_dir, exist_ok=True)

def save_debug_image(img_pp, gt_pp, pred, filename):
    """Save side-by-side: image | GT | Prediction with color coding."""
    # Denormalize image for display
    img_disp = ((img_pp + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    
    # Color map: BG=black, RV=red, MYO=green, LV=blue
    colors = {0: [0,0,0], 1: [255,0,0], 2: [0,255,0], 3: [0,0,255]}
    
    gt_rgb = np.zeros((*gt_pp.shape, 3), dtype=np.uint8)
    pred_rgb = np.zeros((*pred.shape, 3), dtype=np.uint8)
    for lab, col in colors.items():
        gt_rgb[gt_pp == lab] = col
        pred_rgb[pred == lab] = col
    
    img_rgb = cv2.cvtColor(img_disp, cv2.COLOR_GRAY2RGB)
    combined = np.concatenate([img_rgb, gt_rgb, pred_rgb], axis=1)
    
    # Add labels
    h = combined.shape[0]
    cv2.putText(combined, 'Image', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    cv2.putText(combined, 'GT', (266, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    cv2.putText(combined, 'Pred', (522, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    
    cv2.imwrite(filename, combined)

# Save a few ACDC debug images
print("  Saving ACDC debug images...")
n_saved = 0
for pdir in sorted(os.listdir(acdc_test))[:3]:
    ppath = os.path.join(acdc_test, pdir)
    if not os.path.isdir(ppath): continue
    for gt_file in sorted(glob.glob(os.path.join(ppath, '*_gt.nii.gz')))[:1]:
        img_file = gt_file.replace('_gt.nii.gz', '.nii.gz')
        if not os.path.exists(img_file): continue
        img_vol = nib.load(img_file).get_fdata()
        gt_vol  = nib.load(gt_file).get_fdata()
        mid = img_vol.shape[2] // 2
        img_pp, gt_pp = preprocess_slice(img_vol[:,:,mid], gt_vol[:,:,mid])
        with torch.no_grad():
            img_t = torch.from_numpy(img_pp).float().unsqueeze(0).unsqueeze(0).to(device)
            pred = model(img_t).argmax(1).squeeze().cpu().numpy()
        save_debug_image(img_pp, gt_pp, pred,
                        os.path.join(debug_dir, f'acdc_{pdir}_sl{mid}.png'))
        n_saved += 1
print(f"  Saved {n_saved} ACDC images")

# Save a few M&M-AI debug images
print("  Saving M&M-AI debug images...")
n_saved = 0
for pdir in sorted(os.listdir(mnm_test))[:5]:
    ppath = os.path.join(mnm_test, pdir)
    if not os.path.isdir(ppath): continue
    for gt_file in sorted(glob.glob(os.path.join(ppath, '*_gt.nii.gz')))[:1]:
        img_file = gt_file.replace('_gt.nii.gz', '.nii.gz')
        if not os.path.exists(img_file): continue
        img_vol = nib.load(img_file).get_fdata()
        gt_vol  = nib.load(gt_file).get_fdata()
        mid = img_vol.shape[2] // 2
        img_pp, gt_pp = preprocess_slice(img_vol[:,:,mid], gt_vol[:,:,mid])
        with torch.no_grad():
            img_t = torch.from_numpy(img_pp).float().unsqueeze(0).unsqueeze(0).to(device)
            pred = model(img_t).argmax(1).squeeze().cpu().numpy()
        save_debug_image(img_pp, gt_pp, pred,
                        os.path.join(debug_dir, f'mnm_{pdir}_sl{mid}.png'))
        # Also print per-class dice for this specific slice
        for cls, name in [(1,'RV'),(2,'MYO'),(3,'LV')]:
            d = dice_single_class((pred==cls).astype(float), (gt_pp==cls).astype(float))
            # nothing to print per-slice, handled in bulk above
        n_saved += 1
print(f"  Saved {n_saved} M&M-AI images")

# ================================================================
# 10. CROSS-CHECK: Test if label 1 and 3 are swapped
# ================================================================
print(f"\n{'=' * 70}")
print("  CHECK 8: Are labels swapped? Test swapping RV(1)<->LV(3)")
print("=" * 70)

# Re-evaluate M&M-AI with swapped labels in GT
print("  Testing with SWAPPED labels (1<->3) on M&M-AI (10 patients)...")
swap_patient_dices = defaultdict(lambda: {'RV': [], 'MYO': [], 'LV': []})
n_swap = 0
for pdir in sorted(os.listdir(mnm_test))[:10]:
    ppath = os.path.join(mnm_test, pdir)
    if not os.path.isdir(ppath): continue
    for gt_file in sorted(glob.glob(os.path.join(ppath, '*_gt.nii.gz'))):
        img_file = gt_file.replace('_gt.nii.gz', '.nii.gz')
        if not os.path.exists(img_file): continue
        img_vol = nib.load(img_file).get_fdata()
        gt_vol  = nib.load(gt_file).get_fdata()
        for sl in range(img_vol.shape[2]):
            img_pp, gt_pp = preprocess_slice(img_vol[:,:,sl], gt_vol[:,:,sl])
            # SWAP: 1->3, 3->1 in GT
            gt_swapped = gt_pp.copy()
            gt_swapped[gt_pp == 1] = 3
            gt_swapped[gt_pp == 3] = 1
            
            with torch.no_grad():
                img_t = torch.from_numpy(img_pp).float().unsqueeze(0).unsqueeze(0).to(device)
                pred = model(img_t).argmax(1).squeeze().cpu().numpy()
            
            for cls, name in [(1, 'RV'), (2, 'MYO'), (3, 'LV')]:
                p_mask = (pred == cls).astype(float)
                g_mask = (gt_swapped == cls).astype(float)
                d = dice_single_class(p_mask, g_mask)
                swap_patient_dices[pdir][name].append(d)
            n_swap += 1

swap_results = {}
for pdir, dd in swap_patient_dices.items():
    swap_results[pdir] = {k: np.mean(v) for k, v in dd.items()}

swap_overall = {
    'RV': np.mean([v['RV'] for v in swap_results.values()]),
    'MYO': np.mean([v['MYO'] for v in swap_results.values()]),
    'LV': np.mean([v['LV'] for v in swap_results.values()]),
}
swap_overall['Mean'] = np.mean([swap_overall['RV'], swap_overall['MYO'], swap_overall['LV']])

print(f"  SWAPPED labels (RV<->LV in GT):")
print(f"    RV  = {swap_overall['RV']:.4f}  (was {mnm_overall['RV']:.4f})")
print(f"    MYO = {swap_overall['MYO']:.4f}  (was {mnm_overall['MYO']:.4f})")
print(f"    LV  = {swap_overall['LV']:.4f}  (was {mnm_overall['LV']:.4f})")
print(f"    Mean= {swap_overall['Mean']:.4f}  (was {mnm_overall['Mean']:.4f})")

if swap_overall['Mean'] > mnm_overall['Mean'] + 0.05:
    print("  >>> LABELS ARE LIKELY SWAPPED! Swap improves by "
          f"{swap_overall['Mean'] - mnm_overall['Mean']:.4f}")
else:
    print("  >>> Labels are NOT swapped (swap makes it worse or same)")

# ================================================================
# 11. FINAL DIAGNOSIS SUMMARY
# ================================================================
print(f"\n{'=' * 70}")
print("  DIAGNOSIS SUMMARY")
print("=" * 70)
print(f"  ACDC  (10 pts): RV={acdc_overall['RV']:.4f}  MYO={acdc_overall['MYO']:.4f}  "
      f"LV={acdc_overall['LV']:.4f}  Mean={acdc_overall['Mean']:.4f}")
print(f"  M&M   (10 pts): RV={mnm_overall['RV']:.4f}  MYO={mnm_overall['MYO']:.4f}  "
      f"LV={mnm_overall['LV']:.4f}  Mean={mnm_overall['Mean']:.4f}")
print(f"  SWAP  (10 pts): RV={swap_overall['RV']:.4f}  MYO={swap_overall['MYO']:.4f}  "
      f"LV={swap_overall['LV']:.4f}  Mean={swap_overall['Mean']:.4f}")

acdc_works = acdc_overall['Mean'] > 0.85
if acdc_works:
    print(f"\n  [OK] ACDC still works (Mean={acdc_overall['Mean']:.4f}) -> preprocessing is correct")
    print(f"  [..] M&M-AI drop is a genuine domain shift issue, NOT a bug")
else:
    print(f"\n  [!!] ACDC ALSO BROKEN (Mean={acdc_overall['Mean']:.4f}) -> PREPROCESSING BUG!")

print(f"\n  Debug images saved to: {debug_dir}/")
print("  DONE")
