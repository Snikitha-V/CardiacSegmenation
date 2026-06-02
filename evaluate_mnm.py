#!/usr/bin/env python
"""
Zero-Shot Cross-Dataset Evaluation: ACDC-trained models → M&M-AI data

Evaluates ALL trained models on the M&M-AI dataset (converted to ACDC format)
with per-vendor stratification (Siemens, Philips, Canon, GE).

No fine-tuning — pure domain generalization.
"""

import os, sys, glob, json, csv, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
from datetime import datetime
import timm

# ============================================================
# 0. Device
# ============================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}  ({props.total_mem / 1024**3:.1f} GB)"
          if hasattr(props, 'total_mem') else
          f"GPU: {props.name}  ({props.total_memory / 1024**3:.1f} GB)")
else:
    print("No GPU -- using CPU")
print(f"Device: {device}\n")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))

# ============================================================
# 1. M&M-AI Dataset (ACDC-formatted NIfTI slices)
# ============================================================
class MnMSliceDataset(Dataset):
    """2D slice loader for M&M-AI data (converted to ACDC format)."""
    def __init__(self, patient_dirs, size=256):
        self.size = size
        self.samples = []       # (img_path, gt_path, slice_idx, patient_code)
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

        # Same preprocessing as ACDC training
        img = img - img.min()
        if img.max() > 0:
            img = img / img.max()
        img = (img - 0.5) / 0.5
        gt = np.clip(gt, 0, 3)

        # CRITICAL FIX: M&M-AI uses 1=LV, 2=MYO, 3=RV
        # but ACDC (our training data) uses 1=RV, 2=MYO, 3=LV
        # Swap labels 1 <-> 3 to match ACDC convention
        gt_remapped = gt.copy()
        gt_remapped[gt == 1] = 3   # M&M LV(1) -> ACDC LV(3)
        gt_remapped[gt == 3] = 1   # M&M RV(3) -> ACDC RV(1)
        gt = gt_remapped

        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        gt  = cv2.resize(gt.astype(np.float32), (self.size, self.size),
                         interpolation=cv2.INTER_NEAREST).astype(np.int64)

        return (torch.from_numpy(img).float().unsqueeze(0),
                torch.from_numpy(gt.copy()).long(),
                code)


# ============================================================
# 2. Metrics
# ============================================================
def dice_per_class(pred, tgt, n_classes=4, smooth=1e-5):
    """Returns dice for classes 1,2,3 (RV, MYO, LV)."""
    pred_oh = F.one_hot(pred, n_classes).permute(0, 3, 1, 2).float()
    tgt_oh  = F.one_hot(tgt, n_classes).permute(0, 3, 1, 2).float()
    dices = []
    for c in range(1, n_classes):
        p = pred_oh[:, c]
        t = tgt_oh[:, c]
        inter = (p * t).sum()
        union = p.sum() + t.sum()
        dices.append(((2 * inter + smooth) / (union + smooth)).item())
    return dices  # [RV, MYO, LV]


# ============================================================
# 3. Model Builders — import all architectures
# ============================================================

# ---- 3a. AttentionUNet (pure, 1-channel) ----
from model_attunet_pure import AttentionUNet

# ---- 3b. nnUNet (1-channel) ----
from model_nnunet import nnUNet

# ---- 3c. CSFGAUNetDay2 (1-channel, wavelet) ----
from model_csfga_day2 import CSFGAUNetDay2

# ---- 3d. EffUNet (3-channel, pretrained) ----
from model_eff_only import EffUNet

# ---- 3e. EffAttUNet (1-channel, has 1->3 stem) ----
from model_eff import EffAttUNet

# ---- 3f. EffCSFGAUNet (3-channel, pretrained) ----
from model_eff_csfga import EffCSFGAUNet

# ---- 3g. EffFrozenCSFGAUNet (1→3 stem, pretrained frozen) ----
from model_eff_frozen_csfga import EffFrozenCSFGAUNet


# ---- 3h. FixedEffFrozenCSFGAUNet — defined inline (from run_efficientnetfix.py) ----
class FrozenEffEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 3, 1, bias=False)
        self.net = timm.create_model(
            'tf_efficientnetv2_m', pretrained=True, features_only=True
        )
        for p in self.net.parameters():
            p.requires_grad = False
        self.net.eval()
        self.chans = [24, 48, 80, 176, 512]

    def train(self, mode=True):
        super().train(mode)
        self.net.eval()
        return self

    def forward(self, x):
        x = self.stem(x)
        return self.net(x)


class BandpassFrequencyEnhancer(nn.Module):
    def __init__(self, channels, keep_low=0.9, keep_high=0.1):
        super().__init__()
        self.keep_low = keep_low
        self.keep_high = keep_high
        self.edge_strength = nn.Parameter(torch.tensor(0.05))
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def _bandpass_mask(self, h, w, device):
        y = torch.arange(h, device=device, dtype=torch.float32).view(-1, 1) - h / 2
        x = torch.arange(w, device=device, dtype=torch.float32).view(1, -1) - w / 2
        r = torch.sqrt(x**2 + y**2)
        r_max = torch.sqrt(torch.tensor(h**2 + w**2, dtype=torch.float32, device=device) / 4)
        r_norm = r / (r_max + 1e-8)
        mask = self.keep_low + (self.keep_high - self.keep_low) * r_norm
        return torch.clamp(mask, 0.0, 1.0)

    def forward(self, x):
        B, C, H, W = x.shape
        x_fft = torch.fft.rfft2(x)
        x_mag = torch.abs(x_fft)
        x_phase = torch.angle(x_fft)
        fft_h, fft_w = x_fft.shape[-2], x_fft.shape[-1]
        mask = self._bandpass_mask(fft_h, fft_w, x.device)
        filtered_mag = x_mag * mask.view(1, 1, fft_h, fft_w)
        x_fft_bp = filtered_mag * torch.exp(1j * x_phase)
        edge_map = torch.fft.irfft2(x_fft_bp, s=(H, W))
        blended = x + self.edge_strength.abs() * (edge_map - x)
        return self.refine(torch.cat([x, blended], dim=1))


class SoftmaxCrossStructureGate(nn.Module):
    def __init__(self, lv_ch, tgt_ch):
        super().__init__()
        self.lv_proj = nn.Sequential(
            nn.Conv2d(lv_ch, tgt_ch, 1, bias=False),
            nn.BatchNorm2d(tgt_ch)
        )
        self.lv_gate = nn.Sequential(
            nn.Conv2d(tgt_ch, tgt_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(tgt_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(tgt_ch, tgt_ch, 1, bias=False),
        )

    def forward(self, lv, tgt):
        if lv.shape[2:] != tgt.shape[2:]:
            lv = F.interpolate(lv, size=tgt.shape[2:], mode='bilinear', align_corners=False)
        lv_feat = self.lv_proj(lv)
        gate = F.softmax(self.lv_gate(lv_feat), dim=1)
        return tgt * gate * tgt.shape[1]


class FixedCSFGABlock(nn.Module):
    def __init__(self, lv_ch, tgt_ch, residual_scale=0.1):
        super().__init__()
        self.rs = residual_scale
        self.freq = BandpassFrequencyEnhancer(tgt_ch, keep_low=0.9, keep_high=0.1)
        self.cross = SoftmaxCrossStructureGate(lv_ch, tgt_ch)
        self.attn = nn.Sequential(
            nn.Conv2d(tgt_ch, tgt_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(tgt_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(tgt_ch, tgt_ch, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, lv_skip, tgt_skip):
        identity = tgt_skip
        edge = self.freq(tgt_skip)
        gated = self.cross(lv_skip, edge)
        att = self.attn(gated)
        csfga_output = tgt_skip * att
        return identity + self.rs * csfga_output


class _AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.Wg = nn.Sequential(nn.Conv2d(F_g, F_int, 1), nn.BatchNorm2d(F_int))
        self.Wx = nn.Sequential(nn.Conv2d(F_l, F_int, 1), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        return x * self.psi(torch.relu(self.Wg(g) + self.Wx(x)))


class _DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, drop=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.att = _AttentionGate(in_ch // 2, skip_ch, in_ch // 4)
        layers = [
            nn.Conv2d(in_ch // 2 + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        ]
        if drop > 0:
            layers.append(nn.Dropout2d(drop))
        layers += [
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        skip = self.att(g=x, x=skip)
        return self.conv(torch.cat([x, skip], dim=1))


class FixedEffFrozenCSFGAUNet(nn.Module):
    """EfficientNet-V2-M (FROZEN) + Fixed CSFGA + Attention Decoder - 3 fixes."""
    def __init__(self, n_classes=4, base=64, dropout=0.1):
        super().__init__()
        self.encoder = FrozenEffEncoder()
        ch = self.encoder.chans
        self.c1 = nn.Conv2d(ch[0], base, 1)
        self.c2 = nn.Conv2d(ch[1], base * 2, 1)
        self.c3 = nn.Conv2d(ch[2], base * 4, 1)
        self.c4 = nn.Conv2d(ch[3], base * 8, 1)
        self.c5 = nn.Conv2d(ch[4], base * 16, 1)
        self.csfga_s3 = FixedCSFGABlock(base * 8, base * 4, residual_scale=0.1)
        self.csfga_s2 = FixedCSFGABlock(base * 4, base * 2, residual_scale=0.1)
        self.csfga_s1 = FixedCSFGABlock(base * 2, base,     residual_scale=0.1)
        self.u5 = _DecoderBlock(base * 16, base * 8,  base * 8,  drop=dropout)
        self.u4 = _DecoderBlock(base * 8,  base * 4,  base * 4,  drop=dropout)
        self.u3 = _DecoderBlock(base * 4,  base * 2,  base * 2,  drop=dropout)
        self.u2 = _DecoderBlock(base * 2,  base,      base,      drop=dropout)
        self.u1 = _DecoderBlock(base,      base,      base,      drop=dropout)
        self.head = nn.Conv2d(base, n_classes, 1)

    def forward(self, x):
        sz = x.shape[2:]
        feats = self.encoder(x)
        s1 = self.c1(feats[0]); s2 = self.c2(feats[1])
        s3 = self.c3(feats[2]); s4 = self.c4(feats[3]); b = self.c5(feats[4])
        s3 = self.csfga_s3(s4, s3)
        s2 = self.csfga_s2(s3, s2)
        s1 = self.csfga_s1(s2, s1)
        d5 = self.u5(b, s4); d4 = self.u4(d5, s3)
        d3 = self.u3(d4, s2); d2 = self.u2(d3, s1); d1 = self.u1(d2, s1)
        logits = self.head(d1)
        if logits.shape[2:] != sz:
            logits = F.interpolate(logits, size=sz, mode='bilinear', align_corners=False)
        return logits


# ============================================================
# 4. Model Registry — all models + weight paths
# ============================================================
MODELS = {
    # --- Baselines (1-channel input) ---
    "AttentionUNet": {
        "build": lambda: AttentionUNet(in_channels=1, n_classes=4, base=64, dropout=0.1),
        "weights": os.path.join(ROOT, "models", "baselines", "best_attunet_pure_acdc.pt"),
        "in_ch": 1,
    },
    "nnUNet": {
        "build": lambda: nnUNet(in_ch=1, n_classes=4, base_filters=32, n_stages=5),
        "weights": os.path.join(ROOT, "models", "baselines", "best_nnunet_acdc.pt"),
        "in_ch": 1,
    },
    "CSFGAUNetDay2": {
        "build": lambda: CSFGAUNetDay2(in_channels=1, n_classes=4, base=64, init_scale=0.01),
        "weights": os.path.join(ROOT, "models", "baselines", "best_csfga_day2.pt"),
        "in_ch": 1,
    },
    # --- EfficientNet-based (3-channel, model handles 1→3 internally) ---
    "EffUNet": {
        "build": lambda: EffUNet(n_classes=4, pretrained=False, in_channels=1),
        "weights": os.path.join(ROOT, "models", "efficientnet", "best_eff_only_acdc.pt"),
        "in_ch": 1,  # has Conv2d(1,3,1) stem when in_channels=1
    },
    "EffAttUNet (scratch)": {
        "build": lambda: EffAttUNet(n_classes=4, pretrained=False),
        "weights": os.path.join(ROOT, "models", "efficientnet", "best_eff_attn_scratch.pt"),
        "in_ch": 1,  # hardcoded Conv2d(1,3,1) stem
    },
    "EffCSFGAUNet (pretrained)": {
        "build": lambda: EffCSFGAUNet(n_classes=4, pretrained=False, use_csfga=True),
        "weights": os.path.join(ROOT, "models", "efficientnet", "best_eff_csfga_pretrained.pt"),
        "in_ch": 1,  # hardcoded Conv2d(1,3,1) stem in model_eff_csfga
    },
    "EffCSFGAUNet (scratch)": {
        "build": lambda: EffCSFGAUNet(n_classes=4, pretrained=False, use_csfga=True),
        "weights": os.path.join(ROOT, "models", "efficientnet", "best_eff_csfga_scratch.pt"),
        "in_ch": 1,  # hardcoded Conv2d(1,3,1) stem
    },
    # --- Frozen EfficientNet models (1→3 stem inside model) ---
    "EffFrozenCSFGAUNet": {
        "build": lambda: EffFrozenCSFGAUNet(n_classes=4, base=64, dropout=0.1),
        "weights": os.path.join(ROOT, "models", "frozen_csfga", "best_eff_frozen_csfga.pt"),
        "in_ch": 1,  # has internal stem
    },
    "FixedEffFrozenCSFGAUNet": {
        "build": lambda: FixedEffFrozenCSFGAUNet(n_classes=4, base=64, dropout=0.1),
        "weights": os.path.join(ROOT, "models", "frozen_csfga", "best_fixed_frozen_csfga_scratch.pt"),
        "in_ch": 1,
    },
}


# ============================================================
# 5. Load vendor info
# ============================================================
def load_vendor_map(csv_path):
    """code → vendor string"""
    vmap = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            vmap[row['code']] = row['vendor']
    return vmap


# ============================================================
# 6. Evaluation Loop
# ============================================================
@torch.no_grad()
def evaluate_model(model, dataloader, vendor_map, in_ch, device):
    """
    Returns:
        overall: {'RV': float, 'MYO': float, 'LV': float, 'Mean': float}
        per_vendor: {vendor: {'RV': float, 'MYO': float, 'LV': float, 'Mean': float, 'n_slices': int}}
        per_patient: {code: {'RV': float, 'MYO': float, 'LV': float}}
    """
    model.eval()
    model.to(device)

    # Accumulate per-patient dices (then average across patients)
    patient_dices = defaultdict(lambda: {'RV': [], 'MYO': [], 'LV': []})

    for imgs, masks, codes in dataloader:
        imgs, masks = imgs.to(device), masks.to(device)

        # Handle channel expansion for 3-channel models
        if in_ch == 3 and imgs.shape[1] == 1:
            imgs = imgs.repeat(1, 3, 1, 1)

        logits = model(imgs)
        preds = logits.argmax(1)
        
        # Per-sample dice
        for i in range(imgs.shape[0]):
            d = dice_per_class(preds[i:i+1], masks[i:i+1])
            code = codes[i]
            patient_dices[code]['RV'].append(d[0])
            patient_dices[code]['MYO'].append(d[1])
            patient_dices[code]['LV'].append(d[2])

    # Average per patient
    per_patient = {}
    for code, dd in patient_dices.items():
        per_patient[code] = {
            'RV':  np.mean(dd['RV']),
            'MYO': np.mean(dd['MYO']),
            'LV':  np.mean(dd['LV']),
        }
        per_patient[code]['Mean'] = np.mean([per_patient[code]['RV'],
                                              per_patient[code]['MYO'],
                                              per_patient[code]['LV']])

    # Overall (mean of patient means)
    all_rv  = [v['RV']  for v in per_patient.values()]
    all_myo = [v['MYO'] for v in per_patient.values()]
    all_lv  = [v['LV']  for v in per_patient.values()]
    overall = {
        'RV':  np.mean(all_rv),
        'MYO': np.mean(all_myo),
        'LV':  np.mean(all_lv),
        'Mean': np.mean([np.mean(all_rv), np.mean(all_myo), np.mean(all_lv)]),
        'n_patients': len(per_patient),
    }

    # Per vendor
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
            'RV':  np.mean(vd['RV']),
            'MYO': np.mean(vd['MYO']),
            'LV':  np.mean(vd['LV']),
            'Mean': np.mean([np.mean(vd['RV']), np.mean(vd['MYO']), np.mean(vd['LV'])]),
            'n_patients': vd['n_patients'],
        }

    return overall, vendor_results, per_patient


# ============================================================
# 7. Main
# ============================================================
def main():
    print("=" * 70)
    print("  ZERO-SHOT M&M-AI EVALUATION  -- ACDC-trained -> M&M-AI test")
    print("=" * 70)

    # Paths
    mnm_root = os.path.join(ROOT, 'data', 'MnM')
    test_dir = os.path.join(mnm_root, 'testing')
    val_dir  = os.path.join(mnm_root, 'validation')
    vendor_csv = os.path.join(mnm_root, 'vendor_info.csv')
    out_dir = os.path.join(ROOT, 'scores', 'mnm_zeroshot')
    os.makedirs(out_dir, exist_ok=True)

    vendor_map = load_vendor_map(vendor_csv)
    print(f"Vendor map loaded: {len(vendor_map)} patients")

    # Collect test + validation patients for evaluation
    eval_dirs = []
    for split_dir in [test_dir, val_dir]:
        if os.path.isdir(split_dir):
            for d in sorted(os.listdir(split_dir)):
                p = os.path.join(split_dir, d)
                if os.path.isdir(p):
                    eval_dirs.append(p)
    print(f"Total evaluation patients: {len(eval_dirs)}")

    # Build dataset + loader
    ds = MnMSliceDataset(eval_dirs, size=256)
    print(f"Total evaluation slices: {len(ds)}")
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0,
                        pin_memory=True, drop_last=False)

    # Results accumulator — CACHE DISABLED (label fix applied)
    prev_json = os.path.join(out_dir, 'mnm_zeroshot_20260219_121601.json')
    all_results = {}
    already_done = set()
    # Cache disabled: all models must re-run with corrected label mapping (1<->3)
    print("  [INFO] Cache disabled -- re-evaluating all models with corrected M&M-AI labels")
    print()

    for model_name, cfg in MODELS.items():
        if model_name in already_done:
            continue
        wpath = cfg['weights']
        if not os.path.exists(wpath):
            print(f"\n[SKIP] {model_name} -- weights not found: {wpath}")
            continue

        print(f"\n{'='*60}")
        print(f"  Evaluating: {model_name}")
        print(f"  Weights   : {os.path.basename(wpath)}")
        print(f"{'='*60}")

        try:
            # Build model
            model = cfg['build']()
            
            # Load weights (weights_only=False for legacy numpy-based checkpoints)
            ckpt = torch.load(wpath, map_location='cpu', weights_only=False)
            if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
                state = ckpt['model_state_dict']
            elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
                state = ckpt['state_dict']
            else:
                state = ckpt

            # Try loading, handle mismatches gracefully
            missing, unexpected = model.load_state_dict(state, strict=False)
            if missing:
                print(f"  [!] Missing keys: {len(missing)}")
                for k in missing[:5]:
                    print(f"     {k}")
            if unexpected:
                print(f"  [!] Unexpected keys: {len(unexpected)}")
                for k in unexpected[:5]:
                    print(f"     {k}")

            model.to(device)
            model.eval()

            # Run evaluation
            t0 = time.time()
            overall, vendor_results, per_patient = evaluate_model(
                model, loader, vendor_map, cfg['in_ch'], device
            )
            elapsed = time.time() - t0

            print(f"\n  Overall ({overall['n_patients']} patients, {elapsed:.1f}s):")
            print(f"    RV  = {overall['RV']:.4f}")
            print(f"    MYO = {overall['MYO']:.4f}")
            print(f"    LV  = {overall['LV']:.4f}")
            print(f"    Mean= {overall['Mean']:.4f}")

            print(f"\n  Per-Vendor breakdown:")
            for vendor in sorted(vendor_results.keys()):
                vr = vendor_results[vendor]
                print(f"    {vendor:>10s} ({vr['n_patients']:>3d} pts): "
                      f"RV={vr['RV']:.4f}  MYO={vr['MYO']:.4f}  "
                      f"LV={vr['LV']:.4f}  Mean={vr['Mean']:.4f}")

            all_results[model_name] = {
                'overall': overall,
                'per_vendor': vendor_results,
                'elapsed_s': elapsed,
            }

            # Free GPU memory
            del model
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  [X] ERROR: {e}")
            import traceback
            traceback.print_exc()
            all_results[model_name] = {'error': str(e)}
            torch.cuda.empty_cache()

    # ============================================================
    # 8. Save results
    # ============================================================
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # JSON (detailed)
    json_path = os.path.join(out_dir, f'mnm_zeroshot_{timestamp}.json')
    # Convert numpy to float for JSON serialization
    def to_serializable(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, dict):
            return {k: to_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_serializable(v) for v in obj]
        return obj

    with open(json_path, 'w') as f:
        json.dump(to_serializable(all_results), f, indent=2)
    print(f"\nDetailed results saved: {json_path}")

    # CSV summary
    csv_path = os.path.join(out_dir, f'mnm_zeroshot_{timestamp}.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        vendors = ['Siemens', 'Philips', 'Canon', 'GE']
        header = ['Model', 'Overall_RV', 'Overall_MYO', 'Overall_LV', 'Overall_Mean']
        for v in vendors:
            header += [f'{v}_RV', f'{v}_MYO', f'{v}_LV', f'{v}_Mean', f'{v}_N']
        writer.writerow(header)

        for model_name, res in all_results.items():
            if 'error' in res:
                writer.writerow([model_name, 'ERROR'] + [''] * (len(header) - 2))
                continue
            o = res['overall']
            row = [model_name, f"{o['RV']:.4f}", f"{o['MYO']:.4f}",
                   f"{o['LV']:.4f}", f"{o['Mean']:.4f}"]
            for v in vendors:
                if v in res['per_vendor']:
                    vr = res['per_vendor'][v]
                    row += [f"{vr['RV']:.4f}", f"{vr['MYO']:.4f}",
                            f"{vr['LV']:.4f}", f"{vr['Mean']:.4f}",
                            str(vr['n_patients'])]
                else:
                    row += ['N/A'] * 5
            writer.writerow(row)
    print(f"CSV summary saved: {csv_path}")

    # ============================================================
    # 9. Print final summary table
    # ============================================================
    print(f"\n{'='*90}")
    print(f"  FINAL ZERO-SHOT CROSS-DATASET RESULTS  -- ACDC -> M&M-AI")
    print(f"{'='*90}")
    print(f"{'Model':<35s} {'RV':>7s} {'MYO':>7s} {'LV':>7s} {'Mean':>7s}")
    print(f"{'-'*90}")

    ranked = sorted(
        [(n, r) for n, r in all_results.items() if 'error' not in r],
        key=lambda x: x[1]['overall']['Mean'], reverse=True
    )
    for name, res in ranked:
        o = res['overall']
        print(f"{name:<35s} {o['RV']:>7.4f} {o['MYO']:>7.4f} {o['LV']:>7.4f} {o['Mean']:>7.4f}")

    print(f"\n{'='*90}")
    print(f"  VENDOR BREAKDOWN  -- Best model: {ranked[0][0] if ranked else 'N/A'}")
    print(f"{'='*90}")
    if ranked:
        best_name, best_res = ranked[0]
        for vendor in sorted(best_res['per_vendor'].keys()):
            vr = best_res['per_vendor'][vendor]
            print(f"  {vendor:>10s} ({vr['n_patients']:>3d} pts): "
                  f"RV={vr['RV']:.4f}  MYO={vr['MYO']:.4f}  "
                  f"LV={vr['LV']:.4f}  Mean={vr['Mean']:.4f}")

    print(f"\nDone! Results in: {out_dir}")


if __name__ == '__main__':
    main()
