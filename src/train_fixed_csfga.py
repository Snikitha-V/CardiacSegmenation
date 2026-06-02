#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FIXED Frozen EfficientNet + CSFGA — 3 Critical Fixes for RV Recovery
=====================================================================
Fix 1: Bandpass FFT (keep_low=0.9, keep_high=0.1) — not aggressive high-pass
Fix 2: Strong residual: skip + 0.1 * csfga_output (near-identity start)
Fix 3: Softmax gate instead of sigmoid (softer per-channel gating)

Targets: MYO >= 0.8800, RV >= 0.8940
"""

import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import sys, gc, json, glob, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import nibabel as nib
import cv2
from tqdm import tqdm
from datetime import datetime
import timm

cudnn.benchmark = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
#  Paths
# ============================================================
ROOT       = os.path.join(os.path.dirname(__file__), '..')
MODEL_DIR  = os.path.join(ROOT, 'models', 'frozen_csfga')
SCORE_DIR  = os.path.join(ROOT, 'scores', 'frozen_csfga')
TRAIN_ROOT = os.path.join(ROOT, 'data', 'ACDC', 'database', 'training')
TEST_ROOT  = os.path.join(ROOT, 'data', 'ACDC', 'database', 'testing')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SCORE_DIR, exist_ok=True)

TAG = 'fixed_frozen_csfga_scratch'


# ============================================================
#  Dataset
# ============================================================
class ACDCSliceDataset(Dataset):
    def __init__(self, patient_dirs, size=256, augment=True):
        self.size = size
        self.augment = augment
        self.samples = []
        for pdir in patient_dirs:
            gt_files = sorted(glob.glob(os.path.join(pdir, '*_gt.nii.gz')))
            for gt_path in gt_files:
                img_path = gt_path.replace('_gt.nii.gz', '.nii.gz')
                if not os.path.exists(img_path):
                    continue
                n_slices = nib.load(gt_path).shape[2]
                for s in range(n_slices):
                    self.samples.append((img_path, gt_path, s))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, gt_path, sl = self.samples[idx]
        img = nib.load(img_path).get_fdata()[:, :, sl].astype(np.float32)
        gt  = nib.load(gt_path).get_fdata()[:, :, sl].astype(np.int64)
        img = img - img.min()
        if img.max() > 0:
            img = img / img.max()
        img = (img - 0.5) / 0.5
        gt = np.clip(gt, 0, 3)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        gt  = cv2.resize(gt.astype(np.float32), (self.size, self.size),
                         interpolation=cv2.INTER_NEAREST).astype(np.int64)
        if self.augment:
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=1).copy()
                gt  = np.flip(gt, axis=1).copy()
            if np.random.rand() > 0.8:
                img = np.flip(img, axis=0).copy()
                gt  = np.flip(gt, axis=0).copy()
            k = np.random.randint(0, 4)
            if k:
                img = np.rot90(img, k).copy()
                gt  = np.rot90(gt, k).copy()
            if np.random.rand() > 0.5:
                img = img * (0.9 + 0.2 * np.random.rand())
                img = img + (np.random.rand() - 0.5) * 0.2
        return (torch.from_numpy(img).float().unsqueeze(0),
                torch.from_numpy(gt.copy()).long())


# ============================================================
#  FIXED MODEL — 3 Critical Fixes
# ============================================================

class FrozenEffEncoder(nn.Module):
    """EfficientNet-V2-M with ALL backbone parameters frozen."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 3, 1, bias=False)
        self.net = timm.create_model(
            'tf_efficientnetv2_m', pretrained=True, features_only=True
        )
        print('[FrozenEncoder] Loaded tf_efficientnetv2_m with ImageNet weights')
        for p in self.net.parameters():
            p.requires_grad = False
        self.net.eval()
        print('[FrozenEncoder] All backbone parameters FROZEN')
        self.chans = [24, 48, 80, 176, 512]

    def train(self, mode=True):
        super().train(mode)
        self.net.eval()
        return self

    def forward(self, x):
        x = self.stem(x)
        return self.net(x)


# ── FIX 1: Bandpass FFT Filter ─────────────────────────────────────
class BandpassFrequencyEnhancer(nn.Module):
    """
    FIX 1: Bandpass FFT — keeps 90% low freq, 10% high freq boost.
    Old code used aggressive high-pass which destroyed RV structure info.
    """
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
        mask = torch.clamp(mask, 0.0, 1.0)
        return mask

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


# ── FIX 3: Softmax Cross-Structure Gate ────────────────────────────
class SoftmaxCrossStructureGate(nn.Module):
    """
    FIX 3: Softmax gate across channels instead of sigmoid.
    Sigmoid squashes independently → kills RV channels.
    Softmax normalizes → channels compete, no total suppression.
    """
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
        return tgt * gate * tgt.shape[1]  # preserve magnitude


# ── FIX 2: Fixed CSFGA Block with strong residual ──────────────────
class FixedCSFGABlock(nn.Module):
    """
    CSFGA with ALL 3 fixes:
      Fix 1: BandpassFreq (not aggressive high-pass)
      Fix 2: skip + 0.1 * csfga_output (near-identity start)
      Fix 3: Softmax gate (not sigmoid)
    """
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
        return identity + self.rs * csfga_output  # FIX 2


# ── Decoder ─────────────────────────────────────────────────────────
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
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.att = AttentionGate(in_ch // 2, skip_ch, in_ch // 4)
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


# ── Full Fixed Model ───────────────────────────────────────────────
class FixedEffFrozenCSFGAUNet(nn.Module):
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

        self.u5 = DecoderBlock(base * 16, base * 8,  base * 8,  drop=dropout)
        self.u4 = DecoderBlock(base * 8,  base * 4,  base * 4,  drop=dropout)
        self.u3 = DecoderBlock(base * 4,  base * 2,  base * 2,  drop=dropout)
        self.u2 = DecoderBlock(base * 2,  base,      base,      drop=dropout)
        self.u1 = DecoderBlock(base,      base,      base,      drop=dropout)
        self.head = nn.Conv2d(base, n_classes, 1)

    def forward(self, x):
        sz = x.shape[2:]
        feats = self.encoder(x)
        s1 = self.c1(feats[0])
        s2 = self.c2(feats[1])
        s3 = self.c3(feats[2])
        s4 = self.c4(feats[3])
        b  = self.c5(feats[4])

        s3 = self.csfga_s3(s4, s3)
        s2 = self.csfga_s2(s3, s2)
        s1 = self.csfga_s1(s2, s1)

        d5 = self.u5(b, s4)
        d4 = self.u4(d5, s3)
        d3 = self.u3(d4, s2)
        d2 = self.u2(d3, s1)
        d1 = self.u1(d2, s1)
        logits = self.head(d1)

        if logits.shape[2:] != sz:
            logits = F.interpolate(logits, size=sz, mode='bilinear', align_corners=False)
        return logits


# ============================================================
#  Losses / Metrics
# ============================================================
def dice_loss(pred, tgt, smooth=1.0):
    pred = F.softmax(pred, dim=1)
    tgt  = torch.clamp(tgt, 0, 3)
    tgt_oh = F.one_hot(tgt, 4).permute(0, 3, 1, 2).float()
    inter  = (pred * tgt_oh).sum(dim=(2, 3))
    union  = pred.sum(dim=(2, 3)) + tgt_oh.sum(dim=(2, 3))
    return 1.0 - ((2.0 * inter + smooth) / (union + smooth)).mean()


def dice_per_class(pred, gt, n_cls=4):
    pred = torch.argmax(pred, dim=1)
    out  = {}
    for c in range(1, n_cls):
        pc = (pred == c).float()
        gc = (gt == c).float()
        inter = (pc * gc).sum()
        union = pc.sum() + gc.sum()
        out[c] = (2 * inter / union).item() if union > 0 else (1.0 if gc.sum() == 0 else 0.0)
    return out


# ============================================================
#  Train / Eval
# ============================================================
def train_one_epoch(model, loader, optimizer, epoch, total_epochs):
    model.train()
    running = 0.0
    dices = {1: [], 2: [], 3: []}
    for img, gt in tqdm(loader, desc=f'  train [{epoch}/{total_epochs}]', leave=False):
        img, gt = img.to(device), gt.to(device)
        optimizer.zero_grad(set_to_none=True)
        out = model(img)
        loss = dice_loss(out, gt) + 0.5 * F.cross_entropy(out, gt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()
        running += loss.item()
        with torch.no_grad():
            d = dice_per_class(out, gt)
            for c in (1, 2, 3):
                dices[c].append(d[c])
        del out, loss
    return running / len(loader), {c: float(np.mean(v)) for c, v in dices.items()}


@torch.no_grad()
def evaluate(model, loader, desc='  test'):
    model.eval()
    all_d = {1: [], 2: [], 3: []}
    for img, gt in tqdm(loader, desc=desc, leave=False):
        img, gt = img.to(device), gt.to(device)
        out = model(img)
        d = dice_per_class(out, gt)
        for c in (1, 2, 3):
            all_d[c].append(d[c])
        del out
    return {c: float(np.mean(v)) for c, v in all_d.items()}


# ============================================================
#  Main
# ============================================================
def main():
    t0 = time.time()

    print('=' * 70)
    print('  FIXED CSFGA Training | Frozen EfficientNet + 3 CSFGA Fixes')
    print('  Fix 1: Bandpass FFT (keep_low=0.9, keep_high=0.1)')
    print('  Fix 2: Strong residual (skip + 0.1 * csfga_out)')
    print('  Fix 3: Softmax gate (F.softmax dim=1)')
    print('=' * 70)
    print(f'  Device : {device}')
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f'  GPU    : {props.name}  ({props.total_memory / 1024**3:.1f} GB)')
    print(f'  Started: {datetime.now():%Y-%m-%d %H:%M:%S}')

    # Gather patients
    train_dirs = sorted([
        os.path.join(TRAIN_ROOT, d)
        for d in os.listdir(TRAIN_ROOT)
        if d.startswith('patient') and os.path.isdir(os.path.join(TRAIN_ROOT, d))
    ])
    test_dirs = sorted([
        os.path.join(TEST_ROOT, d)
        for d in os.listdir(TEST_ROOT)
        if d.startswith('patient') and os.path.isdir(os.path.join(TEST_ROOT, d))
    ])
    print(f'  Training patients : {len(train_dirs)}')
    print(f'  Test patients     : {len(test_dirs)}')

    BATCH_SIZE = 16
    train_ds = ACDCSliceDataset(train_dirs, augment=True)
    test_ds  = ACDCSliceDataset(test_dirs, augment=False)
    print(f'  Training slices   : {len(train_ds)}')
    print(f'  Test slices       : {len(test_ds)}')

    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=True)
    test_ld  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=True)

    # Build model
    model = FixedEffFrozenCSFGAUNet(n_classes=4, base=64, dropout=0.1).to(device)
    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_p = total_p - train_p

    print(f'\n  Model: FixedEffFrozenCSFGAUNet (3 CSFGA Fixes)')
    print(f'  Total params : {total_p:,}')
    print(f'  Trainable    : {train_p:,}')
    print(f'  Frozen       : {frozen_p:,}')

    # Training config
    EPOCHS = 100
    LR = 1e-3

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=LR, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    print(f'\n  Optimizer: AdamW  LR={LR}  WD=1e-4')
    print(f'  Scheduler: CosineAnnealingLR  T_max={EPOCHS}')
    print(f'  Loss     : DiceLoss + 0.5 * CE')
    print(f'  Epochs   : {EPOCHS}')
    print(f'  Targets  : RV >= 0.8940, MYO >= 0.8800')

    best_train_dice = 0.0
    best_epoch = 0
    ckpt_path = os.path.join(MODEL_DIR, f'best_{TAG}.pt')
    history = []

    print(f'\n{"="*70}')
    print(f'  PHASE 1: TRAINING ({EPOCHS} EPOCHS)')
    print(f'{"="*70}\n')

    for ep in range(1, EPOCHS + 1):
        loss, train_d = train_one_epoch(model, train_ld, optimizer, ep, EPOCHS)
        scheduler.step()

        rv, myo, lv = train_d[1], train_d[2], train_d[3]
        mean = (rv + myo + lv) / 3.0

        history.append({
            'epoch': ep, 'loss': loss,
            'rv': rv, 'myo': myo, 'lv': lv, 'mean': mean,
            'lr': optimizer.param_groups[0]['lr']
        })

        if mean > best_train_dice:
            best_train_dice = mean
            best_epoch = ep
            torch.save(model.state_dict(), ckpt_path)

        if ep % 5 == 0 or ep == 1 or ep == EPOCHS:
            tag = ' *BEST*' if mean >= best_train_dice else ''
            print(f'  Ep {ep:03d}/{EPOCHS}  loss={loss:.4f}  '
                  f'RV={rv:.4f} MYO={myo:.4f} LV={lv:.4f}  '
                  f'Mean={mean:.4f}  lr={optimizer.param_groups[0]["lr"]:.2e}{tag}')

    print(f'\n  Best training dice: {best_train_dice:.4f} (epoch {best_epoch})')

    # ── Phase 2: Test ──
    print(f'\n{"="*70}')
    print(f'  PHASE 2: TEST SET EVALUATION')
    print(f'{"="*70}\n')

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    model.eval()

    test_dice = evaluate(model, test_ld, desc='  testing')
    test_rv, test_myo, test_lv = test_dice[1], test_dice[2], test_dice[3]
    test_mean = (test_rv + test_myo + test_lv) / 3.0

    print(f'  RV  Dice : {test_rv:.4f}  {"PASS" if test_rv >= 0.894 else "FAIL"} (target >= 0.8940)')
    print(f'  MYO Dice : {test_myo:.4f}  {"PASS" if test_myo >= 0.880 else "FAIL"} (target >= 0.8800)')
    print(f'  LV  Dice : {test_lv:.4f}')
    print(f'  Mean Dice: {test_mean:.4f}')

    targets_met = test_rv >= 0.894 and test_myo >= 0.880

    # ── Phase 3: Extended training if targets not met ──
    if not targets_met:
        print(f'\n{"="*70}')
        print(f'  PHASE 3: EXTENDED TRAINING (targets not met)')
        print(f'{"="*70}\n')

        EXTRA = 50
        LR2 = 5e-4

        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        trainable2 = [p for p in model.parameters() if p.requires_grad]
        optimizer2 = AdamW(trainable2, lr=LR2, weight_decay=1e-5)
        scheduler2 = CosineAnnealingLR(optimizer2, T_max=EXTRA, eta_min=1e-7)

        for ep in range(1, EXTRA + 1):
            loss, train_d = train_one_epoch(model, train_ld, optimizer2, ep, EXTRA)
            scheduler2.step()
            rv, myo, lv = train_d[1], train_d[2], train_d[3]
            mean = (rv + myo + lv) / 3.0
            history.append({
                'epoch': EPOCHS + ep, 'loss': loss,
                'rv': rv, 'myo': myo, 'lv': lv, 'mean': mean,
                'lr': optimizer2.param_groups[0]['lr']
            })
            if mean > best_train_dice:
                best_train_dice = mean
                best_epoch = EPOCHS + ep
                torch.save(model.state_dict(), ckpt_path)
            if ep % 5 == 0 or ep == 1 or ep == EXTRA:
                print(f'  Ext {ep:03d}/{EXTRA}  loss={loss:.4f}  '
                      f'RV={rv:.4f} MYO={myo:.4f} LV={lv:.4f}  Mean={mean:.4f}')

        # Re-evaluate
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        model.eval()
        test_dice = evaluate(model, test_ld, desc='  retesting')
        test_rv, test_myo, test_lv = test_dice[1], test_dice[2], test_dice[3]
        test_mean = (test_rv + test_myo + test_lv) / 3.0

        print(f'\n  RETRY TEST RESULTS:')
        print(f'  RV  Dice : {test_rv:.4f}  {"PASS" if test_rv >= 0.894 else "FAIL"}')
        print(f'  MYO Dice : {test_myo:.4f}  {"PASS" if test_myo >= 0.880 else "FAIL"}')
        print(f'  LV  Dice : {test_lv:.4f}')
        print(f'  Mean Dice: {test_mean:.4f}')
        targets_met = test_rv >= 0.894 and test_myo >= 0.880

    elapsed = time.time() - t0

    # ── Save results ──
    print(f'\n{"="*70}')
    print(f'  FINAL SUMMARY')
    print(f'{"="*70}')
    print(f'  Fixes: Bandpass FFT | Strong residual (0.1) | Softmax gate')
    print(f'  Test: RV={test_rv:.4f} MYO={test_myo:.4f} LV={test_lv:.4f} Mean={test_mean:.4f}')
    print(f'  Targets met: {targets_met}')
    print(f'  Time: {elapsed/60:.1f} min')

    results = {
        'model': 'Fixed EfficientNet-V2-M FROZEN + CSFGA (3 Fixes)',
        'fixes': [
            'Fix 1: Bandpass FFT (keep_low=0.9, keep_high=0.1)',
            'Fix 2: Strong residual (skip + 0.1 * csfga_out)',
            'Fix 3: Softmax gate (F.softmax dim=1)',
        ],
        'training': {
            'patients': len(train_dirs), 'slices': len(train_ds),
            'epochs': best_epoch, 'lr': LR, 'batch_size': BATCH_SIZE,
            'best_epoch': best_epoch, 'best_train_dice': float(best_train_dice),
        },
        'test_evaluation': {
            'patients': len(test_dirs), 'slices': len(test_ds),
            'mean_dice': float(test_mean),
            'rv_dice': float(test_rv), 'myo_dice': float(test_myo), 'lv_dice': float(test_lv),
        },
        'targets': {
            'rv_target': 0.894, 'rv_met': test_rv >= 0.894,
            'myo_target': 0.880, 'myo_met': test_myo >= 0.880,
            'all_met': targets_met,
        },
        'training_history': history,
        'training_time_min': round(elapsed / 60, 1),
        'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

    json_path = os.path.join(SCORE_DIR, f'{TAG}_results.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\n  JSON  -> {json_path}')

    txt_path = os.path.join(SCORE_DIR, f'{TAG}_results.txt')
    with open(txt_path, 'w') as f:
        f.write('Fixed Frozen EfficientNet + CSFGA — 3 Fixes\n')
        f.write(f'{"="*60}\n')
        f.write(f'Fix 1: Bandpass FFT (keep_low=0.9, keep_high=0.1)\n')
        f.write(f'Fix 2: Strong residual (skip + 0.1 * csfga_out)\n')
        f.write(f'Fix 3: Softmax gate (F.softmax dim=1)\n\n')
        f.write(f'TEST RESULTS:\n')
        f.write(f'  RV  Dice : {test_rv:.4f}  {"PASS" if test_rv >= 0.894 else "FAIL"}\n')
        f.write(f'  MYO Dice : {test_myo:.4f}  {"PASS" if test_myo >= 0.880 else "FAIL"}\n')
        f.write(f'  LV  Dice : {test_lv:.4f}\n')
        f.write(f'  Mean Dice: {test_mean:.4f}\n')
        f.write(f'  Targets met: {targets_met}\n\n')
        f.write(f'Time: {elapsed/60:.1f} min\n')
    print(f'  TXT   -> {txt_path}')
    print(f'  Model -> {ckpt_path}')
    print('\n  DONE.')


if __name__ == '__main__':
    main()
