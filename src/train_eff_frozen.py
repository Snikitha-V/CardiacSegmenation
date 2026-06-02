#!/usr/bin/env python3
"""
Train EfficientNet-V2-M with FROZEN pretrained ImageNet encoder on ACDC.
Only the decoder is trained. 100 epochs. Uses ACDC training/testing splits.
Saves model + scores.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import glob
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import cv2
import json
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ============================================================
# Dataset
# ============================================================
class ACDCSliceDataset(Dataset):
    """Load 2-D slices from ACDC NIfTI volumes."""

    def __init__(self, patient_dirs, size=256, augment=True):
        self.size = size
        self.augment = augment
        self.samples = []

        for pdir in patient_dirs:
            for gt_path in sorted(glob.glob(os.path.join(pdir, '*_gt.nii.gz'))):
                img_path = gt_path.replace('_gt.nii.gz', '.nii.gz')
                if not os.path.exists(img_path):
                    continue
                n_slices = nib.load(gt_path).shape[2]
                for s in range(n_slices):
                    self.samples.append((img_path, gt_path, s))

        print(f'  -> {len(self.samples)} slices from {len(patient_dirs)} patients')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, gt_path, s = self.samples[idx]
        img = nib.load(img_path).get_fdata()[:, :, s].astype(np.float32)
        gt  = nib.load(gt_path).get_fdata()[:, :, s].astype(np.int64)

        # normalise to [-1, 1]
        img -= img.min()
        if img.max() > 0:
            img /= img.max()
        img = (img - 0.5) / 0.5

        gt = np.clip(gt, 0, 3)

        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        gt  = cv2.resize(gt.astype(np.float32), (self.size, self.size),
                         interpolation=cv2.INTER_NEAREST).astype(np.int64)

        if self.augment:
            if np.random.rand() > 0.5:
                img = np.flip(img, 1).copy(); gt = np.flip(gt, 1).copy()
            if np.random.rand() > 0.8:
                img = np.flip(img, 0).copy(); gt = np.flip(gt, 0).copy()
            k = np.random.randint(0, 4)
            if k:
                img = np.rot90(img, k).copy(); gt = np.rot90(gt, k).copy()
            if np.random.rand() > 0.5:
                img = img * (0.9 + 0.2 * np.random.rand())
                img = img + (np.random.rand() - 0.5) * 0.2

        return (torch.from_numpy(img).float().unsqueeze(0),
                torch.from_numpy(gt).long())


# ============================================================
# Losses / metrics
# ============================================================
def dice_loss(pred, tgt, smooth=1.0):
    pred_soft = F.softmax(pred, dim=1)
    tgt_oh = F.one_hot(torch.clamp(tgt, 0, 3), 4).permute(0, 3, 1, 2).float()
    inter = (pred_soft * tgt_oh).sum(dim=(2, 3))
    union = pred_soft.sum(dim=(2, 3)) + tgt_oh.sum(dim=(2, 3))
    return 1.0 - ((2.0 * inter + smooth) / (union + smooth)).mean()


def dice_per_class(pred, gt, n_cls=4):
    pred_lbl = torch.argmax(pred, 1)
    scores = {}
    for c in range(1, n_cls):
        pc = (pred_lbl == c).float()
        gc = (gt == c).float()
        inter = (pc * gc).sum()
        denom = pc.sum() + gc.sum()
        scores[c] = (2 * inter / denom).item() if denom > 0 else (1.0 if gc.sum() == 0 else 0.0)
    return scores


@torch.no_grad()
def evaluate(model, loader, desc='Eval'):
    model.eval()
    all_d = {1: [], 2: [], 3: []}
    for img, gt in tqdm(loader, desc=desc, leave=False):
        img, gt = img.to(device), gt.to(device)
        out = model(img)
        d = dice_per_class(out, gt)
        for c in (1, 2, 3):
            all_d[c].append(d[c])
    return {c: float(np.mean(v)) for c, v in all_d.items()}


# ============================================================
# Training loop
# ============================================================
def train_one_model(model, train_loader, val_loader, epochs, lr, save_path, tag):
    # Only optimise trainable parameters
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_dice, best_ep = 0.0, 0
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f'{tag} Ep {ep:03d}', leave=False)
        for img, gt in pbar:
            img, gt = img.to(device), gt.to(device)
            optimizer.zero_grad()
            out = model(img)
            loss = dice_loss(out, gt) + 0.5 * F.cross_entropy(out, gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            running += loss.item()
            pbar.set_postfix(loss=f'{loss.item():.4f}')
        scheduler.step()

        avg_loss = running / len(train_loader)
        vd = evaluate(model, val_loader, 'Val')
        rv, myo, lv = vd[1], vd[2], vd[3]
        mean = (rv + myo + lv) / 3.0

        print(f'{tag} Ep {ep:03d}  loss={avg_loss:.4f}  '
              f'RV={rv:.4f} MYO={myo:.4f} LV={lv:.4f}  Mean={mean:.4f}')

        history.append({'epoch': ep, 'loss': avg_loss,
                        'rv': rv, 'myo': myo, 'lv': lv, 'mean': mean})

        if mean > best_dice:
            best_dice = mean
            best_ep = ep
            torch.save(model.state_dict(), save_path)
            print(f'  ** new best – saved to {save_path}')

    return best_dice, best_ep, history


# ============================================================
# Main
# ============================================================
def main():
    t0 = time.time()
    print('=' * 70)
    print('EfficientNet-V2-M  FROZEN-ENCODER  Training on ACDC')
    print('=' * 70)

    train_dir = 'data/ACDC/database/training'
    test_dir  = 'data/ACDC/database/testing'

    # patients
    all_train = sorted([os.path.join(train_dir, d)
                        for d in os.listdir(train_dir) if d.startswith('patient')])
    test_pats = sorted([os.path.join(test_dir, d)
                        for d in os.listdir(test_dir) if d.startswith('patient')])

    np.random.seed(42)
    np.random.shuffle(all_train)
    val_pats   = all_train[:10]
    train_pats = all_train[10:]

    print(f'Train patients : {len(train_pats)}')
    print(f'Val   patients : {len(val_pats)}')
    print(f'Test  patients : {len(test_pats)}')

    train_ds = ACDCSliceDataset(train_pats, augment=True)
    val_ds   = ACDCSliceDataset(val_pats,   augment=False)
    test_ds  = ACDCSliceDataset(test_pats,  augment=False)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=16, shuffle=False, num_workers=0, pin_memory=True)

    # ----- build model -----
    from model_eff_frozen import EffFrozenUNet
    model = EffFrozenUNet(n_classes=4, base=64, dropout=0.1).to(device)

    total   = sum(p.numel() for p in model.parameters())
    trainbl = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen  = total - trainbl
    print(f'\nTotal params   : {total:,}')
    print(f'Trainable      : {trainbl:,}')
    print(f'Frozen encoder : {frozen:,}')
    print()

    # ----- train 100 epochs -----
    save_path = 'best_eff_frozen_encoder.pt'
    best_val, best_ep, history = train_one_model(
        model, train_loader, val_loader,
        epochs=100, lr=1e-3,
        save_path=save_path,
        tag='EffFrozen'
    )

    # ----- test evaluation -----
    print('\n' + '=' * 70)
    print('EVALUATING ON ACDC TEST SET  (50 patients)')
    print('=' * 70)
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=False))
    td = evaluate(model, test_loader, 'Test')
    test_mean = (td[1] + td[2] + td[3]) / 3.0

    elapsed = time.time() - t0
    print(f'\n*** EfficientNet FROZEN-Encoder TEST SCORE: {test_mean:.4f} ***')
    print(f'    RV  = {td[1]:.4f}')
    print(f'    MYO = {td[2]:.4f}')
    print(f'    LV  = {td[3]:.4f}')
    print(f'    Best val epoch : {best_ep}')
    print(f'    Best val dice  : {best_val:.4f}')
    print(f'    Total time     : {elapsed/60:.1f} min')

    results = {
        'model': 'EfficientNet-V2-M Frozen Encoder + Attention Decoder',
        'test_mean_dice': float(test_mean),
        'test_rv':  float(td[1]),
        'test_myo': float(td[2]),
        'test_lv':  float(td[3]),
        'best_val_dice':  float(best_val),
        'best_val_epoch': int(best_ep),
        'total_params':    total,
        'trainable_params': trainbl,
        'frozen_params':    frozen,
        'training_time_min': round(elapsed / 60, 1),
        'history': history,
    }
    with open('eff_frozen_encoder_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('\nResults  -> eff_frozen_encoder_results.json')
    print(f'Model    -> {save_path}')

    # ----- summary vs other models -----
    print('\n' + '=' * 70)
    print('COMPARISON WITH OTHER MODELS')
    print('=' * 70)
    prev = [
        ('Attention U-Net',               0.9118, 0.9041, 0.8856, 0.9456),
        ('EfficientNet+Attn (pretrain)',   0.9059, 0.9111, 0.8770, 0.9297),
        ('EfficientNet-Only (scratch)',    0.9019, 0.8893, 0.8746, 0.9417),
        ('EfficientNet+Attn (scratch)',    0.9003, 0.8963, 0.8675, 0.9371),
        ('nnU-Net',                        0.8991, 0.8943, 0.8649, 0.9382),
        ('3D ResUNet',                     0.8719, 0.8761, 0.8218, 0.9177),
    ]
    print(f'\n{"Model":<42} {"mDice":>8} {"RV":>8} {"MYO":>8} {"LV":>8}')
    print('-' * 74)
    for n, md, rv, my, lv in prev:
        print(f'{n:<42} {md:>8.4f} {rv:>8.4f} {my:>8.4f} {lv:>8.4f}')
    print(f'{"EfficientNet FROZEN Encoder (NEW)":<42} {test_mean:>8.4f} {td[1]:>8.4f} {td[2]:>8.4f} {td[3]:>8.4f}')
    print('-' * 74)


if __name__ == '__main__':
    main()
