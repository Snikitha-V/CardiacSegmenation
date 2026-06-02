#!/usr/bin/env python3
"""
Train EfficientNet-V2-M (FROZEN encoder) + CSFGA on ACDC.
  - Encoder: ImageNet pretrained, all weights frozen
  - Decoder + CSFGA blocks: trained from scratch
  - 100 epochs, CosineAnnealingLR, Dice+CE loss
  - Evaluate on official ACDC test set (50 patients)
  - Save model + scores
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import glob, json, time
import nibabel as nib
import cv2
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    print(f"GPU   : {torch.cuda.get_device_name(0)}")
    print(f"VRAM  : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# =================================================================
# Dataset
# =================================================================
class ACDCSliceDataset(Dataset):
    def __init__(self, patient_dirs, size=256, augment=True):
        self.size, self.augment = size, augment
        self.samples = []
        for pdir in patient_dirs:
            for gt in sorted(glob.glob(os.path.join(pdir, '*_gt.nii.gz'))):
                img = gt.replace('_gt.nii.gz', '.nii.gz')
                if not os.path.exists(img):
                    continue
                for s in range(nib.load(gt).shape[2]):
                    self.samples.append((img, gt, s))
        print(f'  {len(self.samples)} slices from {len(patient_dirs)} patients')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ip, gp, s = self.samples[idx]
        img = nib.load(ip).get_fdata()[:, :, s].astype(np.float32)
        gt  = nib.load(gp).get_fdata()[:, :, s].astype(np.int64)
        # normalise → [-1, 1]
        img -= img.min()
        if img.max() > 0: img /= img.max()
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
            if k: img = np.rot90(img, k).copy(); gt = np.rot90(gt, k).copy()
            if np.random.rand() > 0.5:
                img = img * (0.9 + 0.2 * np.random.rand()) + (np.random.rand() - 0.5) * 0.2
        return torch.from_numpy(img).float().unsqueeze(0), torch.from_numpy(gt).long()

# =================================================================
# Loss / metrics
# =================================================================
def dice_loss(pred, tgt, smooth=1.0):
    p = F.softmax(pred, 1)
    t = F.one_hot(torch.clamp(tgt, 0, 3), 4).permute(0, 3, 1, 2).float()
    inter = (p * t).sum((2, 3))
    union = p.sum((2, 3)) + t.sum((2, 3))
    return 1 - ((2 * inter + smooth) / (union + smooth)).mean()

def dice_per_class(pred, gt, n=4):
    lbl = torch.argmax(pred, 1)
    out = {}
    for c in range(1, n):
        pc, gc = (lbl == c).float(), (gt == c).float()
        inter = (pc * gc).sum(); denom = pc.sum() + gc.sum()
        out[c] = (2 * inter / denom).item() if denom > 0 else (1.0 if gc.sum() == 0 else 0.0)
    return out

@torch.no_grad()
def evaluate(model, loader, desc='Eval'):
    model.eval()
    d = {1: [], 2: [], 3: []}
    for img, gt in tqdm(loader, desc=desc, leave=False):
        img, gt = img.to(device), gt.to(device)
        s = dice_per_class(model(img), gt)
        for c in (1, 2, 3): d[c].append(s[c])
    return {c: float(np.mean(v)) for c, v in d.items()}

# =================================================================
# Training
# =================================================================
def train(model, tl, vl, epochs, lr, path, tag):
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    best, best_ep, hist = 0.0, 0, []

    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        pbar = tqdm(tl, desc=f'{tag} Ep {ep:03d}', leave=False)
        for img, gt in pbar:
            img, gt = img.to(device), gt.to(device)
            opt.zero_grad()
            out = model(img)
            loss = dice_loss(out, gt) + 0.5 * F.cross_entropy(out, gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            running += loss.item()
            pbar.set_postfix(loss=f'{loss.item():.4f}')
        sched.step()

        avg = running / len(tl)
        vd = evaluate(model, vl, 'Val')
        rv, myo, lv = vd[1], vd[2], vd[3]
        mean = (rv + myo + lv) / 3

        print(f'{tag} Ep {ep:03d}  loss={avg:.4f}  '
              f'RV={rv:.4f} MYO={myo:.4f} LV={lv:.4f}  Mean={mean:.4f}')
        hist.append(dict(epoch=ep, loss=avg, rv=rv, myo=myo, lv=lv, mean=mean))

        if mean > best:
            best, best_ep = mean, ep
            torch.save(model.state_dict(), path)
            print(f'  ** new best → {path}')

    return best, best_ep, hist

# =================================================================
# Main
# =================================================================
def main():
    t0 = time.time()
    print('=' * 70)
    print('EfficientNet FROZEN Encoder + CSFGA  |  ACDC Training')
    print('=' * 70)

    train_dir = 'data/ACDC/database/training'
    test_dir  = 'data/ACDC/database/testing'

    all_train = sorted([os.path.join(train_dir, d)
                        for d in os.listdir(train_dir) if d.startswith('patient')])
    test_pats = sorted([os.path.join(test_dir, d)
                        for d in os.listdir(test_dir) if d.startswith('patient')])

    np.random.seed(42); np.random.shuffle(all_train)
    val_pats, trn_pats = all_train[:10], all_train[10:]

    print(f'Train : {len(trn_pats)} patients')
    print(f'Val   : {len(val_pats)} patients')
    print(f'Test  : {len(test_pats)} patients')

    trn_ds = ACDCSliceDataset(trn_pats, augment=True)
    val_ds = ACDCSliceDataset(val_pats, augment=False)
    tst_ds = ACDCSliceDataset(test_pats, augment=False)

    tl = DataLoader(trn_ds, batch_size=16, shuffle=True,  num_workers=0, pin_memory=True)
    vl = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    el = DataLoader(tst_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)

    # ---- build model ----
    from model_eff_frozen_csfga import EffFrozenCSFGAUNet
    model = EffFrozenCSFGAUNet(n_classes=4, base=64, dropout=0.1).to(device)

    total   = sum(p.numel() for p in model.parameters())
    trainbl = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\nTotal params   : {total:,}')
    print(f'Trainable      : {trainbl:,}')
    print(f'Frozen encoder : {total - trainbl:,}\n')

    # ---- train 100 epochs ----
    save_pt = 'best_eff_frozen_csfga.pt'
    best_val, best_ep, hist = train(
        model, tl, vl, epochs=100, lr=1e-3, path=save_pt, tag='FrozenCSFGA'
    )

    # ---- test evaluation ----
    print('\n' + '=' * 70)
    print('EVALUATING ON ACDC TEST SET  (50 patients, 1076 slices)')
    print('=' * 70)
    model.load_state_dict(torch.load(save_pt, map_location=device, weights_only=False))
    td = evaluate(model, el, 'Test')
    tm = (td[1] + td[2] + td[3]) / 3

    elapsed = time.time() - t0
    print(f'\n{"="*70}')
    print(f'FINAL TEST SCORES — EfficientNet FROZEN Encoder + CSFGA')
    print(f'{"="*70}')
    print(f'  Mean Dice : {tm:.4f}')
    print(f'  RV        : {td[1]:.4f}')
    print(f'  MYO       : {td[2]:.4f}')
    print(f'  LV        : {td[3]:.4f}')
    print(f'  Best val epoch : {best_ep}')
    print(f'  Best val dice  : {best_val:.4f}')
    print(f'  Training time  : {elapsed/60:.1f} min')

    results = {
        'model': 'EfficientNet-V2-M Frozen Encoder + CSFGA Decoder',
        'test_mean_dice': float(tm),
        'test_rv':  float(td[1]),
        'test_myo': float(td[2]),
        'test_lv':  float(td[3]),
        'best_val_dice':  float(best_val),
        'best_val_epoch': int(best_ep),
        'total_params':     total,
        'trainable_params': trainbl,
        'frozen_params':    total - trainbl,
        'epochs': 100,
        'training_time_min': round(elapsed / 60, 1),
    }
    with open('eff_frozen_csfga_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Save history separately (large)
    with open('eff_frozen_csfga_history.json', 'w') as f:
        json.dump(hist, f, indent=2)

    print(f'\nResults  → eff_frozen_csfga_results.json')
    print(f'History  → eff_frozen_csfga_history.json')
    print(f'Model    → {save_pt}')

    # ---- comparison ----
    print(f'\n{"="*70}')
    print('COMPARISON WITH ALL MODELS')
    print(f'{"="*70}')
    prev = [
        ('Attention U-Net',               0.9118, 0.9041, 0.8856, 0.9456),
        ('EfficientNet+Attn (pretrain)',   0.9059, 0.9111, 0.8770, 0.9297),
        ('EfficientNet-Only (scratch)',    0.9019, 0.8893, 0.8746, 0.9417),
        ('EfficientNet+Attn (scratch)',    0.9003, 0.8963, 0.8675, 0.9371),
        ('nnU-Net',                        0.8991, 0.8943, 0.8649, 0.9382),
        ('CSFGA U-Net (pure)',             0.9041, 0.9041, 0.8856, 0.9456),
        ('3D ResUNet',                     0.8719, 0.8761, 0.8218, 0.9177),
    ]
    print(f'\n{"Model":<45} {"mDice":>8} {"RV":>8} {"MYO":>8} {"LV":>8}')
    print('-' * 77)
    for n, md, rv, my, lv in prev:
        print(f'{n:<45} {md:>8.4f} {rv:>8.4f} {my:>8.4f} {lv:>8.4f}')
    print(f'{"EFF FROZEN + CSFGA (NEW)":<45} {tm:>8.4f} {td[1]:>8.4f} {td[2]:>8.4f} {td[3]:>8.4f}')
    print('-' * 77)
    print('\nDone.')


if __name__ == '__main__':
    main()
