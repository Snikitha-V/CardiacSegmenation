#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
5-Fold Cross-Validation + Test Set Evaluation
==============================================
Model: EfficientNet-V2-M (FROZEN encoder) + CSFGA + Attention Decoder

Strategy:
  - Encoder: ImageNet pretrained, ALL weights FROZEN (no gradient updates)
  - Trainable: 1x1 channel-reduction convs + CSFGA blocks + decoder + head
  - This preserves the pretrained frequency patterns that CSFGA's FFT needs

Pipeline:
  1) 5-fold CV on 100 ACDC training patients (50 epochs / fold)
  2) Evaluate all 5 fold checkpoints on 50 ACDC test patients
     - Best single fold
     - 5-fold ensemble (averaged softmax)
     - Per-fold individual test Dice with mean +/- std
  3) Save JSON + TXT reports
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
from sklearn.model_selection import KFold
import nibabel as nib
import cv2
from tqdm import tqdm
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

cudnn.benchmark = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

TAG = 'eff_frozen_csfga'

# ====================== helpers ======================
def clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ====================== dataset ======================
class ACDCSliceDataset(Dataset):
    """Load 2-D slices directly from NIfTI volumes."""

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

        # normalise to [-1, 1]
        img = img - img.min()
        if img.max() > 0:
            img = img / img.max()
        img = (img - 0.5) / 0.5

        gt = np.clip(gt, 0, 3)

        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        gt  = cv2.resize(gt.astype(np.float32), (self.size, self.size),
                         interpolation=cv2.INTER_NEAREST).astype(np.int64)

        # augmentation
        if self.augment:
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=1).copy(); gt = np.flip(gt, axis=1).copy()
            if np.random.rand() > 0.8:
                img = np.flip(img, axis=0).copy(); gt = np.flip(gt, axis=0).copy()
            k = np.random.randint(0, 4)
            if k:
                img = np.rot90(img, k).copy(); gt = np.rot90(gt, k).copy()
            if np.random.rand() > 0.5:
                img = img * (0.9 + 0.2 * np.random.rand())
                img = img + (np.random.rand() - 0.5) * 0.2

        return (torch.from_numpy(img).float().unsqueeze(0),
                torch.from_numpy(gt.copy()).long())


# ====================== losses / metrics ======================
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
        pc = (pred == c).float(); gc_ = (gt == c).float()
        inter = (pc * gc_).sum(); union = pc.sum() + gc_.sum()
        out[c] = (2 * inter / union).item() if union > 0 else (1.0 if gc_.sum() == 0 else 0.0)
    return out


# ====================== train / eval one epoch ======================
def train_one_epoch(model, loader, optimizer):
    model.train()
    running = 0.0
    for img, gt in tqdm(loader, desc='  train', leave=False):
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
        del out, loss
    return running / len(loader)


@torch.no_grad()
def evaluate(model, loader, desc='  val'):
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


# ====================== one fold ======================
def run_fold(fold_idx, n_folds, train_dirs, val_dirs, epochs=50, lr=1e-3, bs=16):
    """Train one fold, return best metrics dict."""

    print(f'\n{"-"*60}')
    print(f'  FOLD {fold_idx+1}/{n_folds}  '
          f'(train {len(train_dirs)} / val {len(val_dirs)} patients)')
    print(f'{"-"*60}')

    clear_cuda()

    train_ds = ACDCSliceDataset(train_dirs, augment=True)
    val_ds   = ACDCSliceDataset(val_dirs, augment=False)
    print(f'  slices  train={len(train_ds)}  val={len(val_ds)}')

    train_ld = DataLoader(train_ds, batch_size=bs, shuffle=True,  num_workers=0, pin_memory=True)
    val_ld   = DataLoader(val_ds,   batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)

    # Build model with frozen encoder
    from model_eff_frozen_csfga import EffFrozenCSFGAUNet
    model = EffFrozenCSFGAUNet(n_classes=4, base=64, dropout=0.1).to(device)

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_p = total_p - train_p
    print(f'  params  total={total_p:,}  trainable={train_p:,}  frozen={frozen_p:,}')

    # Only optimise trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_dice = 0.0
    best_info = {}
    save_path = f'best_{TAG}_fold{fold_idx+1}.pt'

    for ep in range(1, epochs + 1):
        loss = train_one_epoch(model, train_ld, optimizer)
        scheduler.step()

        vd = evaluate(model, val_ld)
        rv, myo, lv = vd[1], vd[2], vd[3]
        mean = (rv + myo + lv) / 3.0

        if mean > best_dice:
            best_dice = mean
            best_info = dict(epoch=ep, rv=rv, myo=myo, lv=lv, mean=mean)
            torch.save(model.state_dict(), save_path)

        if ep % 10 == 0 or ep == 1:
            tag = ' *' if mean >= best_dice else ''
            print(f'  Ep {ep:03d}  loss={loss:.4f}  '
                  f'RV={rv:.4f} MYO={myo:.4f} LV={lv:.4f}  Mean={mean:.4f}{tag}')

    print(f'  -> Fold {fold_idx+1} best  Mean={best_dice:.4f}  '
          f'(epoch {best_info["epoch"]})')

    del model, optimizer, scheduler, train_ds, val_ds
    clear_cuda()

    return best_info, save_path


# ====================== test evaluation ======================
@torch.no_grad()
def evaluate_single_on_test(model, loader, desc='test'):
    """Evaluate one model, return per-class Dice."""
    model.eval()
    all_d = {1: [], 2: [], 3: []}
    for img, gt in tqdm(loader, desc=f'  {desc}', leave=False):
        img, gt = img.to(device), gt.to(device)
        out = model(img)
        d = dice_per_class(out, gt)
        for c in (1, 2, 3):
            all_d[c].append(d[c])
        del out
    return {c: float(np.mean(v)) for c, v in all_d.items()}


@torch.no_grad()
def evaluate_ensemble_on_test(models, loader, desc='ensemble'):
    """Average softmax from multiple models, return per-class Dice."""
    for m in models:
        m.eval()
    all_d = {1: [], 2: [], 3: []}
    for img, gt in tqdm(loader, desc=f'  {desc}', leave=False):
        img, gt = img.to(device), gt.to(device)
        avg_prob = None
        for m in models:
            prob = F.softmax(m(img), dim=1)
            if avg_prob is None:
                avg_prob = prob
            else:
                avg_prob = avg_prob + prob
        avg_prob = avg_prob / len(models)
        pred = torch.argmax(avg_prob, dim=1)
        for b in range(pred.shape[0]):
            for c in range(1, 4):
                pc = (pred[b] == c).float()
                gc = (gt[b] == c).float()
                inter = (pc * gc).sum()
                union = pc.sum() + gc.sum()
                d = (2 * inter / union).item() if union > 0 else (1.0 if gc.sum() == 0 else 0.0)
                all_d[c].append(d)
        del avg_prob
    return {c: float(np.mean(v)) for c, v in all_d.items()}


# ========================== main ==========================
def main():
    t0 = time.time()

    print('=' * 70)
    print('  5-FOLD CV + TEST  |  EfficientNet FROZEN Encoder + CSFGA')
    print('=' * 70)
    print(f'  Device : {device}')
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f'  GPU    : {props.name}  ({props.total_memory / 1024**3:.1f} GB)')
    print(f'  Started: {datetime.now():%Y-%m-%d %H:%M:%S}')

    # ---- data paths ----
    train_root = 'data/ACDC/database/training'
    test_root  = 'data/ACDC/database/testing'

    patient_dirs = sorted([
        os.path.join(train_root, d)
        for d in os.listdir(train_root)
        if d.startswith('patient') and os.path.isdir(os.path.join(train_root, d))
    ])
    test_dirs = sorted([
        os.path.join(test_root, d)
        for d in os.listdir(test_root)
        if d.startswith('patient') and os.path.isdir(os.path.join(test_root, d))
    ])

    print(f'  Training patients : {len(patient_dirs)}')
    print(f'  Test patients     : {len(test_dirs)}')

    # ============================================================
    #  PHASE 1: 5-FOLD CROSS-VALIDATION
    # ============================================================
    print(f'\n{"="*70}')
    print('  PHASE 1: 5-FOLD CROSS-VALIDATION ON 100 TRAINING PATIENTS')
    print(f'{"="*70}')

    N_FOLDS = 5
    EPOCHS  = 50
    LR      = 1e-3

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    patient_arr = np.array(patient_dirs)

    fold_results = []
    fold_ckpts   = []

    for fi, (tr_idx, va_idx) in enumerate(kf.split(patient_arr)):
        tr_dirs = patient_arr[tr_idx].tolist()
        va_dirs = patient_arr[va_idx].tolist()

        info, ckpt = run_fold(fi, N_FOLDS, tr_dirs, va_dirs,
                              epochs=EPOCHS, lr=LR)
        fold_results.append(dict(fold=fi+1, ckpt=ckpt, **info))
        fold_ckpts.append(ckpt)

    # ---- kfold summary ----
    means = [r['mean'] for r in fold_results]
    rvs   = [r['rv']   for r in fold_results]
    myos  = [r['myo']  for r in fold_results]
    lvs   = [r['lv']   for r in fold_results]

    print(f'\n{"="*70}')
    print('  5-FOLD CV RESULTS (validation)')
    print(f'{"="*70}')
    print(f'  Mean Dice : {np.mean(means):.4f} +/- {np.std(means):.4f}')
    print(f'  RV        : {np.mean(rvs):.4f} +/- {np.std(rvs):.4f}')
    print(f'  MYO       : {np.mean(myos):.4f} +/- {np.std(myos):.4f}')
    print(f'  LV        : {np.mean(lvs):.4f} +/- {np.std(lvs):.4f}')
    for r in fold_results:
        print(f'    Fold {r["fold"]}: Mean={r["mean"]:.4f}  '
              f'RV={r["rv"]:.4f} MYO={r["myo"]:.4f} LV={r["lv"]:.4f}  '
              f'(epoch {r["epoch"]})')

    best_fold_idx = int(np.argmax(means))

    # ============================================================
    #  PHASE 2: TEST SET EVALUATION (50 patients)
    # ============================================================
    print(f'\n{"="*70}')
    print('  PHASE 2: TEST SET EVALUATION (50 test patients)')
    print(f'{"="*70}')

    test_ds = ACDCSliceDataset(test_dirs, augment=False)
    test_ld = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    print(f'  Test slices: {len(test_ds)}')

    from model_eff_frozen_csfga import EffFrozenCSFGAUNet

    # ---- load all 5 fold models ----
    models = []
    for i, ckpt_path in enumerate(fold_ckpts):
        m = EffFrozenCSFGAUNet(n_classes=4, base=64, dropout=0.1).to(device)
        m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        m.eval()
        models.append(m)
        print(f'  Loaded {ckpt_path}')

    # ---- A: Best single fold on test ----
    print(f'\n  --- Best Fold ({best_fold_idx+1}) on Test Set ---')
    best_test = evaluate_single_on_test(
        models[best_fold_idx], test_ld,
        desc=f'best_fold{best_fold_idx+1}'
    )
    best_test_mean = (best_test[1] + best_test[2] + best_test[3]) / 3
    print(f'  RV={best_test[1]:.4f}  MYO={best_test[2]:.4f}  '
          f'LV={best_test[3]:.4f}  Mean={best_test_mean:.4f}')

    # ---- B: 5-fold ensemble on test ----
    print(f'\n  --- 5-Fold Ensemble on Test Set ---')
    ens_test = evaluate_ensemble_on_test(models, test_ld, desc='ensemble')
    ens_test_mean = (ens_test[1] + ens_test[2] + ens_test[3]) / 3
    print(f'  RV={ens_test[1]:.4f}  MYO={ens_test[2]:.4f}  '
          f'LV={ens_test[3]:.4f}  Mean={ens_test_mean:.4f}')

    # ---- C: Per-fold test scores ----
    print(f'\n  --- Per-Fold Test Scores ---')
    per_fold_test = []
    for i, m in enumerate(models):
        td = evaluate_single_on_test(m, test_ld, desc=f'fold{i+1}')
        tm = (td[1] + td[2] + td[3]) / 3
        per_fold_test.append(dict(fold=i+1, rv=td[1], myo=td[2], lv=td[3], mean=tm))
        print(f'  Fold {i+1}: RV={td[1]:.4f}  MYO={td[2]:.4f}  '
              f'LV={td[3]:.4f}  Mean={tm:.4f}')

    pf_means = [r['mean'] for r in per_fold_test]
    pf_rvs   = [r['rv']   for r in per_fold_test]
    pf_myos  = [r['myo']  for r in per_fold_test]
    pf_lvs   = [r['lv']   for r in per_fold_test]

    # ---- cleanup GPU ----
    del models
    clear_cuda()

    elapsed = time.time() - t0

    # ============================================================
    #  FINAL SUMMARY
    # ============================================================
    print(f'\n{"="*70}')
    print('  FINAL RESULTS SUMMARY')
    print(f'{"="*70}')
    print(f'\n  K-FOLD VALIDATION (100 train patients):')
    print(f'    Mean Dice : {np.mean(means):.4f} +/- {np.std(means):.4f}')
    print(f'    RV        : {np.mean(rvs):.4f} +/- {np.std(rvs):.4f}')
    print(f'    MYO       : {np.mean(myos):.4f} +/- {np.std(myos):.4f}')
    print(f'    LV        : {np.mean(lvs):.4f} +/- {np.std(lvs):.4f}')

    print(f'\n  TEST SET (50 test patients):')
    print(f'    ENSEMBLE (5-fold):  Mean={ens_test_mean:.4f}  '
          f'RV={ens_test[1]:.4f}  MYO={ens_test[2]:.4f}  LV={ens_test[3]:.4f}')
    print(f'    BEST FOLD ({best_fold_idx+1}):     Mean={best_test_mean:.4f}  '
          f'RV={best_test[1]:.4f}  MYO={best_test[2]:.4f}  LV={best_test[3]:.4f}')
    print(f'    PER-FOLD AVG+/-STD: Mean={np.mean(pf_means):.4f}+/-{np.std(pf_means):.4f}  '
          f'RV={np.mean(pf_rvs):.4f}+/-{np.std(pf_rvs):.4f}  '
          f'MYO={np.mean(pf_myos):.4f}+/-{np.std(pf_myos):.4f}  '
          f'LV={np.mean(pf_lvs):.4f}+/-{np.std(pf_lvs):.4f}')

    print(f'\n  COMPARISON WITH BASELINES:')
    print(f'    {"Model":<48} {"Mean":>8} {"RV":>8} {"MYO":>8} {"LV":>8}')
    print(f'    {"-"*80}')
    baselines = [
        ('EfficientNet (frozen, no CSFGA)',       0.9053, 0.8958, 0.8784, 0.9416),
        ('EfficientNet+CSFGA (frozen, old)',      0.9052, 0.8993, 0.8756, 0.9407),
        ('EfficientNet (fine-tuned, kfold val)',   0.9078, 0.0, 0.0, 0.0),
        ('EfficientNet+CSFGA (fine-tuned ens test)', 0.8758, 0.8633, 0.8560, 0.9080),
    ]
    for name, md, rv, my, lv in baselines:
        print(f'    {name:<48} {md:>8.4f} {rv:>8.4f} {my:>8.4f} {lv:>8.4f}')
    print(f'    {">> FROZEN ENCODER + CSFGA (NEW ENSEMBLE) <<":<48} '
          f'{ens_test_mean:>8.4f} {ens_test[1]:>8.4f} {ens_test[2]:>8.4f} {ens_test[3]:>8.4f}')
    print(f'    {"-"*80}')

    print(f'\n  Total time: {elapsed/60:.1f} min')
    print(f'  Finished : {datetime.now():%Y-%m-%d %H:%M:%S}')

    # ============================================================
    #  SAVE RESULTS
    # ============================================================
    results = {
        'model': 'EfficientNet-V2-M FROZEN Encoder + CSFGA + Attn Decoder',
        'strategy': 'Encoder frozen (ImageNet), only CSFGA+decoder trainable',
        'n_folds': N_FOLDS,
        'epochs_per_fold': EPOCHS,
        'lr': LR,
        'kfold_validation': {
            'mean_dice': dict(mean=float(np.mean(means)), std=float(np.std(means))),
            'rv_dice':   dict(mean=float(np.mean(rvs)),   std=float(np.std(rvs))),
            'myo_dice':  dict(mean=float(np.mean(myos)),  std=float(np.std(myos))),
            'lv_dice':   dict(mean=float(np.mean(lvs)),   std=float(np.std(lvs))),
            'fold_results': fold_results,
        },
        'test_evaluation': {
            'ensemble': {
                'mean': float(ens_test_mean),
                'rv': float(ens_test[1]),
                'myo': float(ens_test[2]),
                'lv': float(ens_test[3]),
            },
            'best_fold': {
                'fold': best_fold_idx + 1,
                'mean': float(best_test_mean),
                'rv': float(best_test[1]),
                'myo': float(best_test[2]),
                'lv': float(best_test[3]),
            },
            'per_fold_test': per_fold_test,
            'per_fold_avg': {
                'mean': dict(mean=float(np.mean(pf_means)), std=float(np.std(pf_means))),
                'rv':   dict(mean=float(np.mean(pf_rvs)),   std=float(np.std(pf_rvs))),
                'myo':  dict(mean=float(np.mean(pf_myos)),  std=float(np.std(pf_myos))),
                'lv':   dict(mean=float(np.mean(pf_lvs)),   std=float(np.std(pf_lvs))),
            },
        },
        'training_time_min': round(elapsed / 60, 1),
        'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

    json_path = f'kfold_{TAG}_5fold_results.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\n  JSON  -> {json_path}')

    txt_path = f'kfold_{TAG}_5fold_results.txt'
    with open(txt_path, 'w') as f:
        f.write('5-Fold CV + Test Set Evaluation\n')
        f.write(f'{"="*70}\n')
        f.write(f'Model    : EfficientNet-V2-M FROZEN Encoder + CSFGA Decoder\n')
        f.write(f'Strategy : Encoder frozen, only CSFGA + decoder trainable\n')
        f.write(f'Date     : {datetime.now():%Y-%m-%d %H:%M:%S}\n')
        f.write(f'Folds    : {N_FOLDS}   Epochs/fold: {EPOCHS}   LR: {LR}\n\n')

        f.write(f'K-FOLD VALIDATION (100 training patients)\n{"-"*60}\n')
        f.write(f'Mean Dice : {np.mean(means):.4f} +/- {np.std(means):.4f}\n')
        f.write(f'RV  Dice  : {np.mean(rvs):.4f} +/- {np.std(rvs):.4f}\n')
        f.write(f'MYO Dice  : {np.mean(myos):.4f} +/- {np.std(myos):.4f}\n')
        f.write(f'LV  Dice  : {np.mean(lvs):.4f} +/- {np.std(lvs):.4f}\n\n')
        for r in fold_results:
            f.write(f'  Fold {r["fold"]}: Mean={r["mean"]:.4f}  '
                    f'RV={r["rv"]:.4f} MYO={r["myo"]:.4f} LV={r["lv"]:.4f}  '
                    f'(epoch {r["epoch"]})\n')

        f.write(f'\nTEST SET EVALUATION (50 test patients)\n{"-"*60}\n')
        f.write(f'Ensemble (5-fold avg softmax):\n')
        f.write(f'  Mean={ens_test_mean:.4f}  RV={ens_test[1]:.4f}  '
                f'MYO={ens_test[2]:.4f}  LV={ens_test[3]:.4f}\n\n')
        f.write(f'Best Fold ({best_fold_idx+1}):\n')
        f.write(f'  Mean={best_test_mean:.4f}  RV={best_test[1]:.4f}  '
                f'MYO={best_test[2]:.4f}  LV={best_test[3]:.4f}\n\n')
        f.write(f'Per-Fold Test Scores:\n')
        for r in per_fold_test:
            f.write(f'  Fold {r["fold"]}: Mean={r["mean"]:.4f}  '
                    f'RV={r["rv"]:.4f} MYO={r["myo"]:.4f} LV={r["lv"]:.4f}\n')
        f.write(f'\nPer-Fold Test AVG +/- STD:\n')
        f.write(f'  Mean={np.mean(pf_means):.4f}+/-{np.std(pf_means):.4f}  '
                f'RV={np.mean(pf_rvs):.4f}+/-{np.std(pf_rvs):.4f}  '
                f'MYO={np.mean(pf_myos):.4f}+/-{np.std(pf_myos):.4f}  '
                f'LV={np.mean(pf_lvs):.4f}+/-{np.std(pf_lvs):.4f}\n')

    print(f'  TXT   -> {txt_path}')
    print(f'\n  Fold checkpoints: best_{TAG}_fold1..5.pt')
    print('\n  DONE.')


if __name__ == '__main__':
    main()
