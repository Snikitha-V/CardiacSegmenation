#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
5-Fold Cross-Validation for Fine-Tuned EfficientNet Models on ACDC
===================================================================
Models:
  1. EfficientNet (fine-tuned)         - EffAttUNet  with pretrained=True
  2. EfficientNet + CSFGA (fine-tuned) - EffCSFGAUNet with pretrained=True

- 100 patients from data/ACDC/database/training  (5 folds x 20 val patients)
- 50 epochs per fold, Dice + 0.5xCE loss, AdamW lr=1e-3, CosineAnnealingLR
- Best model per fold saved, plus JSON + TXT reports
"""

import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import sys, gc, json, glob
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
def run_fold(fold_idx, n_folds, train_dirs, val_dirs,
             model_cls, model_kwargs, model_tag,
             epochs=50, lr=1e-3, bs=16):
    """Train one fold, return best metrics dict."""

    print(f'\n{"-"*55}')
    print(f'  {model_tag}  Fold {fold_idx+1}/{n_folds}  '
          f'(train {len(train_dirs)} / val {len(val_dirs)} patients)')
    print(f'{"-"*55}')

    clear_cuda()

    train_ds = ACDCSliceDataset(train_dirs, augment=True)
    val_ds   = ACDCSliceDataset(val_dirs, augment=False)
    print(f'  slices  train={len(train_ds)}  val={len(val_ds)}')

    train_ld = DataLoader(train_ds, batch_size=bs, shuffle=True,  num_workers=0, pin_memory=True)
    val_ld   = DataLoader(val_ds,   batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)

    model = model_cls(**model_kwargs).to(device)
    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  params  total={total_p:,}  trainable={train_p:,}')

    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_dice = 0.0
    best_info = {}
    save_path = f'best_{model_tag}_fold{fold_idx+1}.pt'
    history = []

    for ep in range(1, epochs + 1):
        loss = train_one_epoch(model, train_ld, optimizer)
        scheduler.step()

        vd = evaluate(model, val_ld)
        rv, myo, lv = vd[1], vd[2], vd[3]
        mean = (rv + myo + lv) / 3.0

        history.append(dict(epoch=ep, loss=loss, rv=rv, myo=myo, lv=lv, mean=mean))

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

    del model, optimizer, scheduler
    clear_cuda()

    return best_info, history, save_path


# ====================== full k-fold for one model ======================
def kfold_model(model_tag, model_cls, model_kwargs,
                patient_dirs, n_folds=5, epochs=50, lr=1e-3):
    """5-fold CV for one model, return summary dict."""

    print(f'\n{"="*60}')
    print(f'  5-FOLD CV -- {model_tag}')
    print(f'  {len(patient_dirs)} patients, {n_folds} folds, {epochs} epochs')
    print(f'{"="*60}')

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    patient_arr = np.array(patient_dirs)

    fold_results = []
    fold_histories = []

    for fi, (tr_idx, va_idx) in enumerate(kf.split(patient_arr)):
        tr_dirs = patient_arr[tr_idx].tolist()
        va_dirs = patient_arr[va_idx].tolist()

        info, hist, ckpt = run_fold(fi, n_folds, tr_dirs, va_dirs,
                                     model_cls, model_kwargs, model_tag,
                                     epochs=epochs, lr=lr)
        fold_results.append(dict(fold=fi+1, ckpt=ckpt, **info))
        fold_histories.append(hist)

    # aggregate
    means  = [r['mean'] for r in fold_results]
    rvs    = [r['rv']   for r in fold_results]
    myos   = [r['myo']  for r in fold_results]
    lvs    = [r['lv']   for r in fold_results]

    summary = dict(
        model=model_tag,
        n_folds=n_folds,
        epochs_per_fold=epochs,
        pretrained=True,
        mean_dice=dict(mean=float(np.mean(means)), std=float(np.std(means))),
        rv_dice=dict(mean=float(np.mean(rvs)),   std=float(np.std(rvs))),
        myo_dice=dict(mean=float(np.mean(myos)),  std=float(np.std(myos))),
        lv_dice=dict(mean=float(np.mean(lvs)),   std=float(np.std(lvs))),
        fold_results=fold_results,
        fold_histories=fold_histories,
    )

    # save json
    jpath = f'kfold_{model_tag}_results.json'
    with open(jpath, 'w') as f:
        json.dump(summary, f, indent=2)

    # save txt
    tpath = f'kfold_{model_tag}_results.txt'
    with open(tpath, 'w') as f:
        f.write(f'5-Fold Cross-Validation Results\n{"="*60}\n')
        f.write(f'Model      : {model_tag}\n')
        f.write(f'Date       : {datetime.now():%Y-%m-%d %H:%M:%S}\n')
        f.write(f'Folds      : {n_folds}   Epochs/fold: {epochs}\n')
        f.write(f'Pretrained : True (fine-tuned)\n\n')
        f.write(f'OVERALL RESULTS\n{"-"*60}\n')
        f.write(f'Mean Dice : {np.mean(means):.4f} +/- {np.std(means):.4f}\n')
        f.write(f'RV  Dice  : {np.mean(rvs):.4f} +/- {np.std(rvs):.4f}\n')
        f.write(f'MYO Dice  : {np.mean(myos):.4f} +/- {np.std(myos):.4f}\n')
        f.write(f'LV  Dice  : {np.mean(lvs):.4f} +/- {np.std(lvs):.4f}\n\n')
        f.write(f'PER-FOLD RESULTS\n{"-"*60}\n')
        for r in fold_results:
            f.write(f'  Fold {r["fold"]}: Mean={r["mean"]:.4f}  '
                    f'RV={r["rv"]:.4f} MYO={r["myo"]:.4f} LV={r["lv"]:.4f}  '
                    f'(epoch {r["epoch"]})\n')

    print(f'\n{"="*55}')
    print(f'  [DONE] {model_tag}  COMPLETED')
    print(f'     Mean Dice : {np.mean(means):.4f} +/- {np.std(means):.4f}')
    print(f'     RV        : {np.mean(rvs):.4f} +/- {np.std(rvs):.4f}')
    print(f'     MYO       : {np.mean(myos):.4f} +/- {np.std(myos):.4f}')
    print(f'     LV        : {np.mean(lvs):.4f} +/- {np.std(lvs):.4f}')
    print(f'     Saved     : {jpath}, {tpath}')
    print(f'{"="*55}')

    return summary


# ========================== main ==========================
def main():
    print('='*70)
    print('  5-FOLD CROSS-VALIDATION - FINE-TUNED EfficientNet MODELS')
    print('='*70)
    print(f'  Device : {device}')
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f'  GPU    : {props.name}  ({props.total_memory / 1024**3:.1f} GB)')
    print(f'  Started: {datetime.now():%Y-%m-%d %H:%M:%S}')

    # ---- collect 100 training patients ----
    data_root = 'data/ACDC/database/training'
    patient_dirs = sorted([
        os.path.join(data_root, d)
        for d in os.listdir(data_root)
        if d.startswith('patient') and os.path.isdir(os.path.join(data_root, d))
    ])
    print(f'  Patients : {len(patient_dirs)}')

    from model_eff import EffAttUNet
    from model_eff_csfga import EffCSFGAUNet

    all_summaries = {}

    # ---- Model 1: EfficientNet (fine-tuned) ----
    s1 = kfold_model(
        model_tag='eff_finetuned',
        model_cls=EffAttUNet,
        model_kwargs=dict(n_classes=4, base=64, dropout=0.1, pretrained=True),
        patient_dirs=patient_dirs,
        n_folds=5, epochs=50, lr=1e-3,
    )
    all_summaries['EfficientNet (fine-tuned)'] = s1

    # ---- Model 2: EfficientNet + CSFGA (fine-tuned) ----
    s2 = kfold_model(
        model_tag='eff_csfga_finetuned',
        model_cls=EffCSFGAUNet,
        model_kwargs=dict(n_classes=4, base=64, dropout=0.1, pretrained=True, use_csfga=True),
        patient_dirs=patient_dirs,
        n_folds=5, epochs=50, lr=1e-3,
    )
    all_summaries['EfficientNet+CSFGA (fine-tuned)'] = s2

    # ---- final comparison ----
    print('\n' + '='*75)
    print('  FINAL 5-FOLD CV COMPARISON  (fine-tuned, pretrained=True)')
    print('='*75)
    print(f'  {"Model":<38} {"Mean Dice":>12} {"RV":>12} {"MYO":>12} {"LV":>12}')
    print('  ' + '-'*86)
    for name, s in all_summaries.items():
        md = s['mean_dice']
        rv = s['rv_dice']
        my = s['myo_dice']
        lv = s['lv_dice']
        print(f'  {name:<38} '
              f'{md["mean"]:.4f}+/-{md["std"]:.4f} '
              f'{rv["mean"]:.4f}+/-{rv["std"]:.4f} '
              f'{my["mean"]:.4f}+/-{my["std"]:.4f} '
              f'{lv["mean"]:.4f}+/-{lv["std"]:.4f}')
    print('  ' + '-'*86)

    # save combined
    with open('kfold_finetuned_combined_results.json', 'w') as f:
        json.dump(all_summaries, f, indent=2, default=str)

    print(f'\n  Finished: {datetime.now():%Y-%m-%d %H:%M:%S}')
    print('  All results + per-fold model weights saved.')


if __name__ == '__main__':
    main()
