#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Set Evaluation for K-Fold Validated Fine-Tuned Models
==========================================================
Evaluates on 50 ACDC test patients (patient101-150):
  1. EfficientNet (fine-tuned)         - best fold + 5-fold ensemble
  2. EfficientNet + CSFGA (fine-tuned) - best fold + 5-fold ensemble

Reports: RV, MYO, LV, Mean Dice per model.
"""

import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import sys, json, glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
import cv2
from tqdm import tqdm
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ====================== dataset ======================
class ACDCSliceDataset(Dataset):
    """Load 2-D slices directly from NIfTI volumes (no augmentation for test)."""

    def __init__(self, patient_dirs, size=256):
        self.size = size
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

        return (torch.from_numpy(img).float().unsqueeze(0),
                torch.from_numpy(gt.copy()).long())


# ====================== metrics ======================
def dice_per_class_batch(pred_logits, gt, n_cls=4):
    """Compute per-class Dice for a batch, returns dict of lists."""
    pred = torch.argmax(pred_logits, dim=1)
    out = {c: [] for c in range(1, n_cls)}
    for b in range(pred.shape[0]):
        for c in range(1, n_cls):
            pc = (pred[b] == c).float()
            gc = (gt[b] == c).float()
            inter = (pc * gc).sum()
            union = pc.sum() + gc.sum()
            if union > 0:
                d = (2 * inter / union).item()
            else:
                d = 1.0 if gc.sum() == 0 else 0.0
            out[c].append(d)
    return out


# ====================== single model eval ======================
@torch.no_grad()
def evaluate_single_model(model, loader, desc='test'):
    """Evaluate one model on the test loader."""
    model.eval()
    all_d = {1: [], 2: [], 3: []}
    for img, gt in tqdm(loader, desc=f'  {desc}', leave=False):
        img, gt = img.to(device), gt.to(device)
        out = model(img)
        d = dice_per_class_batch(out, gt)
        for c in (1, 2, 3):
            all_d[c].extend(d[c])
    return {c: float(np.mean(v)) for c, v in all_d.items()}


# ====================== 5-fold ensemble eval ======================
@torch.no_grad()
def evaluate_ensemble(models, loader, desc='ensemble'):
    """Average softmax predictions from 5 fold models, then compute Dice."""
    for m in models:
        m.eval()
    all_d = {1: [], 2: [], 3: []}
    for img, gt in tqdm(loader, desc=f'  {desc}', leave=False):
        img, gt = img.to(device), gt.to(device)
        # Average softmax predictions across all fold models
        avg_pred = None
        for m in models:
            p = F.softmax(m(img), dim=1)
            if avg_pred is None:
                avg_pred = p
            else:
                avg_pred = avg_pred + p
        avg_pred = avg_pred / len(models)
        # Convert to class predictions
        pred = torch.argmax(avg_pred, dim=1)
        for b in range(pred.shape[0]):
            for c in range(1, 4):
                pc = (pred[b] == c).float()
                gc = (gt[b] == c).float()
                inter = (pc * gc).sum()
                union = pc.sum() + gc.sum()
                if union > 0:
                    d = (2 * inter / union).item()
                else:
                    d = 1.0 if gc.sum() == 0 else 0.0
                all_d[c].append(d)
    return {c: float(np.mean(v)) for c, v in all_d.items()}


# ====================== main ======================
def main():
    print('=' * 70)
    print('  TEST SET EVALUATION - K-FOLD VALIDATED FINE-TUNED MODELS')
    print('=' * 70)
    print(f'  Device : {device}')
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f'  GPU    : {props.name}  ({props.total_memory / 1024**3:.1f} GB)')
    print(f'  Date   : {datetime.now():%Y-%m-%d %H:%M:%S}')

    # ---- collect 50 test patients ----
    test_root = 'data/ACDC/database/testing'
    test_dirs = sorted([
        os.path.join(test_root, d)
        for d in os.listdir(test_root)
        if d.startswith('patient') and os.path.isdir(os.path.join(test_root, d))
    ])
    print(f'  Test patients : {len(test_dirs)}')

    test_ds = ACDCSliceDataset(test_dirs, size=256)
    print(f'  Test slices   : {len(test_ds)}')
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False,
                             num_workers=0, pin_memory=True)

    from model_eff import EffAttUNet
    from model_eff_csfga import EffCSFGAUNet

    all_results = {}

    # ====================================================================
    # Model 1: EfficientNet (fine-tuned)
    # ====================================================================
    model_tag = 'eff_finetuned'
    model_cls = EffAttUNet
    model_kwargs = dict(n_classes=4, base=64, dropout=0.1, pretrained=False)

    print(f'\n{"="*60}')
    print(f'  EVALUATING: EfficientNet (fine-tuned) on TEST SET')
    print(f'{"="*60}')

    # Load all 5 fold models
    fold_models = []
    best_fold_idx = -1
    best_fold_dice = 0.0

    # Read kfold results to find best fold
    kfold_json = f'kfold_{model_tag}_results.json'
    if os.path.exists(kfold_json):
        with open(kfold_json) as f:
            kfold_data = json.load(f)
        for fr in kfold_data.get('fold_results', []):
            if fr['mean'] > best_fold_dice:
                best_fold_dice = fr['mean']
                best_fold_idx = fr['fold']
        print(f'  Best validation fold: {best_fold_idx} (val Mean Dice={best_fold_dice:.4f})')

    for fold_i in range(1, 6):
        ckpt_path = f'best_{model_tag}_fold{fold_i}.pt'
        if not os.path.exists(ckpt_path):
            print(f'  WARNING: {ckpt_path} not found, skipping fold {fold_i}')
            continue
        m = model_cls(**model_kwargs).to(device)
        m.load_state_dict(torch.load(ckpt_path, map_location=device))
        m.eval()
        fold_models.append((fold_i, m))
        print(f'  Loaded {ckpt_path}')

    # (A) Best single fold evaluation
    if best_fold_idx > 0:
        best_model = None
        for fi, m in fold_models:
            if fi == best_fold_idx:
                best_model = m
                break
        if best_model is not None:
            print(f'\n  --- Best Fold ({best_fold_idx}) on Test Set ---')
            d = evaluate_single_model(best_model, test_loader, desc=f'best_fold{best_fold_idx}')
            rv, myo, lv = d[1], d[2], d[3]
            mean = (rv + myo + lv) / 3.0
            print(f'  RV={rv:.4f}  MYO={myo:.4f}  LV={lv:.4f}  Mean={mean:.4f}')
            all_results[f'{model_tag}_best_fold'] = dict(
                fold=best_fold_idx, rv=rv, myo=myo, lv=lv, mean=mean,
                val_mean=best_fold_dice
            )

    # (B) 5-fold ensemble evaluation
    if len(fold_models) == 5:
        print(f'\n  --- 5-Fold Ensemble on Test Set ---')
        models_list = [m for _, m in fold_models]
        d = evaluate_ensemble(models_list, test_loader, desc='5-fold ensemble')
        rv, myo, lv = d[1], d[2], d[3]
        mean = (rv + myo + lv) / 3.0
        print(f'  RV={rv:.4f}  MYO={myo:.4f}  LV={lv:.4f}  Mean={mean:.4f}')
        all_results[f'{model_tag}_ensemble'] = dict(
            n_folds=5, rv=rv, myo=myo, lv=lv, mean=mean
        )

    # (C) Per-fold test scores
    print(f'\n  --- Per-Fold Test Scores ---')
    per_fold_test = []
    for fi, m in fold_models:
        d = evaluate_single_model(m, test_loader, desc=f'fold{fi}')
        rv, myo, lv = d[1], d[2], d[3]
        mean_d = (rv + myo + lv) / 3.0
        per_fold_test.append(dict(fold=fi, rv=rv, myo=myo, lv=lv, mean=mean_d))
        print(f'  Fold {fi}: RV={rv:.4f}  MYO={myo:.4f}  LV={lv:.4f}  Mean={mean_d:.4f}')
    all_results[f'{model_tag}_per_fold_test'] = per_fold_test

    # Cleanup
    del fold_models
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # ====================================================================
    # Model 2: EfficientNet + CSFGA (fine-tuned)
    # ====================================================================
    model_tag2 = 'eff_csfga_finetuned'
    model_cls2 = EffCSFGAUNet
    model_kwargs2 = dict(n_classes=4, base=64, dropout=0.1, pretrained=False, use_csfga=True)

    print(f'\n{"="*60}')
    print(f'  EVALUATING: EfficientNet + CSFGA (fine-tuned) on TEST SET')
    print(f'{"="*60}')

    fold_models2 = []
    best_fold_idx2 = -1
    best_fold_dice2 = 0.0

    kfold_json2 = f'kfold_{model_tag2}_results.json'
    if os.path.exists(kfold_json2):
        with open(kfold_json2) as f:
            kfold_data2 = json.load(f)
        for fr in kfold_data2.get('fold_results', []):
            if fr['mean'] > best_fold_dice2:
                best_fold_dice2 = fr['mean']
                best_fold_idx2 = fr['fold']
        print(f'  Best validation fold: {best_fold_idx2} (val Mean Dice={best_fold_dice2:.4f})')

    for fold_i in range(1, 6):
        ckpt_path = f'best_{model_tag2}_fold{fold_i}.pt'
        if not os.path.exists(ckpt_path):
            print(f'  WARNING: {ckpt_path} not found, skipping fold {fold_i}')
            continue
        m = model_cls2(**model_kwargs2).to(device)
        m.load_state_dict(torch.load(ckpt_path, map_location=device))
        m.eval()
        fold_models2.append((fold_i, m))
        print(f'  Loaded {ckpt_path}')

    # (A) Best single fold evaluation
    if best_fold_idx2 > 0:
        best_model2 = None
        for fi, m in fold_models2:
            if fi == best_fold_idx2:
                best_model2 = m
                break
        if best_model2 is not None:
            print(f'\n  --- Best Fold ({best_fold_idx2}) on Test Set ---')
            d = evaluate_single_model(best_model2, test_loader, desc=f'best_fold{best_fold_idx2}')
            rv, myo, lv = d[1], d[2], d[3]
            mean = (rv + myo + lv) / 3.0
            print(f'  RV={rv:.4f}  MYO={myo:.4f}  LV={lv:.4f}  Mean={mean:.4f}')
            all_results[f'{model_tag2}_best_fold'] = dict(
                fold=best_fold_idx2, rv=rv, myo=myo, lv=lv, mean=mean,
                val_mean=best_fold_dice2
            )

    # (B) 5-fold ensemble evaluation
    if len(fold_models2) == 5:
        print(f'\n  --- 5-Fold Ensemble on Test Set ---')
        models_list2 = [m for _, m in fold_models2]
        d = evaluate_ensemble(models_list2, test_loader, desc='5-fold ensemble')
        rv, myo, lv = d[1], d[2], d[3]
        mean = (rv + myo + lv) / 3.0
        print(f'  RV={rv:.4f}  MYO={myo:.4f}  LV={lv:.4f}  Mean={mean:.4f}')
        all_results[f'{model_tag2}_ensemble'] = dict(
            n_folds=5, rv=rv, myo=myo, lv=lv, mean=mean
        )

    # (C) Per-fold test scores
    print(f'\n  --- Per-Fold Test Scores ---')
    per_fold_test2 = []
    for fi, m in fold_models2:
        d = evaluate_single_model(m, test_loader, desc=f'fold{fi}')
        rv, myo, lv = d[1], d[2], d[3]
        mean_d = (rv + myo + lv) / 3.0
        per_fold_test2.append(dict(fold=fi, rv=rv, myo=myo, lv=lv, mean=mean_d))
        print(f'  Fold {fi}: RV={rv:.4f}  MYO={myo:.4f}  LV={lv:.4f}  Mean={mean_d:.4f}')
    all_results[f'{model_tag2}_per_fold_test'] = per_fold_test2

    # ====================================================================
    # Final Summary
    # ====================================================================
    print('\n' + '=' * 75)
    print('  FINAL TEST SET RESULTS SUMMARY')
    print('=' * 75)

    for tag_name, tag_key in [('EfficientNet (fine-tuned)', 'eff_finetuned'),
                               ('EfficientNet+CSFGA (fine-tuned)', 'eff_csfga_finetuned')]:
        ens = all_results.get(f'{tag_key}_ensemble', {})
        bf  = all_results.get(f'{tag_key}_best_fold', {})
        pf  = all_results.get(f'{tag_key}_per_fold_test', [])

        print(f'\n  {tag_name}:')
        if ens:
            print(f'    ENSEMBLE (5-fold avg): Mean={ens["mean"]:.4f}  '
                  f'RV={ens["rv"]:.4f}  MYO={ens["myo"]:.4f}  LV={ens["lv"]:.4f}')
        if bf:
            print(f'    BEST FOLD ({bf.get("fold","?")}):       Mean={bf["mean"]:.4f}  '
                  f'RV={bf["rv"]:.4f}  MYO={bf["myo"]:.4f}  LV={bf["lv"]:.4f}')
        if pf:
            means = [x['mean'] for x in pf]
            rvs   = [x['rv'] for x in pf]
            myos  = [x['myo'] for x in pf]
            lvs   = [x['lv'] for x in pf]
            print(f'    PER-FOLD AVG +/- STD: Mean={np.mean(means):.4f}+/-{np.std(means):.4f}  '
                  f'RV={np.mean(rvs):.4f}+/-{np.std(rvs):.4f}  '
                  f'MYO={np.mean(myos):.4f}+/-{np.std(myos):.4f}  '
                  f'LV={np.mean(lvs):.4f}+/-{np.std(lvs):.4f}')

    # Save results
    out_path = 'test_eval_finetuned_results.json'
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f'\n  Results saved to: {out_path}')

    # Save text report
    txt_path = 'test_eval_finetuned_results.txt'
    with open(txt_path, 'w') as f:
        f.write(f'Test Set Evaluation - K-Fold Validated Fine-Tuned Models\n')
        f.write(f'{"="*65}\n')
        f.write(f'Date       : {datetime.now():%Y-%m-%d %H:%M:%S}\n')
        f.write(f'Test Set   : 50 ACDC patients (patient101-150)\n')
        f.write(f'Test Slices: {len(test_ds)}\n\n')

        for tag_name, tag_key in [('EfficientNet (fine-tuned)', 'eff_finetuned'),
                                   ('EfficientNet+CSFGA (fine-tuned)', 'eff_csfga_finetuned')]:
            ens = all_results.get(f'{tag_key}_ensemble', {})
            bf  = all_results.get(f'{tag_key}_best_fold', {})
            pf  = all_results.get(f'{tag_key}_per_fold_test', [])

            f.write(f'\n{tag_name}\n{"-"*50}\n')
            if ens:
                f.write(f'  ENSEMBLE: Mean={ens["mean"]:.4f}  '
                        f'RV={ens["rv"]:.4f}  MYO={ens["myo"]:.4f}  LV={ens["lv"]:.4f}\n')
            if bf:
                f.write(f'  BEST FOLD ({bf.get("fold","?")}): Mean={bf["mean"]:.4f}  '
                        f'RV={bf["rv"]:.4f}  MYO={bf["myo"]:.4f}  LV={bf["lv"]:.4f}\n')
            if pf:
                f.write(f'  PER-FOLD TEST:\n')
                for r in pf:
                    f.write(f'    Fold {r["fold"]}: Mean={r["mean"]:.4f}  '
                            f'RV={r["rv"]:.4f}  MYO={r["myo"]:.4f}  LV={r["lv"]:.4f}\n')
                means = [x['mean'] for x in pf]
                rvs   = [x['rv'] for x in pf]
                myos  = [x['myo'] for x in pf]
                lvs   = [x['lv'] for x in pf]
                f.write(f'  AVG+/-STD: Mean={np.mean(means):.4f}+/-{np.std(means):.4f}  '
                        f'RV={np.mean(rvs):.4f}+/-{np.std(rvs):.4f}  '
                        f'MYO={np.mean(myos):.4f}+/-{np.std(myos):.4f}  '
                        f'LV={np.mean(lvs):.4f}+/-{np.std(lvs):.4f}\n')

    print(f'  Text report saved to: {txt_path}')
    print(f'\n  Finished: {datetime.now():%Y-%m-%d %H:%M:%S}')


if __name__ == '__main__':
    main()
