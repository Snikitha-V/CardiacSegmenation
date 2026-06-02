#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train from Scratch: EfficientNet-V2-M FROZEN Encoder + CSFGA + Attention Decoder
=================================================================================
- Encoder:  ImageNet pretrained, ALL weights FROZEN (no gradient updates)
- Decoder:  Randomly initialized CSFGA blocks + attention decoder (trainable)
- Training: ALL 100 ACDC training patients (no validation split)
- Testing:  50 ACDC test patients (patient101-150)
- Saves:    Model checkpoint + JSON/TXT scores to organized folders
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

cudnn.benchmark = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
#  Paths — organized workspace structure
# ============================================================
ROOT       = os.path.join(os.path.dirname(__file__), '..')
MODEL_DIR  = os.path.join(ROOT, 'models', 'frozen_csfga')
SCORE_DIR  = os.path.join(ROOT, 'scores', 'frozen_csfga')
TRAIN_ROOT = os.path.join(ROOT, 'data', 'ACDC', 'database', 'training')
TEST_ROOT  = os.path.join(ROOT, 'data', 'ACDC', 'database', 'testing')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SCORE_DIR, exist_ok=True)

TAG = 'frozen_csfga_scratch'


# ============================================================
#  Helpers
# ============================================================
def clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ============================================================
#  Dataset — load 2-D slices from NIfTI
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

        # track training dice
        with torch.no_grad():
            d = dice_per_class(out, gt)
            for c in (1, 2, 3):
                dices[c].append(d[c])
        del out, loss
    avg_loss = running / len(loader)
    avg_dice = {c: float(np.mean(v)) for c, v in dices.items()}
    return avg_loss, avg_dice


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
    print('  SCRATCH TRAINING  |  Frozen EfficientNet Encoder + CSFGA')
    print('  No fine-tuning — fresh random decoder/CSFGA weights')
    print('=' * 70)
    print(f'  Device : {device}')
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f'  GPU    : {props.name}  ({props.total_memory / 1024**3:.1f} GB)')
    print(f'  Started: {datetime.now():%Y-%m-%d %H:%M:%S}')

    # ---- Gather patient directories ----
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
    print(f'  Training patients : {len(train_dirs)}  (ALL — no val split)')
    print(f'  Test patients     : {len(test_dirs)}')

    # ---- Datasets & loaders ----
    BATCH_SIZE = 16
    train_ds = ACDCSliceDataset(train_dirs, augment=True)
    test_ds  = ACDCSliceDataset(test_dirs, augment=False)
    print(f'  Training slices   : {len(train_ds)}')
    print(f'  Test slices       : {len(test_ds)}')

    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=True)
    test_ld  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=True)

    # ---- Build model FROM SCRATCH ----
    from model_eff_frozen_csfga import EffFrozenCSFGAUNet
    model = EffFrozenCSFGAUNet(n_classes=4, base=64, dropout=0.1).to(device)

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_p = total_p - train_p
    print(f'\n  Model: EffFrozenCSFGAUNet  (FROM SCRATCH)')
    print(f'  Total params    : {total_p:,}')
    print(f'  Trainable       : {train_p:,}  (CSFGA + decoder + head)')
    print(f'  Frozen          : {frozen_p:,}  (EfficientNet encoder)')
    print(f'  NOTE: Decoder & CSFGA weights are RANDOMLY initialized.')
    print(f'        Encoder uses ImageNet pretrained weights (frozen).')

    # ---- Optimizer & scheduler ----
    EPOCHS = 100
    LR     = 1e-3

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=LR, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    print(f'\n  Optimizer : AdamW  LR={LR}  weight_decay=1e-4')
    print(f'  Scheduler : CosineAnnealingLR  T_max={EPOCHS}')
    print(f'  Loss      : DiceLoss + 0.5 * CrossEntropy')
    print(f'  Epochs    : {EPOCHS}')
    print(f'  Batch size: {BATCH_SIZE}')

    # ---- Training loop ----
    best_train_dice = 0.0
    best_epoch = 0
    ckpt_path = os.path.join(MODEL_DIR, f'best_{TAG}.pt')
    history = []

    print(f'\n{"="*70}')
    print(f'  PHASE 1: TRAINING ON ALL {len(train_dirs)} PATIENTS ({EPOCHS} EPOCHS)')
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

        # Save best model based on training dice (no val set)
        if mean > best_train_dice:
            best_train_dice = mean
            best_epoch = ep
            torch.save(model.state_dict(), ckpt_path)

        if ep % 10 == 0 or ep == 1 or ep == EPOCHS:
            tag = ' *BEST*' if mean >= best_train_dice else ''
            print(f'  Ep {ep:03d}/{EPOCHS}  loss={loss:.4f}  '
                  f'RV={rv:.4f} MYO={myo:.4f} LV={lv:.4f}  '
                  f'Mean={mean:.4f}  lr={optimizer.param_groups[0]["lr"]:.2e}{tag}')

    print(f'\n  Best training Mean Dice: {best_train_dice:.4f} (epoch {best_epoch})')
    print(f'  Checkpoint saved: {ckpt_path}')

    # ---- Reload best model for test evaluation ----
    print(f'\n{"="*70}')
    print(f'  PHASE 2: TEST SET EVALUATION ({len(test_dirs)} PATIENTS)')
    print(f'{"="*70}\n')

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    model.eval()
    print(f'  Loaded best checkpoint from epoch {best_epoch}')

    test_dice = evaluate(model, test_ld, desc='  testing')
    test_rv  = test_dice[1]
    test_myo = test_dice[2]
    test_lv  = test_dice[3]
    test_mean = (test_rv + test_myo + test_lv) / 3.0

    print(f'\n  TEST RESULTS:')
    print(f'    RV  Dice : {test_rv:.4f}')
    print(f'    MYO Dice : {test_myo:.4f}')
    print(f'    LV  Dice : {test_lv:.4f}')
    print(f'    Mean Dice: {test_mean:.4f}')

    elapsed = time.time() - t0

    # ---- Final Summary ----
    print(f'\n{"="*70}')
    print(f'  FINAL SUMMARY')
    print(f'{"="*70}')
    print(f'  Model      : Frozen EfficientNet-V2-M + CSFGA (FROM SCRATCH)')
    print(f'  Train set  : {len(train_dirs)} patients ({len(train_ds)} slices)')
    print(f'  Test set   : {len(test_dirs)} patients ({len(test_ds)} slices)')
    print(f'  Epochs     : {EPOCHS}')
    print(f'  Best epoch : {best_epoch}')
    print(f'  Train Dice : {best_train_dice:.4f}')
    print(f'  Test  Dice : {test_mean:.4f}  (RV={test_rv:.4f}  MYO={test_myo:.4f}  LV={test_lv:.4f})')
    print(f'  Time       : {elapsed/60:.1f} min')
    print(f'  Finished   : {datetime.now():%Y-%m-%d %H:%M:%S}')

    # ============================================================
    #  SAVE RESULTS
    # ============================================================
    results = {
        'model': 'EfficientNet-V2-M FROZEN Encoder + CSFGA + Attn Decoder',
        'strategy': 'FROM SCRATCH — frozen encoder (ImageNet), randomly init CSFGA + decoder',
        'training': {
            'patients': len(train_dirs),
            'slices': len(train_ds),
            'epochs': EPOCHS,
            'lr': LR,
            'batch_size': BATCH_SIZE,
            'best_epoch': best_epoch,
            'best_train_dice': float(best_train_dice),
            'validation': 'NONE — trained on full training set',
        },
        'test_evaluation': {
            'patients': len(test_dirs),
            'slices': len(test_ds),
            'mean_dice': float(test_mean),
            'rv_dice': float(test_rv),
            'myo_dice': float(test_myo),
            'lv_dice': float(test_lv),
        },
        'model_info': {
            'total_params': total_p,
            'trainable_params': train_p,
            'frozen_params': frozen_p,
        },
        'training_history': history,
        'training_time_min': round(elapsed / 60, 1),
        'checkpoint_path': ckpt_path,
        'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

    json_path = os.path.join(SCORE_DIR, f'{TAG}_results.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\n  JSON  -> {json_path}')

    txt_path = os.path.join(SCORE_DIR, f'{TAG}_results.txt')
    with open(txt_path, 'w') as f:
        f.write('Frozen EfficientNet Encoder + CSFGA — FROM SCRATCH Training\n')
        f.write(f'{"="*70}\n')
        f.write(f'Model    : EfficientNet-V2-M FROZEN Encoder + CSFGA Decoder\n')
        f.write(f'Strategy : FROM SCRATCH (no fine-tuning, random decoder/CSFGA init)\n')
        f.write(f'Date     : {datetime.now():%Y-%m-%d %H:%M:%S}\n')
        f.write(f'Epochs   : {EPOCHS}   LR: {LR}   Batch: {BATCH_SIZE}\n')
        f.write(f'Params   : {total_p:,} total  {train_p:,} trainable  {frozen_p:,} frozen\n\n')

        f.write(f'TRAINING (ALL {len(train_dirs)} patients, {len(train_ds)} slices)\n')
        f.write(f'{"-"*60}\n')
        f.write(f'  Best train Mean Dice: {best_train_dice:.4f} (epoch {best_epoch})\n\n')

        f.write(f'TEST SET EVALUATION ({len(test_dirs)} patients, {len(test_ds)} slices)\n')
        f.write(f'{"-"*60}\n')
        f.write(f'  Mean Dice : {test_mean:.4f}\n')
        f.write(f'  RV  Dice  : {test_rv:.4f}\n')
        f.write(f'  MYO Dice  : {test_myo:.4f}\n')
        f.write(f'  LV  Dice  : {test_lv:.4f}\n\n')

        f.write(f'Training time: {elapsed/60:.1f} min\n')
        f.write(f'Checkpoint   : {ckpt_path}\n')
    print(f'  TXT   -> {txt_path}')

    print(f'\n  Model -> {ckpt_path}')
    print('\n  DONE.')


if __name__ == '__main__':
    main()
