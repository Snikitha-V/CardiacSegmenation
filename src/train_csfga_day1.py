#!/usr/bin/env python3
"""
DAY 1: Train CSFGA with Residual + Shut-off path

EXACT INSTRUCTIONS FROM PROMPT:
1. Add residual + shut-off path (return x_skip + 0.01 * out)
2. Train ONE epoch first - if loss explodes, lower 0.01 → 0.001
3. Goal: make module IDENTITY at init so LV can't drop

Success criteria:
- LV should stay ≥ 0.9430 (within 0.3% of baseline 0.9456)
- RV or MYO should improve by ≥ 0.5%
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import sys
import glob
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import json

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Baseline scores to compare against
BASELINE = {
    'model': 'Attention U-Net (baseline)',
    'mean_dice': 0.9118,
    'rv': 0.9041,
    'myo': 0.8856,
    'lv': 0.9456
}


class ACDCNiftiDataset(Dataset):
    """Dataset that loads directly from ACDC NIfTI files"""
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
                gt_nib = nib.load(gt_path)
                n_slices = gt_nib.shape[2]
                for s in range(n_slices):
                    self.samples.append((img_path, gt_path, s))
        
        print(f'Loaded {len(self.samples)} slices from {len(patient_dirs)} patients')
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        import cv2
        img_path, gt_path, slice_idx = self.samples[idx]
        
        img_nib = nib.load(img_path)
        gt_nib = nib.load(gt_path)
        
        img_data = img_nib.get_fdata()[:, :, slice_idx].astype(np.float32)
        gt_data = gt_nib.get_fdata()[:, :, slice_idx].astype(np.int64)
        
        # Normalize
        img_data = img_data - img_data.min()
        if img_data.max() > 0:
            img_data = img_data / img_data.max()
        img_data = (img_data - 0.5) / 0.5
        
        gt_data = np.clip(gt_data, 0, 3)
        
        img_data = cv2.resize(img_data, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        gt_data = cv2.resize(gt_data.astype(np.float32), (self.size, self.size), 
                            interpolation=cv2.INTER_NEAREST).astype(np.int64)
        
        if self.augment:
            if np.random.rand() > 0.5:
                img_data = np.flip(img_data, axis=1).copy()
                gt_data = np.flip(gt_data, axis=1).copy()
        
        img_tensor = torch.from_numpy(img_data).float().unsqueeze(0)
        gt_tensor = torch.from_numpy(gt_data).long()
        
        return img_tensor, gt_tensor


def dice_loss(pred, tgt, smooth=1.0):
    pred = F.softmax(pred, dim=1)
    tgt = torch.clamp(tgt, 0, 3)
    tgt_oh = F.one_hot(tgt, num_classes=4).permute(0, 3, 1, 2).float()
    inter = (pred * tgt_oh).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + tgt_oh.sum(dim=(2, 3))
    dice = (2.0 * inter + smooth) / (union + smooth)
    return 1.0 - dice.mean()


def compute_dice_per_class(pred, gt, num_classes=4):
    pred = torch.argmax(pred, dim=1)
    dice_scores = {}
    for c in range(1, num_classes):
        pred_c = (pred == c).float()
        gt_c = (gt == c).float()
        inter = (pred_c * gt_c).sum()
        union = pred_c.sum() + gt_c.sum()
        if union > 0:
            dice_scores[c] = (2 * inter / union).item()
        else:
            dice_scores[c] = 1.0 if gt_c.sum() == 0 else 0.0
    return dice_scores


def evaluate_model(model, dataloader, desc="Evaluating"):
    model.eval()
    all_dice = {1: [], 2: [], 3: []}
    with torch.no_grad():
        for img, gt in tqdm(dataloader, desc=desc, leave=False):
            img = img.to(device)
            gt = gt.to(device)
            out = model(img)
            dice = compute_dice_per_class(out, gt)
            for c in [1, 2, 3]:
                all_dice[c].append(dice[c])
    return {c: np.mean(v) if len(v) > 0 else 0.0 for c, v in all_dice.items()}


def train_one_epoch(model, train_loader, optimizer):
    """Train exactly ONE epoch and return average loss"""
    model.train()
    total_loss = 0.0
    loss_values = []
    
    pbar = tqdm(train_loader, desc="Epoch 1 (checking for loss explosion)")
    for img, gt in pbar:
        img = img.to(device)
        gt = gt.to(device)
        
        optimizer.zero_grad()
        out = model(img)
        
        loss = dice_loss(out, gt) + 0.5 * F.cross_entropy(out, gt)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        loss_val = loss.item()
        total_loss += loss_val
        loss_values.append(loss_val)
        pbar.set_postfix({'loss': f'{loss_val:.4f}'})
        
        # Check for loss explosion (NaN or very high)
        if np.isnan(loss_val) or loss_val > 10.0:
            return None, loss_values  # Signal explosion
    
    return total_loss / len(train_loader), loss_values


def train_full(model, train_loader, val_loader, test_loader, n_epochs, lr, save_path, model_name):
    """Full training with validation"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)
    
    best_dice = 0.0
    best_epoch = 0
    
    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"{model_name} Epoch {epoch:03d}", leave=False)
        for img, gt in pbar:
            img = img.to(device)
            gt = gt.to(device)
            
            optimizer.zero_grad()
            out = model(img)
            
            loss = dice_loss(out, gt) + 0.5 * F.cross_entropy(out, gt)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        scheduler.step()
        avg_loss = train_loss / len(train_loader)
        
        # Validation
        val_dice = evaluate_model(model, val_loader, "Validating")
        rv, myo, lv = val_dice[1], val_dice[2], val_dice[3]
        mean_dice = (rv + myo + lv) / 3
        
        print(f'{model_name} Epoch {epoch:03d}  Loss={avg_loss:.4f}  '
              f'RV={rv:.4f} MYO={myo:.4f} LV={lv:.4f}  Mean={mean_dice:.4f}')
        
        if mean_dice > best_dice:
            best_dice = mean_dice
            best_epoch = epoch
            torch.save(model.state_dict(), save_path)
            print(f'  -> New best! Saved to {save_path}')
    
    # Final test evaluation
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=False))
    test_dice = evaluate_model(model, test_loader, "Testing")
    
    return {
        'rv': test_dice[1],
        'myo': test_dice[2],
        'lv': test_dice[3],
        'mean_dice': (test_dice[1] + test_dice[2] + test_dice[3]) / 3,
        'best_epoch': best_epoch,
        'best_val_dice': best_dice
    }


def check_success(results, baseline=BASELINE):
    """
    Check if results meet success criteria:
    - RV ≥ +0.5% improvement OR MYO ≥ +0.5% improvement
    - AND LV within 0.3% of baseline (≥ 0.9426)
    """
    rv_delta = (results['rv'] - baseline['rv']) * 100
    myo_delta = (results['myo'] - baseline['myo']) * 100
    lv_delta = (results['lv'] - baseline['lv']) * 100
    
    rv_improved = rv_delta >= 0.5
    myo_improved = myo_delta >= 0.5
    lv_stable = lv_delta >= -0.3
    
    success = (rv_improved or myo_improved) and lv_stable
    
    return {
        'success': success,
        'rv_delta': rv_delta,
        'myo_delta': myo_delta,
        'lv_delta': lv_delta,
        'rv_improved': rv_improved,
        'myo_improved': myo_improved,
        'lv_stable': lv_stable
    }


def main():
    print("=" * 70)
    print("DAY 1: CSFGA with Residual + Shut-off Path")
    print("=" * 70)
    print(f"\nBaseline (Attention U-Net):")
    print(f"  RV={BASELINE['rv']:.4f}  MYO={BASELINE['myo']:.4f}  LV={BASELINE['lv']:.4f}")
    print(f"\nSuccess criteria:")
    print(f"  - RV ≥ {BASELINE['rv'] + 0.005:.4f} OR MYO ≥ {BASELINE['myo'] + 0.005:.4f}")
    print(f"  - AND LV ≥ {BASELINE['lv'] - 0.003:.4f}")
    
    # Setup data
    train_dir = 'data/ACDC/database/training'
    test_dir = 'data/ACDC/database/testing'
    
    train_patients = sorted([os.path.join(train_dir, d) for d in os.listdir(train_dir) 
                            if d.startswith('patient')])
    np.random.seed(42)
    np.random.shuffle(train_patients)
    
    val_patients = train_patients[:10]
    train_patients_list = train_patients[10:]
    
    train_dataset = ACDCNiftiDataset(train_patients_list, augment=True)
    val_dataset = ACDCNiftiDataset(val_patients, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    test_patients = sorted([os.path.join(test_dir, d) for d in os.listdir(test_dir) 
                           if d.startswith('patient')])
    test_dataset = ACDCNiftiDataset(test_patients, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    # Import Day 1 model
    from model_csfga_day1 import CSFGAUNetDay1
    
    # ========== STEP 1: Try with init_scale=0.01 ==========
    print("\n" + "=" * 70)
    print("STEP 1: Testing init_scale=0.01 (train ONE epoch)")
    print("=" * 70)
    
    init_scale = 0.01
    model = CSFGAUNetDay1(in_channels=1, n_classes=4, base=64, init_scale=init_scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    avg_loss, loss_values = train_one_epoch(model, train_loader, optimizer)
    
    if avg_loss is None:
        print(f"\n*** LOSS EXPLODED with init_scale={init_scale}! ***")
        print("Trying init_scale=0.001...")
        
        # ========== STEP 2: Try with init_scale=0.001 ==========
        init_scale = 0.001
        model = CSFGAUNetDay1(in_channels=1, n_classes=4, base=64, init_scale=init_scale).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        
        avg_loss, loss_values = train_one_epoch(model, train_loader, optimizer)
        
        if avg_loss is None:
            print(f"\n*** LOSS STILL EXPLODED with init_scale={init_scale}! ***")
            print("Day 1 FAILED - need to investigate further")
            return
    
    print(f"\n✓ Loss stable with init_scale={init_scale}")
    print(f"  Average loss after epoch 1: {avg_loss:.4f}")
    
    # ========== STEP 3: Full training (50 epochs as per Day 2) ==========
    print("\n" + "=" * 70)
    print(f"STEP 2: Full training with init_scale={init_scale}")
    print("=" * 70)
    
    # Fresh model for full training
    model = CSFGAUNetDay1(in_channels=1, n_classes=4, base=64, init_scale=init_scale).to(device)
    
    results = train_full(
        model, train_loader, val_loader, test_loader,
        n_epochs=50, lr=1e-3,
        save_path='best_csfga_day1.pt',
        model_name=f'CSFGA-Day1 (scale={init_scale})'
    )
    
    # ========== Results ==========
    print("\n" + "=" * 70)
    print("DAY 1 RESULTS")
    print("=" * 70)
    
    print(f"\nTest Scores:")
    print(f"  RV:  {results['rv']:.4f}  (baseline: {BASELINE['rv']:.4f})")
    print(f"  MYO: {results['myo']:.4f}  (baseline: {BASELINE['myo']:.4f})")
    print(f"  LV:  {results['lv']:.4f}  (baseline: {BASELINE['lv']:.4f})")
    print(f"  Mean: {results['mean_dice']:.4f}  (baseline: {BASELINE['mean_dice']:.4f})")
    
    # Check success
    success_check = check_success(results)
    
    print(f"\nDeltas vs Baseline:")
    print(f"  RV:  {success_check['rv_delta']:+.2f}%  {'✓' if success_check['rv_improved'] else '✗'}")
    print(f"  MYO: {success_check['myo_delta']:+.2f}%  {'✓' if success_check['myo_improved'] else '✗'}")
    print(f"  LV:  {success_check['lv_delta']:+.2f}%  {'✓' if success_check['lv_stable'] else '✗'}")
    
    if success_check['success']:
        print(f"\n*** DAY 1: GREEN - SUCCESS! ***")
        print("Skip to Step 6 (write-up)")
    else:
        print(f"\n*** DAY 1: RED - Continue to Day 2 ***")
    
    # Save results
    day1_results = {
        'day': 1,
        'init_scale': init_scale,
        'results': results,
        'baseline': BASELINE,
        'success_check': success_check,
        'model_path': 'best_csfga_day1.pt'
    }
    
    with open('csfga_day1_results.json', 'w') as f:
        json.dump(day1_results, f, indent=2, default=str)
    
    print(f"\nResults saved to: csfga_day1_results.json")
    print(f"Model saved to: best_csfga_day1.pt")


if __name__ == '__main__':
    main()
