#!/usr/bin/env python3
"""
DAY 2: Train CSFGA with Learnable Wavelet (SoftWavelet)

EXACT INSTRUCTIONS FROM PROMPT:
1. Replace FFT with learnable wavelet (SoftWavelet)
2. Train 50 epochs with CosineAnnealingLR
3. Use lr=1e-3

Success criterion:
- RV ≥ 0.9000 OR MYO ≥ 0.8800 AND LV ≥ 0.9430 (non-inf)
- If green → go to step 6 (write-up)
- If red → continue to Day 3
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Baseline scores
BASELINE = {
    'model': 'Attention U-Net (baseline)',
    'mean_dice': 0.9118,
    'rv': 0.9041,
    'myo': 0.8856,
    'lv': 0.9456
}

# Day 2 success criteria from prompt
SUCCESS_CRITERIA = {
    'rv_threshold': 0.9000,
    'myo_threshold': 0.8800,
    'lv_threshold': 0.9430
}


class ACDCNiftiDataset(Dataset):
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


def train_with_cosine(model, train_loader, val_loader, test_loader, n_epochs, lr, save_path, model_name):
    """
    DAY 2: Train with CosineAnnealingLR as specified in prompt
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # DAY 2: Use CosineAnnealingLR as specified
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
        current_lr = scheduler.get_last_lr()[0]
        
        # Validation
        val_dice = evaluate_model(model, val_loader, "Validating")
        rv, myo, lv = val_dice[1], val_dice[2], val_dice[3]
        mean_dice = (rv + myo + lv) / 3
        
        print(f'{model_name} Epoch {epoch:03d}  Loss={avg_loss:.4f}  LR={current_lr:.6f}  '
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


def check_success_day2(results):
    """
    DAY 2 Success criterion from prompt:
    - RV ≥ 0.9000 OR MYO ≥ 0.8800
    - AND LV ≥ 0.9430 (non-inf)
    """
    rv_pass = results['rv'] >= SUCCESS_CRITERIA['rv_threshold']
    myo_pass = results['myo'] >= SUCCESS_CRITERIA['myo_threshold']
    lv_pass = results['lv'] >= SUCCESS_CRITERIA['lv_threshold']
    
    success = (rv_pass or myo_pass) and lv_pass
    
    return {
        'success': success,
        'rv_pass': rv_pass,
        'myo_pass': myo_pass,
        'lv_pass': lv_pass,
        'rv_value': results['rv'],
        'myo_value': results['myo'],
        'lv_value': results['lv']
    }


def main():
    print("=" * 70)
    print("DAY 2: CSFGA with Learnable Wavelet (SoftWavelet)")
    print("=" * 70)
    print(f"\nSuccess criteria (from prompt):")
    print(f"  - RV ≥ {SUCCESS_CRITERIA['rv_threshold']:.4f} OR MYO ≥ {SUCCESS_CRITERIA['myo_threshold']:.4f}")
    print(f"  - AND LV ≥ {SUCCESS_CRITERIA['lv_threshold']:.4f}")
    print(f"\nTraining: 50 epochs with CosineAnnealingLR, lr=1e-3")
    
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
    
    # Import Day 2 model
    from model_csfga_day2 import CSFGAUNetDay2
    
    print("\n" + "=" * 70)
    print("Training CSFGA-Day2 (Wavelet) with CosineAnnealingLR")
    print("=" * 70)
    
    model = CSFGAUNetDay2(in_channels=1, n_classes=4, base=64, init_scale=0.01).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {params:,}")
    
    results = train_with_cosine(
        model, train_loader, val_loader, test_loader,
        n_epochs=50, lr=1e-3,
        save_path='best_csfga_day2.pt',
        model_name='CSFGA-Day2 (Wavelet)'
    )
    
    # ========== Results ==========
    print("\n" + "=" * 70)
    print("DAY 2 RESULTS")
    print("=" * 70)
    
    print(f"\nTest Scores:")
    print(f"  RV:  {results['rv']:.4f}  (threshold: {SUCCESS_CRITERIA['rv_threshold']:.4f})")
    print(f"  MYO: {results['myo']:.4f}  (threshold: {SUCCESS_CRITERIA['myo_threshold']:.4f})")
    print(f"  LV:  {results['lv']:.4f}  (threshold: {SUCCESS_CRITERIA['lv_threshold']:.4f})")
    print(f"  Mean: {results['mean_dice']:.4f}")
    
    # Check success
    success_check = check_success_day2(results)
    
    print(f"\nSuccess Check:")
    print(f"  RV ≥ {SUCCESS_CRITERIA['rv_threshold']:.4f}:  {'✓ PASS' if success_check['rv_pass'] else '✗ FAIL'}")
    print(f"  MYO ≥ {SUCCESS_CRITERIA['myo_threshold']:.4f}: {'✓ PASS' if success_check['myo_pass'] else '✗ FAIL'}")
    print(f"  LV ≥ {SUCCESS_CRITERIA['lv_threshold']:.4f}:  {'✓ PASS' if success_check['lv_pass'] else '✗ FAIL'}")
    
    if success_check['success']:
        print(f"\n*** DAY 2: GREEN - SUCCESS! ***")
        print("Go to Step 6 (write-up)")
    else:
        print(f"\n*** DAY 2: RED - Continue to Day 3 ***")
    
    # Save results
    day2_results = {
        'day': 2,
        'modification': 'Replace FFT with SoftWavelet',
        'scheduler': 'CosineAnnealingLR',
        'lr': 1e-3,
        'epochs': 50,
        'results': results,
        'success_criteria': SUCCESS_CRITERIA,
        'success_check': success_check,
        'model_path': 'best_csfga_day2.pt'
    }
    
    with open('csfga_day2_results.json', 'w') as f:
        json.dump(day2_results, f, indent=2, default=str)
    
    print(f"\nResults saved to: csfga_day2_results.json")
    print(f"Model saved to: best_csfga_day2.pt")


if __name__ == '__main__':
    main()
