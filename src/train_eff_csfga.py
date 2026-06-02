#!/usr/bin/env python3
"""
Train EfficientNet + CSFGA Hybrid Model
Two versions:
1. From scratch (no pretrained weights)
2. With pretrained EfficientNet weights

Uses ACDC training data for training and testing data for evaluation.
100 epochs each with best model saving.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import glob
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import cv2
import json
from datetime import datetime

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
print(f"Training started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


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
        img_path, gt_path, slice_idx = self.samples[idx]
        
        img_nib = nib.load(img_path)
        gt_nib = nib.load(gt_path)
        
        img_data = img_nib.get_fdata()[:, :, slice_idx].astype(np.float32)
        gt_data = gt_nib.get_fdata()[:, :, slice_idx].astype(np.int64)
        
        # Normalize to [-1, 1]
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
            if np.random.rand() > 0.8:
                img_data = np.flip(img_data, axis=0).copy()
                gt_data = np.flip(gt_data, axis=0).copy()
            k = np.random.randint(0, 4)
            if k > 0:
                img_data = np.rot90(img_data, k).copy()
                gt_data = np.rot90(gt_data, k).copy()
            if np.random.rand() > 0.5:
                img_data = img_data * (0.9 + 0.2 * np.random.rand())
                img_data = img_data + (np.random.rand() - 0.5) * 0.2
        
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


def train_model(model, train_loader, val_loader, n_epochs, lr, save_path, model_name):
    """Train a model and return best validation dice"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)
    
    best_dice = 0.0
    best_epoch = 0
    history = []
    
    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"{model_name} Epoch {epoch:03d}/{n_epochs}", leave=False)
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
        rv_dice = val_dice[1]
        myo_dice = val_dice[2]
        lv_dice = val_dice[3]
        mean_dice = (rv_dice + myo_dice + lv_dice) / 3
        
        history.append({
            'epoch': epoch,
            'loss': avg_loss,
            'rv': rv_dice,
            'myo': myo_dice,
            'lv': lv_dice,
            'mean': mean_dice
        })
        
        print(f'{model_name} Epoch {epoch:03d}  Loss={avg_loss:.4f}  '
              f'RV={rv_dice:.4f} MYO={myo_dice:.4f} LV={lv_dice:.4f}  Mean={mean_dice:.4f}')
        
        if mean_dice > best_dice:
            best_dice = mean_dice
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_dice': best_dice,
                'val_dice': val_dice
            }, save_path)
            print(f'  -> New best! Saved to {save_path}')
    
    return best_dice, best_epoch, history


def main():
    print("="*80)
    print("TRAINING EfficientNet + CSFGA HYBRID MODEL")
    print("="*80)
    
    train_dir = 'data/ACDC/database/training'
    test_dir = 'data/ACDC/database/testing'
    
    # Get all training patients
    train_patients = sorted([os.path.join(train_dir, d) for d in os.listdir(train_dir) 
                            if d.startswith('patient')])
    
    # Split training into train/val (90/10)
    np.random.seed(42)
    np.random.shuffle(train_patients)
    n_val = 10
    val_patients = train_patients[:n_val]
    train_patients_list = train_patients[n_val:]
    
    print(f"Training patients: {len(train_patients_list)}")
    print(f"Validation patients: {len(val_patients)}")
    
    # Create datasets
    train_dataset = ACDCNiftiDataset(train_patients_list, augment=True)
    val_dataset = ACDCNiftiDataset(val_patients, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    # Test dataset (official ACDC test set)
    test_patients = sorted([os.path.join(test_dir, d) for d in os.listdir(test_dir) 
                           if d.startswith('patient')])
    test_dataset = ACDCNiftiDataset(test_patients, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    print(f"Test patients: {len(test_patients)}")
    
    all_results = {}
    
    # Import model
    from model_eff_csfga import EffCSFGAUNet
    
    # ========================================
    # 1. TRAIN FROM SCRATCH (No pretrained weights)
    # ========================================
    print("\n" + "="*80)
    print("1. TRAINING: EfficientNet+CSFGA (SCRATCH - No Pretrained Weights)")
    print("="*80)
    
    model_scratch = EffCSFGAUNet(n_classes=4, base=64, dropout=0.1, pretrained=False, use_csfga=True).to(device)
    total_params = sum(p.numel() for p in model_scratch.parameters())
    print(f"Total parameters: {total_params:,}")
    
    best_val_scratch, best_ep_scratch, history_scratch = train_model(
        model_scratch, train_loader, val_loader, 
        n_epochs=100, lr=1e-3, 
        save_path='best_eff_csfga_scratch.pt',
        model_name='Eff+CSFGA-Scratch'
    )
    
    # Test evaluation for scratch model
    print("\n--- Evaluating SCRATCH model on ACDC Test Set ---")
    checkpoint = torch.load('best_eff_csfga_scratch.pt', map_location=device, weights_only=False)
    model_scratch.load_state_dict(checkpoint['model_state_dict'])
    test_dice_scratch = evaluate_model(model_scratch, test_loader, "Testing Eff+CSFGA-Scratch")
    test_mean_scratch = (test_dice_scratch[1] + test_dice_scratch[2] + test_dice_scratch[3]) / 3
    
    all_results['EfficientNet+CSFGA_scratch'] = {
        'mean_dice': test_mean_scratch,
        'rv': test_dice_scratch[1],
        'myo': test_dice_scratch[2],
        'lv': test_dice_scratch[3],
        'best_val_dice': best_val_scratch,
        'best_epoch': best_ep_scratch
    }
    
    print(f"\n*** EfficientNet+CSFGA (SCRATCH) TEST SCORE: {test_mean_scratch:.4f} ***")
    print(f"    RV={test_dice_scratch[1]:.4f}  MYO={test_dice_scratch[2]:.4f}  LV={test_dice_scratch[3]:.4f}")
    
    # Cleanup
    del model_scratch
    torch.cuda.empty_cache()
    
    # ========================================
    # 2. TRAIN WITH PRETRAINED WEIGHTS
    # ========================================
    print("\n" + "="*80)
    print("2. TRAINING: EfficientNet+CSFGA (PRETRAINED Weights)")
    print("="*80)
    
    model_pretrained = EffCSFGAUNet(n_classes=4, base=64, dropout=0.1, pretrained=True, use_csfga=True).to(device)
    total_params = sum(p.numel() for p in model_pretrained.parameters())
    print(f"Total parameters: {total_params:,}")
    
    best_val_pretrained, best_ep_pretrained, history_pretrained = train_model(
        model_pretrained, train_loader, val_loader, 
        n_epochs=100, lr=1e-3, 
        save_path='best_eff_csfga_pretrained.pt',
        model_name='Eff+CSFGA-Pretrained'
    )
    
    # Test evaluation for pretrained model
    print("\n--- Evaluating PRETRAINED model on ACDC Test Set ---")
    checkpoint = torch.load('best_eff_csfga_pretrained.pt', map_location=device, weights_only=False)
    model_pretrained.load_state_dict(checkpoint['model_state_dict'])
    test_dice_pretrained = evaluate_model(model_pretrained, test_loader, "Testing Eff+CSFGA-Pretrained")
    test_mean_pretrained = (test_dice_pretrained[1] + test_dice_pretrained[2] + test_dice_pretrained[3]) / 3
    
    all_results['EfficientNet+CSFGA_pretrained'] = {
        'mean_dice': test_mean_pretrained,
        'rv': test_dice_pretrained[1],
        'myo': test_dice_pretrained[2],
        'lv': test_dice_pretrained[3],
        'best_val_dice': best_val_pretrained,
        'best_epoch': best_ep_pretrained
    }
    
    print(f"\n*** EfficientNet+CSFGA (PRETRAINED) TEST SCORE: {test_mean_pretrained:.4f} ***")
    print(f"    RV={test_dice_pretrained[1]:.4f}  MYO={test_dice_pretrained[2]:.4f}  LV={test_dice_pretrained[3]:.4f}")
    
    # ========================================
    # SAVE ALL RESULTS
    # ========================================
    with open('eff_csfga_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Save training history
    with open('eff_csfga_history.json', 'w') as f:
        json.dump({
            'scratch': history_scratch,
            'pretrained': history_pretrained
        }, f, indent=2)
    
    print("\n" + "="*80)
    print("FINAL TEST RESULTS - EfficientNet + CSFGA Models (ACDC Test Set - 50 patients)")
    print("="*80)
    
    print(f"\n{'Model':<45} {'Mean Dice':>12} {'RV':>10} {'MYO':>10} {'LV':>10}")
    print("-"*87)
    
    for model_name, r in all_results.items():
        print(f"{model_name:<45} {r['mean_dice']:>12.4f} {r['rv']:>10.4f} {r['myo']:>10.4f} {r['lv']:>10.4f}")
    
    print("-"*87)
    
    # Compare with baseline
    print("\n" + "="*80)
    print("COMPARISON WITH BASELINE MODELS")
    print("="*80)
    
    baseline_results = [
        ('Attention U-Net (baseline)', 0.9118, 0.9041, 0.8856, 0.9456),
        ('EfficientNet+Attn (pretrained)', 0.9059, 0.9111, 0.8770, 0.9297),
        ('EfficientNet-Only (scratch)', 0.9019, 0.8893, 0.8746, 0.9417),
        ('EfficientNet+Attn (scratch)', 0.9003, 0.8963, 0.8675, 0.9371),
        ('nnU-Net', 0.8991, 0.8943, 0.8649, 0.9382),
        ('3D ResUNet', 0.8719, 0.8761, 0.8218, 0.9177),
    ]
    
    print(f"\n{'Model':<45} {'Mean Dice':>12} {'RV':>10} {'MYO':>10} {'LV':>10}")
    print("-"*87)
    
    for name, mean, rv, myo, lv in baseline_results:
        print(f"{name:<45} {mean:>12.4f} {rv:>10.4f} {myo:>10.4f} {lv:>10.4f}")
    
    print("-"*87)
    print(f"{'EfficientNet+CSFGA (scratch)':<45} {test_mean_scratch:>12.4f} {test_dice_scratch[1]:>10.4f} {test_dice_scratch[2]:>10.4f} {test_dice_scratch[3]:>10.4f}")
    print(f"{'EfficientNet+CSFGA (pretrained)':<45} {test_mean_pretrained:>12.4f} {test_dice_pretrained[1]:>10.4f} {test_dice_pretrained[2]:>10.4f} {test_dice_pretrained[3]:>10.4f}")
    print("-"*87)
    
    print("\nResults saved to: eff_csfga_results.json")
    print("Training history saved to: eff_csfga_history.json")
    print("Models saved to: best_eff_csfga_scratch.pt, best_eff_csfga_pretrained.pt")
    print(f"\nTraining completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == '__main__':
    main()
