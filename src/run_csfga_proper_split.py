#!/usr/bin/env python3
"""
K-Fold Cross-Validation for CSFGA-UNet with Proper Train/Val/Test Split
Cross-Structure Frequency-Guided Attention for Cardiac Segmentation
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import KFold, train_test_split
import nibabel as nib
import cv2
from tqdm import tqdm
from datetime import datetime
import json
from pathlib import Path

# Import CSFGA model
from model_csfga_unet_light import CSFGAUNetLight

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")


class ACDCDataset(Dataset):
    """ACDC dataset loader for proper k-fold split"""
    
    def __init__(self, patient_paths, augment=True, size=256):
        self.patient_paths = patient_paths
        self.augment = augment
        self.size = size
        self.samples = []
        
        for patient_path in patient_paths:
            # Find all ground truth files
            patient_name = os.path.basename(patient_path)
            gt_files = sorted([f for f in os.listdir(patient_path) if f.endswith('_gt.nii.gz')])
            
            for gt_file in gt_files:
                img_file = gt_file.replace('_gt.nii.gz', '.nii.gz')
                img_path = os.path.join(patient_path, img_file)
                gt_path = os.path.join(patient_path, gt_file)
                
                if not os.path.exists(img_path):
                    continue
                
                # Load to get number of slices
                try:
                    nib_img = nib.load(img_path)
                    n_slices = nib_img.shape[2]
                    
                    for slice_idx in range(n_slices):
                        self.samples.append({
                            'img_path': img_path,
                            'gt_path': gt_path,
                            'slice_idx': slice_idx,
                            'patient': patient_name
                        })
                except:
                    continue
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = sample['img_path']
        gt_path = sample['gt_path']
        slice_idx = sample['slice_idx']
        
        # Load image and GT
        nib_img = nib.load(img_path)
        nib_gt = nib.load(gt_path)
        
        img = nib_img.get_fdata()[:, :, slice_idx].astype(np.float32)
        gt = nib_gt.get_fdata()[:, :, slice_idx].astype(np.int64)
        
        # Normalize image
        img = (img - 0.147) / (0.224 + 1e-8)
        
        # Resize
        if img.shape != (self.size, self.size):
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
            gt = cv2.resize(gt, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        
        # Clip GT to valid range [0, 3]
        gt = np.clip(gt, 0, 3)
        
        # Add channel dimension
        img = np.expand_dims(img, axis=0)
        
        # Convert to tensor
        img = torch.from_numpy(img).float()
        gt = torch.from_numpy(gt).long()
        
        return img, gt


def compute_dice(pred, gt, num_classes=4):
    """Compute Dice score per class"""
    dice_scores = []
    pred = torch.argmax(pred, dim=1).cpu().numpy()
    gt = gt.cpu().numpy()
    
    for c in range(num_classes):
        pred_c = (pred == c).astype(np.float32)
        gt_c = (gt == c).astype(np.float32)
        
        intersection = np.sum(pred_c * gt_c)
        union = np.sum(pred_c) + np.sum(gt_c)
        
        if union == 0:
            dice = 1.0 if np.sum(gt_c) == 0 else 0.0
        else:
            dice = 2 * intersection / union
        
        dice_scores.append(dice)
    
    return dice_scores


def train_epoch(model, loader, optimizer, criterion, device):
    """Train one epoch"""
    model.train()
    total_loss = 0
    all_dice = [0, 0, 0, 0]
    
    pbar = tqdm(loader, desc="Training", leave=False)
    for img, gt in pbar:
        img = img.to(device)
        gt = gt.to(device)
        
        # Forward
        out = model(img)
        loss = criterion(out, gt)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Metrics
        total_loss += loss.item()
        dice = compute_dice(out, gt, num_classes=4)
        all_dice = [all_dice[i] + dice[i] for i in range(4)]
        
        pbar.set_postfix({'loss': loss.item():.4f})
    
    avg_loss = total_loss / len(loader)
    avg_dice = [d / len(loader) for d in all_dice]
    mean_dice = np.mean(avg_dice[1:])  # Exclude background
    
    return avg_loss, mean_dice, avg_dice


def val_epoch(model, loader, criterion, device):
    """Validation epoch"""
    model.eval()
    total_loss = 0
    all_dice = [0, 0, 0, 0]
    
    with torch.no_grad():
        pbar = tqdm(loader, desc="Validation", leave=False)
        for img, gt in pbar:
            img = img.to(device)
            gt = gt.to(device)
            
            out = model(img)
            loss = criterion(out, gt)
            
            total_loss += loss.item()
            dice = compute_dice(out, gt, num_classes=4)
            all_dice = [all_dice[i] + dice[i] for i in range(4)]
            
            pbar.set_postfix({'loss': loss.item():.4f})
    
    avg_loss = total_loss / len(loader)
    avg_dice = [d / len(loader) for d in all_dice]
    mean_dice = np.mean(avg_dice[1:])
    
    return avg_loss, mean_dice, avg_dice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', type=str, default='data/ACDC/database/training')
    parser.add_argument('--test_dir', type=str, default='data/ACDC/database/testing')
    parser.add_argument('--output_dir', type=str, default='weights/csfga_proper')
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Get patient directories from TRAINING set
    train_patients = sorted([d for d in os.listdir(args.train_dir) if d.startswith('patient')])
    train_paths = [os.path.join(args.train_dir, p) for p in train_patients]
    
    # Get patient directories from TEST set (completely held-out)
    test_patients = sorted([d for d in os.listdir(args.test_dir) if d.startswith('patient')])
    test_paths = [os.path.join(args.test_dir, p) for p in test_patients]
    
    print(f"\nTRAIN set: {len(train_patients)} patients")
    print(f"TEST set (held-out): {len(test_patients)} patients")
    print(f"Fold configuration: {args.n_folds}-fold cross-validation on TRAIN set")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}\n")
    
    # ========== PROPER SPLIT ==========
    # Use all 100 training patients for k-fold CV
    # Test set (50 patients) is completely held-out and used only for final evaluation
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=42)
    fold_results = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(train_paths)):
        print(f"\n{'='*70}")
        print(f"FOLD {fold_idx + 1}/{args.n_folds}")
        print(f"{'='*70}")
        
        # Get train and val patients for this fold (from TRAINING set only)
        fold_train_patients = [train_paths[i] for i in train_idx]
        fold_val_patients = [train_paths[i] for i in val_idx]
        
        fold_train_names = [os.path.basename(p) for p in fold_train_patients]
        fold_val_names = [os.path.basename(p) for p in fold_val_patients]
        
        print(f"Fold Train patients ({len(fold_train_patients)}): {fold_train_names}")
        print(f"Fold Val patients ({len(fold_val_patients)}): {fold_val_names}")
        print(f"TEST patients ({len(test_patients)}, held-out): {test_patients}")
        
        # Create datasets
        train_dataset = ACDCDataset(fold_train_patients, augment=True, size=256)
        val_dataset = ACDCDataset(fold_val_patients, augment=False, size=256)
        test_dataset = ACDCDataset(test_paths, augment=False, size=256)
        
        print(f"Fold Train samples: {len(train_dataset)}, Fold Val samples: {len(val_dataset)}, Test samples: {len(test_dataset)}")
        
        # Create dataloaders
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                                 num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                               num_workers=2, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                num_workers=2, pin_memory=True)
        
        # Create model
        model = CSFGAUNetLight(in_channels=1, n_classes=4, base=64, use_csfga=True).to(device)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"\nModel Parameters: {total_params:,} ({total_params/1e6:.2f}M)")
        
        # Optimizer and scheduler
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Training loop
        best_val_dice = 0
        best_model_path = os.path.join(args.output_dir, f'best_csfga_fold{fold_idx+1}.pt')
        
        for epoch in range(args.epochs):
            train_loss, train_dice, train_dice_per_class = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_dice, val_dice_per_class = val_epoch(model, val_loader, criterion, device)
            scheduler.step()
            
            # Save best model
            if val_dice > best_val_dice:
                best_val_dice = val_dice
                torch.save(model.state_dict(), best_model_path)
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d} | Train mDice: {train_dice:.4f} (RV:{train_dice_per_class[1]:.4f} MYO:{train_dice_per_class[2]:.4f} LV:{train_dice_per_class[3]:.4f}) | "
                      f"Val mDice: {val_dice:.4f} (RV:{val_dice_per_class[1]:.4f} MYO:{val_dice_per_class[2]:.4f} LV:{val_dice_per_class[3]:.4f})")
        
        # Evaluate on TEST set with best model
        model.load_state_dict(torch.load(best_model_path))
        test_loss, test_dice, test_dice_per_class = val_epoch(model, test_loader, criterion, device)
        
        print(f"\n{'='*70}")
        print(f"FOLD {fold_idx + 1} RESULTS")
        print(f"{'='*70}")
        print(f"Best Val mDice: {best_val_dice:.4f}")
        print(f"Test mDice:     {test_dice:.4f} (RV:{test_dice_per_class[1]:.4f} MYO:{test_dice_per_class[2]:.4f} LV:{test_dice_per_class[3]:.4f})")
        
        fold_results.append({
            'fold': fold_idx + 1,
            'best_val_dice': best_val_dice,
            'test_dice': test_dice,
            'test_dice_rv': test_dice_per_class[1],
            'test_dice_myo': test_dice_per_class[2],
            'test_dice_lv': test_dice_per_class[3],
        })
    
    # Save final results
    results_file = os.path.join(args.output_dir, 'results_proper_split.json')
    with open(results_file, 'w') as f:
        json.dump(fold_results, f, indent=2)
    
    # Print summary
    print(f"\n{'='*70}")
    print("FINAL SUMMARY - OFFICIAL ACDC TRAIN/TEST SPLIT")
    print(f"{'='*70}")
    print(f"Train set (100 patients): 5-fold CV with 80/20 train/val per fold")
    print(f"Test set (50 patients): Completely held-out, ACDC official test set")
    print()
    
    test_dices = [r['test_dice'] for r in fold_results]
    print(f"Mean Test mDice across 5 folds: {np.mean(test_dices):.4f} ± {np.std(test_dices):.4f}")
    
    for r in fold_results:
        print(f"  Fold {r['fold']}: Val={r['best_val_dice']:.4f}, Test={r['test_dice']:.4f}")
    
    print(f"\nResults saved to: {results_file}")


if __name__ == '__main__':
    main()
