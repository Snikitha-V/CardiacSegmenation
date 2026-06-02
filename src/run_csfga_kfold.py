#!/usr/bin/env python3
"""
K-Fold Cross-Validation for CSFGA-UNet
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
from sklearn.model_selection import KFold
import nibabel as nib
from tqdm import tqdm
from datetime import datetime
import json
from pathlib import Path

# Import CSFGA model (lightweight version)
from model_csfga_unet_light import CSFGAUNetLight

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")


class ACDCDataset(Dataset):
    """ACDC dataset loader for patient-level k-fold"""
    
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
                    gt_nib = nib.load(gt_path)
                    n_slices = gt_nib.shape[2]
                    
                    for slice_idx in range(n_slices):
                        self.samples.append({
                            'img_path': img_path,
                            'gt_path': gt_path,
                            'slice': slice_idx,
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
        slice_idx = sample['slice']
        
        # Load NIfTI files
        img_nib = nib.load(img_path)
        gt_nib = nib.load(gt_path)
        
        img = img_nib.get_fdata()[:, :, slice_idx].astype(np.float32)
        gt = gt_nib.get_fdata()[:, :, slice_idx].astype(np.uint8)
        
        # Ensure GT is in range [0, 3]
        gt = np.clip(gt, 0, 3)
        
        # Resize
        import cv2
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        gt = cv2.resize(gt, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        
        # Normalize image
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        img = (img - 0.147) / (0.224 + 1e-8)
        
        # Convert to tensors
        img_tensor = torch.from_numpy(img).unsqueeze(0).float()
        gt_tensor = torch.from_numpy(np.clip(gt, 0, 3)).long()
        
        return img_tensor, gt_tensor


def dice_score(pred_mask, gt_mask, smooth=1.0):
    """Calculate Dice coefficient"""
    pred_flat = pred_mask.flatten()
    gt_flat = gt_mask.flatten()
    intersection = (pred_flat * gt_flat).sum()
    return (2.0 * intersection + smooth) / (pred_flat.sum() + gt_flat.sum() + smooth)


def compute_metrics(logits, gt_mask):
    """Compute Dice and mIoU per class"""
    pred_mask = torch.argmax(logits, dim=1)
    
    metrics = {}
    class_names = ['BG', 'RV', 'MYO', 'LV']
    
    for class_id in range(4):
        pred_class = (pred_mask == class_id).float()
        gt_class = (gt_mask == class_id).float()
        
        dice = dice_score(pred_class, gt_class)
        metrics[f'dice_{class_names[class_id]}'] = dice.item()
    
    # mDice
    dice_values = [metrics[f'dice_{class_names[i]}'] for i in range(1, 4)]  # Exclude BG
    metrics['dice_mean'] = np.mean(dice_values)
    
    return metrics, pred_mask


def train_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    total_dice = []
    
    pbar = tqdm(train_loader, desc='Training')
    for img, gt in pbar:
        img = img.to(device)
        gt = gt.to(device)
        
        # Forward
        logits = model(img)
        loss = criterion(logits, gt)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
        # Compute metrics
        with torch.no_grad():
            metrics, _ = compute_metrics(logits, gt)
            total_dice.append(metrics['dice_mean'])
        
        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'dice': f"{metrics['dice_mean']:.4f}"})
    
    return total_loss / len(train_loader), np.mean(total_dice)


@torch.no_grad()
def validate(model, val_loader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    all_metrics = {f'dice_{n}': [] for n in ['BG', 'RV', 'MYO', 'LV']}
    all_metrics['dice_mean'] = []
    
    pbar = tqdm(val_loader, desc='Validating')
    for img, gt in pbar:
        img = img.to(device)
        gt = gt.to(device)
        
        logits = model(img)
        loss = criterion(logits, gt)
        total_loss += loss.item()
        
        metrics, _ = compute_metrics(logits, gt)
        for key in all_metrics:
            all_metrics[key].append(metrics.get(key, 0))
        
        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'dice': f"{metrics['dice_mean']:.4f}"})
    
    avg_metrics = {k: np.mean(v) for k, v in all_metrics.items()}
    return total_loss / len(val_loader), avg_metrics


def run_kfold(args):
    """Run k-fold cross-validation"""
    
    # Setup paths
    data_dir = args.data_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # Get patient directories
    patients = sorted([d for d in os.listdir(data_dir) if d.startswith('patient')])
    patient_paths = [os.path.join(data_dir, p) for p in patients]
    
    print(f"\nFound {len(patients)} patients: {patients}")
    print(f"Fold configuration: {args.n_folds}-fold cross-validation")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}")
    
    # K-Fold setup
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=42)
    fold_results = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(patient_paths)):
        print(f"\n{'='*70}")
        print(f"FOLD {fold_idx + 1}/{args.n_folds}")
        print(f"{'='*70}")
        
        # Split data
        train_patients = [patient_paths[i] for i in train_idx]
        val_patients = [patient_paths[i] for i in val_idx]
        
        print(f"Train patients: {len(train_patients)}")
        print(f"Val patients: {len(val_patients)}")
        
        # Create datasets
        train_dataset = ACDCDataset(train_patients, augment=True, size=256)
        val_dataset = ACDCDataset(val_patients, augment=False, size=256)
        
        print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
        
        # Create dataloaders
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                                 num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                               num_workers=2, pin_memory=True)
        
        # Create model
        model = CSFGAUNetLight(in_channels=1, n_classes=4, base=64, use_csfga=True).to(device)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"\nModel Parameters: {total_params:,} ({total_params/1e6:.2f}M)")
        
        # Optimizer and scheduler
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Training loop
        best_val_dice = 0
        fold_history = {'train': [], 'val': []}
        
        for epoch in range(args.epochs):
            train_loss, train_dice = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_metrics = validate(model, val_loader, criterion, device)
            scheduler.step()
            
            fold_history['train'].append({
                'epoch': epoch + 1,
                'loss': train_loss,
                'dice': train_dice
            })
            fold_history['val'].append({
                'epoch': epoch + 1,
                'loss': val_loss,
                'metrics': val_metrics
            })
            
            val_dice = val_metrics['dice_mean']
            
            print(f"\nEpoch {epoch+1}/{args.epochs}")
            print(f"  Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            print(f"  Val Dice - BG: {val_metrics['dice_BG']:.4f}, "
                  f"RV: {val_metrics['dice_RV']:.4f}, "
                  f"MYO: {val_metrics['dice_MYO']:.4f}, "
                  f"LV: {val_metrics['dice_LV']:.4f}")
            print(f"  Val mDice: {val_dice:.4f}")
            
            # Save best model
            if val_dice > best_val_dice:
                best_val_dice = val_dice
                best_model_path = os.path.join(output_dir, f'best_csfga_fold{fold_idx+1}.pt')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state': model.state_dict(),
                    'val_dice': val_dice,
                    'metrics': val_metrics
                }, best_model_path)
                print(f"  ✓ Best model saved: {val_dice:.4f}")
        
        # Store fold results
        fold_results.append({
            'fold': fold_idx + 1,
            'best_val_dice': best_val_dice,
            'final_metrics': fold_history['val'][-1]['metrics'],
            'train_patients': len(train_patients),
            'val_patients': len(val_patients)
        })
        
        print(f"\nFold {fold_idx+1} Best Dice: {best_val_dice:.4f}")
    
    # Print summary
    print(f"\n{'='*70}")
    print(f"CROSS-VALIDATION SUMMARY")
    print(f"{'='*70}")
    
    all_dice = [r['best_val_dice'] for r in fold_results]
    
    print(f"\nPer-Fold Results:")
    for result in fold_results:
        print(f"  Fold {result['fold']}: {result['best_val_dice']:.4f}")
    
    print(f"\nMean Dice: {np.mean(all_dice):.4f} ± {np.std(all_dice):.4f}")
    
    # Save results
    results_file = os.path.join(output_dir, 'csfga_kfold_results.json')
    with open(results_file, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'model': 'CSFGA-UNet',
            'n_folds': args.n_folds,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'fold_results': fold_results,
            'mean_dice': float(np.mean(all_dice)),
            'std_dice': float(np.std(all_dice))
        }, f, indent=2)
    
    print(f"\nResults saved to: {results_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='K-Fold CV for CSFGA-UNet')
    parser.add_argument('--data_dir', type=str, default='data/ACDC/database/training',
                       help='Path to ACDC training data')
    parser.add_argument('--output_dir', type=str, default='weights/csfga',
                       help='Output directory for results')
    parser.add_argument('--n_folds', type=int, default=5, help='Number of folds')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    run_kfold(args)
