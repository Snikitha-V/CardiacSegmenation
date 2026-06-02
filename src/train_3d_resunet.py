#!/usr/bin/env python3
"""
Train 3D ResUNet on ACDC dataset using full 3D volumes
Properly processes volumetric data for 3D convolutions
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
import json

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")


class ACDCVolumeDataset(Dataset):
    """Dataset that loads full 3D volumes from ACDC NIfTI files"""
    
    def __init__(self, patient_dirs, target_shape=(16, 128, 128), augment=True):
        """
        Args:
            patient_dirs: List of patient directories
            target_shape: (depth, height, width) for resizing volumes
            augment: Whether to apply augmentation
        """
        self.target_shape = target_shape
        self.augment = augment
        self.samples = []  # (img_path, gt_path) pairs
        
        for pdir in patient_dirs:
            gt_files = sorted(glob.glob(os.path.join(pdir, '*_gt.nii.gz')))
            for gt_path in gt_files:
                img_path = gt_path.replace('_gt.nii.gz', '.nii.gz')
                if os.path.exists(img_path):
                    self.samples.append((img_path, gt_path))
        
        print(f'Loaded {len(self.samples)} volumes from {len(patient_dirs)} patients')
    
    def __len__(self):
        return len(self.samples)
    
    def resize_volume(self, volume, target_shape, is_label=False):
        """Resize 3D volume to target shape"""
        # Convert to tensor for interpolation
        vol_tensor = torch.from_numpy(volume).float().unsqueeze(0).unsqueeze(0)  # [1, 1, D, H, W]
        
        mode = 'nearest' if is_label else 'trilinear'
        align = None if is_label else False
        
        resized = F.interpolate(vol_tensor, size=target_shape, mode=mode, align_corners=align)
        return resized.squeeze().numpy()
    
    def __getitem__(self, idx):
        img_path, gt_path = self.samples[idx]
        
        # Load NIfTI volumes
        img_nib = nib.load(img_path)
        gt_nib = nib.load(gt_path)
        
        img_data = img_nib.get_fdata().astype(np.float32)  # [H, W, D]
        gt_data = gt_nib.get_fdata().astype(np.int64)
        
        # Transpose to [D, H, W] for PyTorch
        img_data = np.transpose(img_data, (2, 0, 1))
        gt_data = np.transpose(gt_data, (2, 0, 1))
        
        # Normalize image to [0, 1]
        img_data = img_data - img_data.min()
        if img_data.max() > 0:
            img_data = img_data / img_data.max()
        
        # Clip labels to valid range
        gt_data = np.clip(gt_data, 0, 3)
        
        # Resize to target shape
        img_data = self.resize_volume(img_data, self.target_shape, is_label=False)
        gt_data = self.resize_volume(gt_data, self.target_shape, is_label=True).astype(np.int64)
        
        # Data augmentation
        if self.augment:
            # Random flip along each axis
            if np.random.rand() > 0.5:
                img_data = np.flip(img_data, axis=2).copy()  # Flip W
                gt_data = np.flip(gt_data, axis=2).copy()
            if np.random.rand() > 0.5:
                img_data = np.flip(img_data, axis=1).copy()  # Flip H
                gt_data = np.flip(gt_data, axis=1).copy()
            # Intensity augmentation
            if np.random.rand() > 0.5:
                img_data = img_data * (0.9 + 0.2 * np.random.rand())
                img_data = np.clip(img_data, 0, 1)
        
        # Convert to tensors: [C, D, H, W]
        img_tensor = torch.from_numpy(img_data).float().unsqueeze(0)
        gt_tensor = torch.from_numpy(gt_data).long()
        
        return img_tensor, gt_tensor


def dice_loss_3d(pred, tgt, smooth=1.0):
    """Dice loss for 3D segmentation"""
    pred = F.softmax(pred, dim=1)
    tgt = torch.clamp(tgt, 0, 3)
    tgt_oh = F.one_hot(tgt, num_classes=4).permute(0, 4, 1, 2, 3).float()  # [B, C, D, H, W]
    
    inter = (pred * tgt_oh).sum(dim=(2, 3, 4))
    union = pred.sum(dim=(2, 3, 4)) + tgt_oh.sum(dim=(2, 3, 4))
    
    dice = (2.0 * inter + smooth) / (union + smooth)
    return 1.0 - dice.mean()


def compute_dice_per_class_3d(pred, gt, num_classes=4):
    """Compute per-class Dice scores for 3D volumes"""
    pred = torch.argmax(pred, dim=1)
    dice_scores = {}
    
    for c in range(1, num_classes):  # Skip background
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
    """Evaluate model on 3D volumes"""
    model.eval()
    all_dice = {1: [], 2: [], 3: []}
    
    with torch.no_grad():
        for img, gt in tqdm(dataloader, desc=desc, leave=False):
            img = img.to(device)
            gt = gt.to(device)
            
            out = model(img)
            dice = compute_dice_per_class_3d(out, gt)
            
            for c in [1, 2, 3]:
                all_dice[c].append(dice[c])
    
    return {c: np.mean(v) if len(v) > 0 else 0.0 for c, v in all_dice.items()}


def train_model(model, train_loader, val_loader, n_epochs, lr, save_path, model_name):
    """Train 3D model and return best validation dice"""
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
            
            loss = dice_loss_3d(out, gt) + 0.5 * F.cross_entropy(out, gt)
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
        
        print(f'{model_name} Epoch {epoch:03d}  Loss={avg_loss:.4f}  '
              f'RV={rv_dice:.4f} MYO={myo_dice:.4f} LV={lv_dice:.4f}  Mean={mean_dice:.4f}')
        
        if mean_dice > best_dice:
            best_dice = mean_dice
            best_epoch = epoch
            torch.save(model.state_dict(), save_path)
            print(f'  -> New best! Saved to {save_path}')
    
    return best_dice, best_epoch


def main():
    print("="*70)
    print("TRAINING 3D ResUNet ON ACDC VOLUMETRIC DATA")
    print("="*70)
    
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
    
    # 3D volume shape: (depth=16, height=128, width=128)
    # Using 16 slices per volume, resized to 128x128 for memory efficiency
    target_shape = (16, 128, 128)
    
    # Create datasets
    train_dataset = ACDCVolumeDataset(train_patients_list, target_shape=target_shape, augment=True)
    val_dataset = ACDCVolumeDataset(val_patients, target_shape=target_shape, augment=False)
    
    # Smaller batch size for 3D (memory intensive)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=0)
    
    # Test dataset
    test_patients = sorted([os.path.join(test_dir, d) for d in os.listdir(test_dir) 
                           if d.startswith('patient')])
    test_dataset = ACDCVolumeDataset(test_patients, target_shape=target_shape, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False, num_workers=0)
    
    print(f"Test patients: {len(test_patients)}")
    print(f"Volume shape: {target_shape} (Depth x Height x Width)")
    
    # ========== Train 3D ResUNet ==========
    print("\n" + "="*70)
    print("TRAINING: 3D ResUNet (Full Volumetric Processing)")
    print("="*70)
    
    from model_resunet3d import ResUNet3D
    
    # Use lighter version to fit in memory
    model = ResUNet3D(in_channels=1, num_classes=4, base_filters=32).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    best_val, best_ep = train_model(
        model, train_loader, val_loader, 
        n_epochs=100, lr=1e-3, 
        save_path='best_resunet3d_acdc.pt',
        model_name='ResUNet3D'
    )
    
    # Test evaluation
    print("\n" + "="*70)
    print("EVALUATING ON ACDC TEST SET (50 patients)")
    print("="*70)
    
    model.load_state_dict(torch.load('best_resunet3d_acdc.pt', map_location=device, weights_only=False))
    test_dice = evaluate_model(model, test_loader, "Testing ResUNet3D")
    test_mean = (test_dice[1] + test_dice[2] + test_dice[3]) / 3
    
    results = {
        'ResUNet3D': {
            'mean_dice': test_mean,
            'rv': test_dice[1],
            'myo': test_dice[2],
            'lv': test_dice[3],
            'best_val_dice': best_val,
            'best_epoch': best_ep
        }
    }
    
    print("\n" + "="*70)
    print("FINAL TEST RESULTS - 3D ResUNet")
    print("="*70)
    print(f"\n*** 3D ResUNet TEST SCORE: {test_mean:.4f} ***")
    print(f"    RV  (Right Ventricle):  {test_dice[1]:.4f}")
    print(f"    MYO (Myocardium):       {test_dice[2]:.4f}")
    print(f"    LV  (Left Ventricle):   {test_dice[3]:.4f}")
    print(f"\n    Best validation epoch: {best_ep}")
    print(f"    Best validation dice:  {best_val:.4f}")
    
    # Save results
    with open('resunet3d_test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\nResults saved to: resunet3d_test_results.json")
    print("Model saved to: best_resunet3d_acdc.pt")
    
    # Print summary table
    print("\n" + "="*70)
    print("COMPLETE RESULTS SUMMARY (All 6 Models)")
    print("="*70)
    print(f"\n{'Model':<40} {'Mean Dice':>12} {'RV':>10} {'MYO':>10} {'LV':>10}")
    print("-"*82)
    
    # Previous results
    prev_results = [
        ('Attention U-Net', 0.9118, 0.9041, 0.8856, 0.9456),
        ('EfficientNet+Attn (pretrained)', 0.9059, 0.9111, 0.8770, 0.9297),
        ('EfficientNet-Only (scratch)', 0.9019, 0.8893, 0.8746, 0.9417),
        ('EfficientNet+Attn (scratch)', 0.9003, 0.8963, 0.8675, 0.9371),
        ('nnU-Net', 0.8991, 0.8943, 0.8649, 0.9382),
    ]
    
    for name, mean, rv, myo, lv in prev_results:
        print(f"{name:<40} {mean:>12.4f} {rv:>10.4f} {myo:>10.4f} {lv:>10.4f}")
    
    # Add 3D ResUNet result
    print(f"{'3D ResUNet':<40} {test_mean:>12.4f} {test_dice[1]:>10.4f} {test_dice[2]:>10.4f} {test_dice[3]:>10.4f}")
    print("-"*82)


if __name__ == '__main__':
    main()
