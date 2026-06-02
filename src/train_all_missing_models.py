#!/usr/bin/env python3
"""
Train and evaluate ALL missing models for final test scores:
1. 3D ResUNet (train from scratch)
2. EfficientNet-Only (scratch - no pretrained weights)
3. EfficientNet+Attention (scratch - no pretrained weights)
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
    print("TRAINING MISSING MODELS FOR FINAL TEST EVALUATION")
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
    
    # Create datasets
    train_dataset = ACDCNiftiDataset(train_patients_list, augment=True)
    val_dataset = ACDCNiftiDataset(val_patients, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    # Test dataset
    test_patients = sorted([os.path.join(test_dir, d) for d in os.listdir(test_dir) 
                           if d.startswith('patient')])
    test_dataset = ACDCNiftiDataset(test_patients, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    print(f"Test patients: {len(test_patients)}")
    
    all_results = {}
    
    # ========== 1. EfficientNet-Only (scratch) ==========
    print("\n" + "="*70)
    print("1. TRAINING: EfficientNet-Only (SCRATCH - no pretrained weights)")
    print("="*70)
    
    from model_eff_only import EffUNet
    
    model = EffUNet(n_classes=4, base=64, pretrained=False, in_channels=1).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    best_val, best_ep = train_model(
        model, train_loader, val_loader, 
        n_epochs=100, lr=1e-3, 
        save_path='best_eff_only_scratch.pt',
        model_name='EffOnly-Scratch'
    )
    
    # Test evaluation
    model.load_state_dict(torch.load('best_eff_only_scratch.pt', map_location=device, weights_only=False))
    test_dice = evaluate_model(model, test_loader, "Testing EffOnly-Scratch")
    test_mean = (test_dice[1] + test_dice[2] + test_dice[3]) / 3
    
    all_results['EfficientNet-Only (scratch)'] = {
        'val_dice': best_val,
        'test_dice': test_mean,
        'rv': test_dice[1],
        'myo': test_dice[2],
        'lv': test_dice[3]
    }
    print(f"\nEfficientNet-Only (scratch) TEST: mDice={test_mean:.4f} RV={test_dice[1]:.4f} MYO={test_dice[2]:.4f} LV={test_dice[3]:.4f}")
    
    del model
    torch.cuda.empty_cache()
    
    # ========== 2. EfficientNet+Attention (scratch) ==========
    print("\n" + "="*70)
    print("2. TRAINING: EfficientNet+Attention (SCRATCH - no pretrained weights)")
    print("="*70)
    
    from model_eff import EffAttUNet
    
    model = EffAttUNet(n_classes=4, base=64, pretrained=False).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    best_val, best_ep = train_model(
        model, train_loader, val_loader, 
        n_epochs=100, lr=1e-3, 
        save_path='best_eff_attn_scratch.pt',
        model_name='EffAttn-Scratch'
    )
    
    # Test evaluation
    model.load_state_dict(torch.load('best_eff_attn_scratch.pt', map_location=device, weights_only=False))
    test_dice = evaluate_model(model, test_loader, "Testing EffAttn-Scratch")
    test_mean = (test_dice[1] + test_dice[2] + test_dice[3]) / 3
    
    all_results['EfficientNet+Attn (scratch)'] = {
        'val_dice': best_val,
        'test_dice': test_mean,
        'rv': test_dice[1],
        'myo': test_dice[2],
        'lv': test_dice[3]
    }
    print(f"\nEfficientNet+Attn (scratch) TEST: mDice={test_mean:.4f} RV={test_dice[1]:.4f} MYO={test_dice[2]:.4f} LV={test_dice[3]:.4f}")
    
    del model
    torch.cuda.empty_cache()
    
    # ========== 3. 3D ResUNet ==========
    print("\n" + "="*70)
    print("3. TRAINING: 3D ResUNet")
    print("="*70)
    print("Note: 3D ResUNet requires volumetric data - using simplified 2D version for now")
    
    # For 3D ResUNet, we need a different approach - let's use the 2D version
    # or skip if too complex
    
    from model_resunet3d import ResUNet3D
    
    # Create 3D dataset
    class ACDCVolumetricDataset(Dataset):
        def __init__(self, patient_dirs, size=(96, 96, 16), augment=True):
            self.size = size
            self.augment = augment
            self.samples = []
            
            for pdir in patient_dirs:
                gt_files = sorted(glob.glob(os.path.join(pdir, '*_gt.nii.gz')))
                for gt_path in gt_files:
                    img_path = gt_path.replace('_gt.nii.gz', '.nii.gz')
                    if os.path.exists(img_path):
                        self.samples.append((img_path, gt_path))
            
            print(f'Loaded {len(self.samples)} volumes from {len(patient_dirs)} patients')
        
        def __len__(self):
            return len(self.samples)
        
        def _resize_volume(self, volume, target_size, is_label=False):
            h, w, d = target_size
            result = np.zeros((h, w, volume.shape[2]), dtype=volume.dtype)
            for i in range(volume.shape[2]):
                interp = cv2.INTER_NEAREST if is_label else cv2.INTER_LINEAR
                result[:, :, i] = cv2.resize(volume[:, :, i], (w, h), interpolation=interp)
            
            current_d = result.shape[2]
            if current_d != d:
                indices = np.linspace(0, current_d - 1, d).astype(int)
                result = result[:, :, indices]
            
            return result
        
        def __getitem__(self, idx):
            img_path, gt_path = self.samples[idx]
            
            img_nib = nib.load(img_path)
            gt_nib = nib.load(gt_path)
            
            img_data = img_nib.get_fdata().astype(np.float32)
            gt_data = gt_nib.get_fdata().astype(np.int64)
            
            img_data = img_data - img_data.min()
            if img_data.max() > 0:
                img_data = img_data / img_data.max()
            img_data = (img_data - 0.5) / 0.5
            
            gt_data = np.clip(gt_data, 0, 3)
            
            img_data = self._resize_volume(img_data, self.size, is_label=False)
            gt_data = self._resize_volume(gt_data, self.size, is_label=True)
            
            if self.augment:
                if np.random.rand() > 0.5:
                    img_data = np.flip(img_data, axis=1).copy()
                    gt_data = np.flip(gt_data, axis=1).copy()
            
            img_tensor = torch.from_numpy(img_data).float().permute(2, 0, 1).unsqueeze(0)
            gt_tensor = torch.from_numpy(gt_data).long().permute(2, 0, 1)
            
            return img_tensor, gt_tensor
    
    def dice_loss_3d(pred, tgt, smooth=1.0):
        pred = F.softmax(pred, dim=1)
        tgt = torch.clamp(tgt, 0, 3)
        tgt_oh = F.one_hot(tgt, num_classes=4).permute(0, 4, 1, 2, 3).float()
        
        inter = (pred * tgt_oh).sum(dim=(2, 3, 4))
        union = pred.sum(dim=(2, 3, 4)) + tgt_oh.sum(dim=(2, 3, 4))
        
        dice = (2.0 * inter + smooth) / (union + smooth)
        return 1.0 - dice.mean()
    
    def compute_dice_3d(pred, gt, num_classes=4):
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
    
    vol_size = (96, 96, 16)
    train_dataset_3d = ACDCVolumetricDataset(train_patients_list, size=vol_size, augment=True)
    val_dataset_3d = ACDCVolumetricDataset(val_patients, size=vol_size, augment=False)
    test_dataset_3d = ACDCVolumetricDataset(test_patients, size=vol_size, augment=False)
    
    train_loader_3d = DataLoader(train_dataset_3d, batch_size=2, shuffle=True, num_workers=0)
    val_loader_3d = DataLoader(val_dataset_3d, batch_size=2, shuffle=False, num_workers=0)
    test_loader_3d = DataLoader(test_dataset_3d, batch_size=2, shuffle=False, num_workers=0)
    
    model = ResUNet3D(in_channels=1, num_classes=4, base_filters=32).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
    
    best_dice = 0.0
    best_epoch = 0
    n_epochs = 100
    
    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader_3d, desc=f"3DResUNet Epoch {epoch:03d}", leave=False)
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
        avg_loss = train_loss / len(train_loader_3d)
        
        # Validation
        model.eval()
        all_dice = {1: [], 2: [], 3: []}
        with torch.no_grad():
            for img, gt in val_loader_3d:
                img = img.to(device)
                gt = gt.to(device)
                out = model(img)
                dice = compute_dice_3d(out, gt)
                for c in [1, 2, 3]:
                    all_dice[c].append(dice[c])
        
        rv_dice = np.mean(all_dice[1])
        myo_dice = np.mean(all_dice[2])
        lv_dice = np.mean(all_dice[3])
        mean_dice = (rv_dice + myo_dice + lv_dice) / 3
        
        print(f'3DResUNet Epoch {epoch:03d}  Loss={avg_loss:.4f}  '
              f'RV={rv_dice:.4f} MYO={myo_dice:.4f} LV={lv_dice:.4f}  Mean={mean_dice:.4f}')
        
        if mean_dice > best_dice:
            best_dice = mean_dice
            best_epoch = epoch
            torch.save(model.state_dict(), 'best_resunet3d_acdc.pt')
            print(f'  -> New best! Saved to best_resunet3d_acdc.pt')
    
    # Test evaluation
    model.load_state_dict(torch.load('best_resunet3d_acdc.pt', map_location=device, weights_only=False))
    model.eval()
    all_dice = {1: [], 2: [], 3: []}
    with torch.no_grad():
        for img, gt in tqdm(test_loader_3d, desc="Testing 3D ResUNet"):
            img = img.to(device)
            gt = gt.to(device)
            out = model(img)
            dice = compute_dice_3d(out, gt)
            for c in [1, 2, 3]:
                all_dice[c].append(dice[c])
    
    test_rv = np.mean(all_dice[1])
    test_myo = np.mean(all_dice[2])
    test_lv = np.mean(all_dice[3])
    test_mean = (test_rv + test_myo + test_lv) / 3
    
    all_results['3D ResUNet'] = {
        'val_dice': best_dice,
        'test_dice': test_mean,
        'rv': test_rv,
        'myo': test_myo,
        'lv': test_lv
    }
    print(f"\n3D ResUNet TEST: mDice={test_mean:.4f} RV={test_rv:.4f} MYO={test_myo:.4f} LV={test_lv:.4f}")
    
    # ========== FINAL SUMMARY ==========
    print("\n" + "="*70)
    print("FINAL TEST RESULTS SUMMARY")
    print("="*70)
    
    # Add existing results
    all_results['Attention U-Net'] = {'test_dice': 0.9118, 'rv': 0.9041, 'myo': 0.8856, 'lv': 0.9456}
    all_results['nnU-Net'] = {'test_dice': 0.8991, 'rv': 0.8943, 'myo': 0.8649, 'lv': 0.9382}
    all_results['EfficientNet+Attn (pretrain)'] = {'test_dice': 0.9059, 'rv': 0.9111, 'myo': 0.8770, 'lv': 0.9297}
    
    print(f"{'Model':<35} {'mDice':>8} {'RV':>8} {'MYO':>8} {'LV':>8}")
    print("-"*70)
    
    for name, res in sorted(all_results.items(), key=lambda x: -x[1]['test_dice']):
        print(f"{name:<35} {res['test_dice']:>8.4f} {res['rv']:>8.4f} {res['myo']:>8.4f} {res['lv']:>8.4f}")
    
    # Save results
    with open('all_models_final_test_results.json', 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'results': all_results
        }, f, indent=2)
    
    print(f"\nResults saved to all_models_final_test_results.json")


if __name__ == '__main__':
    main()
