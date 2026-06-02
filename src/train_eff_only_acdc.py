# src/train_eff_only_acdc.py
# Train EfficientNet-only U-Net on ACDC NIfTI dataset (proper cardiac segmentation)
# Loads directly from the original ACDC .nii.gz files

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import glob
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from model_eff_only import EffUNet
from tqdm import tqdm
import cv2

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class ACDCNiftiDataset(Dataset):
    """Dataset that loads directly from ACDC NIfTI files"""
    
    def __init__(self, patient_dirs, size=256, augment=True):
        self.size = size
        self.augment = augment
        self.samples = []  # List of (img_path, gt_path, slice_idx)
        
        for pdir in patient_dirs:
            # Find frame files with ground truth
            gt_files = sorted(glob.glob(os.path.join(pdir, '*_gt.nii.gz')))
            for gt_path in gt_files:
                # Get corresponding image
                img_path = gt_path.replace('_gt.nii.gz', '.nii.gz')
                if not os.path.exists(img_path):
                    continue
                
                # Load to get number of slices
                gt_nib = nib.load(gt_path)
                n_slices = gt_nib.shape[2]
                
                for s in range(n_slices):
                    self.samples.append((img_path, gt_path, s))
        
        print(f'Loaded {len(self.samples)} slices from {len(patient_dirs)} patients')
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, gt_path, slice_idx = self.samples[idx]
        
        # Load NIfTI
        img_nib = nib.load(img_path)
        gt_nib = nib.load(gt_path)
        
        img_data = img_nib.get_fdata()[:, :, slice_idx].astype(np.float32)
        gt_data = gt_nib.get_fdata()[:, :, slice_idx].astype(np.int64)
        
        # Normalize image to [0, 1] then standardize
        img_data = img_data - img_data.min()
        if img_data.max() > 0:
            img_data = img_data / img_data.max()
        
        # Standardize with ImageNet-like stats
        img_data = (img_data - 0.5) / 0.5
        
        # Clamp ground truth to valid classes (0=bg, 1=RV, 2=MYO, 3=LV)
        gt_data = np.clip(gt_data, 0, 3)
        
        # Resize
        img_data = cv2.resize(img_data, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        gt_data = cv2.resize(gt_data.astype(np.float32), (self.size, self.size), 
                            interpolation=cv2.INTER_NEAREST).astype(np.int64)
        
        # Augmentation
        if self.augment:
            # Random horizontal flip
            if np.random.rand() > 0.5:
                img_data = np.flip(img_data, axis=1).copy()
                gt_data = np.flip(gt_data, axis=1).copy()
            # Random vertical flip
            if np.random.rand() > 0.8:
                img_data = np.flip(img_data, axis=0).copy()
                gt_data = np.flip(gt_data, axis=0).copy()
            # Random rotation (90 degrees increments)
            k = np.random.randint(0, 4)
            if k > 0:
                img_data = np.rot90(img_data, k).copy()
                gt_data = np.rot90(gt_data, k).copy()
            # Random brightness/contrast
            if np.random.rand() > 0.5:
                img_data = img_data * (0.9 + 0.2 * np.random.rand())
                img_data = img_data + (np.random.rand() - 0.5) * 0.2
        
        # To tensor
        img_tensor = torch.from_numpy(img_data).float().unsqueeze(0)  # (1, H, W)
        gt_tensor = torch.from_numpy(gt_data).long()  # (H, W)
        
        return img_tensor, gt_tensor


def dice_loss(pred, tgt, smooth=1.0):
    """Numerically stable dice loss"""
    pred = F.softmax(pred, dim=1)
    tgt = torch.clamp(tgt, 0, 3)
    tgt_oh = F.one_hot(tgt, num_classes=4).permute(0, 3, 1, 2).float()
    
    inter = (pred * tgt_oh).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + tgt_oh.sum(dim=(2, 3))
    
    dice = (2.0 * inter + smooth) / (union + smooth)
    return 1.0 - dice.mean()


def per_class_dice(preds, targets, classes=[1, 2, 3]):
    """Compute per-class Dice scores"""
    dices = {c: [] for c in classes}
    preds_np = preds.cpu().numpy()
    tgt_np = targets.cpu().numpy()
    
    for b in range(preds_np.shape[0]):
        for c in classes:
            p = (preds_np[b] == c).astype(np.float32)
            g = (tgt_np[b] == c).astype(np.float32)
            
            if p.sum() == 0 and g.sum() == 0:
                d = 1.0
            elif p.sum() == 0 or g.sum() == 0:
                d = 0.0
            else:
                d = (2.0 * (p * g).sum()) / (p.sum() + g.sum())
            dices[c].append(d)
    
    return {c: np.mean(v) if len(v) > 0 else 0.0 for c, v in dices.items()}


def train(epochs=100, batch_size=16, lr=1e-4, save_path='best_eff_only_acdc.pt'):
    print(f'\n{"="*60}')
    print('Training EfficientNet-Only U-Net on ACDC NIfTI Dataset')
    print(f'Device: {device}')
    print(f'Epochs: {epochs}, Batch size: {batch_size}, LR: {lr}')
    print(f'Save path: {save_path}')
    print(f'{"="*60}\n')
    
    # Get all patient directories
    train_base = 'data/ACDC/database/training'
    patient_dirs = sorted(glob.glob(os.path.join(train_base, 'patient*')))
    
    if len(patient_dirs) == 0:
        print('ERROR: No patient directories found!')
        return
    
    # Split: 80% train, 20% val
    np.random.seed(42)
    np.random.shuffle(patient_dirs)
    split_idx = int(0.8 * len(patient_dirs))
    train_dirs = patient_dirs[:split_idx]
    val_dirs = patient_dirs[split_idx:]
    
    print(f'Train patients: {len(train_dirs)}')
    print(f'Val patients: {len(val_dirs)}')
    
    train_ds = ACDCNiftiDataset(train_dirs, size=256, augment=True)
    val_ds = ACDCNiftiDataset(val_dirs, size=256, augment=False)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, 
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    
    # Model
    model = EffUNet(n_classes=4, base=64, dropout=0.1).to(device)
    
    # Optimizer with lower LR for stability
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Loss
    criterion = nn.CrossEntropyLoss()
    
    best_dice = 0.0
    best_scores = {}
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits = model(x)
            
            ce_loss = criterion(logits, y)
            d_loss = dice_loss(logits, y)
            loss = ce_loss + d_loss
            
            # Check for NaN
            if torch.isnan(loss):
                print(f'Warning: NaN loss detected, skipping batch')
                continue
            
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        scheduler.step()
        avg_loss = train_loss / max(len(train_loader), 1)
        
        # Validation
        model.eval()
        val_dices = {1: [], 2: [], 3: []}
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                preds = logits.argmax(dim=1)
                
                scores = per_class_dice(preds, y, classes=[1, 2, 3])
                for c in [1, 2, 3]:
                    val_dices[c].append(scores[c])
        
        # Average scores (ACDC: 1=RV, 2=MYO, 3=LV)
        avg_rv = np.mean(val_dices[1]) if val_dices[1] else 0.0
        avg_myo = np.mean(val_dices[2]) if val_dices[2] else 0.0
        avg_lv = np.mean(val_dices[3]) if val_dices[3] else 0.0
        fg_mean = (avg_rv + avg_myo + avg_lv) / 3.0
        
        print(f'Epoch {epoch+1:03d}/{epochs}  Loss={avg_loss:.4f}  '
              f'RV={avg_rv:.4f} MYO={avg_myo:.4f} LV={avg_lv:.4f}  Mean={fg_mean:.4f}')
        
        # Save best
        if fg_mean > best_dice:
            best_dice = fg_mean
            best_scores = {'RV': avg_rv, 'MYO': avg_myo, 'LV': avg_lv}
            torch.save(model.state_dict(), save_path)
            print(f'  -> New best! Saved to {save_path}')
    
    # Final summary
    print(f'\n{"="*60}')
    print('TRAINING COMPLETE - EfficientNet-Only U-Net')
    print(f'{"="*60}')
    print(f'Best Mean Dice: {best_dice:.4f}')
    print(f'  RV:  {best_scores.get("RV", 0):.4f}')
    print(f'  MYO: {best_scores.get("MYO", 0):.4f}')
    print(f'  LV:  {best_scores.get("LV", 0):.4f}')
    print(f'Model saved to: {save_path}')
    print(f'{"="*60}\n')
    
    return best_dice, best_scores


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--save_path', type=str, default='best_eff_only_acdc.pt')
    args = parser.parse_args()
    
    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, save_path=args.save_path)
