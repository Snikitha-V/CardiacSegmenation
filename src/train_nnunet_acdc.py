# src/train_nnunet_acdc.py
# Train nnU-Net on ACDC NIfTI dataset
# Uses deep supervision during training for better gradient flow

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import glob
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from model_nnunet import nnUNet
from tqdm import tqdm
import cv2
import argparse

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
        
        # Standardize (z-score like nnU-Net uses)
        img_data = (img_data - 0.5) / 0.5
        
        # Clamp ground truth to valid classes (0=bg, 1=RV, 2=MYO, 3=LV)
        gt_data = np.clip(gt_data, 0, 3)
        
        # Resize
        img_data = cv2.resize(img_data, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        gt_data = cv2.resize(gt_data.astype(np.float32), (self.size, self.size), 
                            interpolation=cv2.INTER_NEAREST).astype(np.int64)
        
        # Augmentation (nnU-Net uses aggressive augmentation)
        if self.augment:
            # Random horizontal flip
            if np.random.rand() > 0.5:
                img_data = np.flip(img_data, axis=1).copy()
                gt_data = np.flip(gt_data, axis=1).copy()
            # Random vertical flip
            if np.random.rand() > 0.5:
                img_data = np.flip(img_data, axis=0).copy()
                gt_data = np.flip(gt_data, axis=0).copy()
            # Random rotation (90 degrees increments)
            k = np.random.randint(0, 4)
            if k > 0:
                img_data = np.rot90(img_data, k).copy()
                gt_data = np.rot90(gt_data, k).copy()
            # Random brightness/contrast
            if np.random.rand() > 0.3:
                img_data = img_data * (0.8 + 0.4 * np.random.rand())
                img_data = img_data + (np.random.rand() - 0.5) * 0.3
            # Random Gaussian noise
            if np.random.rand() > 0.5:
                noise = np.random.randn(*img_data.shape) * 0.1
                img_data = img_data + noise
        
        # To tensor
        img_tensor = torch.from_numpy(img_data).float().unsqueeze(0)  # (1, H, W)
        gt_tensor = torch.from_numpy(gt_data).long()  # (H, W)
        
        return img_tensor, gt_tensor


def dice_loss(pred, tgt, smooth=1.0):
    """Soft dice loss"""
    pred = F.softmax(pred, dim=1)
    tgt = torch.clamp(tgt, 0, 3)
    tgt_oh = F.one_hot(tgt, num_classes=4).permute(0, 3, 1, 2).float()
    
    inter = (pred * tgt_oh).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + tgt_oh.sum(dim=(2, 3))
    
    dice = (2.0 * inter + smooth) / (union + smooth)
    return 1.0 - dice.mean()


def loss_fn(pred, tgt):
    """Combined Cross-Entropy + Dice loss (standard for nnU-Net)"""
    ce = F.cross_entropy(pred, tgt)
    dice = dice_loss(pred, tgt)
    return ce + dice


def deep_supervision_loss(main_output, deep_outputs, target, weights=[0.5, 0.25, 0.125, 0.0625]):
    """
    Compute loss with deep supervision
    Weights decrease for lower resolution outputs
    """
    # Main output loss
    total_loss = loss_fn(main_output, target)
    
    # Deep supervision losses
    for i, deep_out in enumerate(deep_outputs):
        if i >= len(weights):
            break
        # Resize target to match deep output size
        target_resized = F.interpolate(
            target.unsqueeze(1).float(), 
            size=deep_out.shape[2:], 
            mode='nearest'
        ).squeeze(1).long()
        
        total_loss += weights[i] * loss_fn(deep_out, target_resized)
    
    return total_loss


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


def train(epochs=100, batch_size=16, lr=1e-4, save_path='best_nnunet_acdc.pt'):
    print(f'\n{"="*60}')
    print('Training nnU-Net on ACDC NIfTI Dataset')
    print('(Instance Norm + LeakyReLU + Residual + Deep Supervision)')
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
    indices = np.random.permutation(len(patient_dirs))
    n_train = int(0.8 * len(patient_dirs))
    
    train_patients = [patient_dirs[i] for i in indices[:n_train]]
    val_patients = [patient_dirs[i] for i in indices[n_train:]]
    
    print(f'Train patients: {len(train_patients)}')
    print(f'Val patients: {len(val_patients)}')
    
    # Create datasets
    train_ds = ACDCNiftiDataset(train_patients, augment=True)
    val_ds = ACDCNiftiDataset(val_patients, augment=False)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, 
                             num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                           num_workers=0, pin_memory=True)
    
    # Create model
    model = nnUNet(in_ch=1, n_classes=4, base_filters=32, n_stages=5).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {n_params:,}')
    
    # Optimizer (nnU-Net uses SGD with momentum, but Adam works well too)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    
    # Learning rate scheduler (nnU-Net uses polynomial decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    
    # Mixed precision
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    
    best_dice = 0.0
    best_scores = {}
    
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch:03d}/{epochs}', leave=False)
        for imgs, masks in pbar:
            imgs = imgs.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            
            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    # Forward with deep supervision
                    main_out, deep_outs = model(imgs, deep_supervision=True)
                    loss = deep_supervision_loss(main_out, deep_outs, masks)
                
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                main_out, deep_outs = model(imgs, deep_supervision=True)
                loss = deep_supervision_loss(main_out, deep_outs, masks)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        
        # Validation
        model.eval()
        all_dice = {1: [], 2: [], 3: []}
        
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)
                
                # No deep supervision during validation
                logits = model(imgs, deep_supervision=False)
                preds = logits.argmax(dim=1)
                
                batch_dice = per_class_dice(preds, masks)
                for c in [1, 2, 3]:
                    all_dice[c].append(batch_dice[c])
        
        # Compute mean Dice per class
        rv_dice = np.mean(all_dice[1])
        myo_dice = np.mean(all_dice[2])
        lv_dice = np.mean(all_dice[3])
        mean_dice = (rv_dice + myo_dice + lv_dice) / 3
        
        # Log
        print(f'Epoch {epoch:03d}/{epochs}  Loss={avg_loss:.4f}  '
              f'RV={rv_dice:.4f} MYO={myo_dice:.4f} LV={lv_dice:.4f}  Mean={mean_dice:.4f}', end='')
        
        # Save best
        if mean_dice > best_dice:
            best_dice = mean_dice
            best_scores = {'RV': rv_dice, 'MYO': myo_dice, 'LV': lv_dice, 'Mean': mean_dice}
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'best_dice': best_dice,
                'scores': best_scores
            }, save_path)
            print(f'  -> New best! Saved to {save_path}')
        else:
            print()
    
    # Final summary
    print(f'\n{"="*60}')
    print('TRAINING COMPLETE - nnU-Net')
    print(f'{"="*60}')
    print(f'Best Mean Dice: {best_dice:.4f}')
    print(f'  RV:  {best_scores["RV"]:.4f}')
    print(f'  MYO: {best_scores["MYO"]:.4f}')
    print(f'  LV:  {best_scores["LV"]:.4f}')
    print(f'Model saved to: {save_path}')
    print(f'{"="*60}\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--save_path', type=str, default='best_nnunet_acdc.pt')
    args = parser.parse_args()
    
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_path=args.save_path
    )
