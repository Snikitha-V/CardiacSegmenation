"""
K-Fold Cross-Validation Framework for ACDC Cardiac Segmentation
Supports: Attention U-Net, EfficientNet-only, nnU-Net, EfficientNet+Attention, 3D Res U-Net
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

# Import models
from model_attunet_pure import AttentionUNet
from model_eff_only import EffUNet
from model_nnunet import nnUNet
from model_eff_attn import EfficientAttentionUNet
from model_resunet3d import ResUNet3D


class ACDCPatientDataset:
    """Load all patient data from ACDC for K-fold splitting by patient"""
    
    def __init__(self, data_dir="data/ACDC/database/training"):
        self.data_dir = data_dir
        self.patients = []
        self.patient_data = {}
        
        # Get all patient folders
        for folder in sorted(os.listdir(data_dir)):
            if folder.startswith("patient"):
                patient_path = os.path.join(data_dir, folder)
                if os.path.isdir(patient_path):
                    self.patients.append(folder)
                    self.patient_data[folder] = self._load_patient(patient_path)
    
    def _load_patient(self, patient_path):
        """Load ED and ES frames with their ground truth for a patient"""
        frames = []
        for f in os.listdir(patient_path):
            if f.endswith("_gt.nii.gz"):
                frame_name = f.replace("_gt.nii.gz", ".nii.gz")
                img_path = os.path.join(patient_path, frame_name)
                gt_path = os.path.join(patient_path, f)
                if os.path.exists(img_path):
                    frames.append((img_path, gt_path))
        return frames
    
    def get_patient_slices(self, patient_list, is_3d=False):
        """Get all 2D slices (or 3D volumes) for a list of patients"""
        if is_3d:
            return self._get_3d_volumes(patient_list)
        else:
            return self._get_2d_slices(patient_list)
    
    def _get_2d_slices(self, patient_list):
        """Extract 2D slices from patients"""
        slices = []
        for patient in patient_list:
            for img_path, gt_path in self.patient_data[patient]:
                img_nii = nib.load(img_path)
                gt_nii = nib.load(gt_path)
                img_data = img_nii.get_fdata()
                gt_data = gt_nii.get_fdata()
                
                for z in range(img_data.shape[2]):
                    img_slice = img_data[:, :, z].astype(np.float32)
                    gt_slice = gt_data[:, :, z].astype(np.int64)
                    slices.append((img_slice, gt_slice, patient))
        return slices
    
    def _get_3d_volumes(self, patient_list):
        """Extract 3D volumes from patients"""
        volumes = []
        for patient in patient_list:
            for img_path, gt_path in self.patient_data[patient]:
                img_nii = nib.load(img_path)
                gt_nii = nib.load(gt_path)
                img_data = img_nii.get_fdata().astype(np.float32)
                gt_data = gt_nii.get_fdata().astype(np.int64)
                volumes.append((img_data, gt_data, patient))
        return volumes


class SliceDataset2D(Dataset):
    """2D slice dataset for training"""
    
    def __init__(self, slices, img_size=256):
        self.slices = slices
        self.img_size = img_size
    
    def __len__(self):
        return len(self.slices)
    
    def __getitem__(self, idx):
        img, mask, _ = self.slices[idx]
        
        # Resize
        img = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
        mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
        
        img = F.interpolate(img, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        mask = F.interpolate(mask, size=(self.img_size, self.img_size), mode='nearest')
        
        img = img.squeeze(0)  # [1, H, W]
        mask = mask.squeeze(0).squeeze(0).long()  # [H, W]
        
        # Normalize
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        
        # Convert to 3 channels for models expecting RGB
        img = img.repeat(3, 1, 1)
        
        return img, mask


class VolumeDataset3D(Dataset):
    """3D volume dataset for training"""
    
    def __init__(self, volumes, depth=16, img_size=128):
        self.volumes = volumes
        self.depth = depth
        self.img_size = img_size
    
    def __len__(self):
        return len(self.volumes)
    
    def __getitem__(self, idx):
        img, mask, _ = self.volumes[idx]
        
        # Resize to fixed size [D, H, W]
        img = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, D]
        mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
        
        # Transpose to [1, 1, D, H, W]
        img = img.permute(0, 1, 4, 2, 3)
        mask = mask.permute(0, 1, 4, 2, 3)
        
        # Resize
        img = F.interpolate(img, size=(self.depth, self.img_size, self.img_size), mode='trilinear', align_corners=False)
        mask = F.interpolate(mask, size=(self.depth, self.img_size, self.img_size), mode='nearest')
        
        img = img.squeeze(0)  # [1, D, H, W]
        mask = mask.squeeze(0).squeeze(0).long()  # [D, H, W]
        
        # Normalize
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        
        return img, mask


def dice_score(pred, target, num_classes=4, smooth=1e-5):
    """Calculate per-class Dice scores"""
    dice_scores = []
    pred_softmax = F.softmax(pred, dim=1)
    pred_classes = pred_softmax.argmax(dim=1)
    
    for c in range(1, num_classes):  # Skip background
        pred_c = (pred_classes == c).float()
        target_c = (target == c).float()
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        dice = (2 * intersection + smooth) / (union + smooth)
        dice_scores.append(dice.item())
    
    return dice_scores  # [RV, MYO, LV]


def combined_loss(pred, target, num_classes=4):
    """Combined Cross-Entropy and Dice Loss"""
    ce_loss = F.cross_entropy(pred, target)
    
    pred_softmax = F.softmax(pred, dim=1)
    dice_loss = 0
    for c in range(1, num_classes):
        pred_c = pred_softmax[:, c]
        target_c = (target == c).float()
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        dice_loss += 1 - (2 * intersection + 1e-5) / (union + 1e-5)
    dice_loss /= (num_classes - 1)
    
    return ce_loss + dice_loss


def train_one_epoch(model, loader, optimizer, device, is_3d=False):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    for imgs, masks in tqdm(loader, desc="Training", leave=False):
        imgs, masks = imgs.to(device), masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(imgs)
        
        # Handle deep supervision (nnU-Net)
        if isinstance(outputs, list):
            loss = 0
            weights = [0.5, 0.25, 0.125, 0.0625]
            for i, out in enumerate(outputs[:4]):
                if is_3d:
                    target = F.interpolate(masks.unsqueeze(1).float(), size=out.shape[2:], mode='nearest').squeeze(1).long()
                else:
                    target = F.interpolate(masks.unsqueeze(1).float(), size=out.shape[2:], mode='nearest').squeeze(1).long()
                loss += weights[i] * combined_loss(out, target)
            outputs = outputs[0]
        else:
            loss = combined_loss(outputs, masks)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)


def validate(model, loader, device, is_3d=False):
    """Validate and return Dice scores"""
    model.eval()
    all_dice = []
    
    with torch.no_grad():
        for imgs, masks in tqdm(loader, desc="Validating", leave=False):
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)
            
            if isinstance(outputs, list):
                outputs = outputs[0]
            
            dice = dice_score(outputs, masks)
            all_dice.append(dice)
    
    all_dice = np.array(all_dice)
    return all_dice.mean(axis=0)  # [RV, MYO, LV]


def create_model(model_name, device, in_channels=3, num_classes=4, pretrained=True):
    """Create model by name"""
    if model_name == "attention_unet":
        model = AttentionUNet(in_channels=in_channels, n_classes=num_classes)
    elif model_name == "efficientnet":
        model = EffUNet(n_classes=num_classes, pretrained=pretrained)
    elif model_name == "efficientnet_scratch":
        model = EffUNet(n_classes=num_classes, pretrained=False)
    elif model_name == "nnunet":
        model = nnUNet(in_ch=in_channels, n_classes=num_classes)
    elif model_name == "eff_attention":
        model = EfficientAttentionUNet(num_classes=num_classes, pretrained=pretrained)
    elif model_name == "eff_attention_scratch":
        model = EfficientAttentionUNet(num_classes=num_classes, pretrained=False)
    elif model_name == "resunet3d":
        model = ResUNet3D(in_channels=1, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model.to(device)


def run_kfold(model_name, n_folds=5, epochs=50, batch_size=16, lr=1e-4, output_file=None):
    """Run K-fold cross-validation for a model"""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_3d = model_name == "resunet3d"
    
    print(f"\n{'='*60}")
    print(f"K-Fold Cross-Validation: {model_name.upper()}")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Folds: {n_folds}, Epochs per fold: {epochs}")
    print(f"Batch size: {batch_size}, Learning rate: {lr}")
    print(f"3D Model: {is_3d}")
    
    # Load patient data
    dataset = ACDCPatientDataset()
    patients = np.array(dataset.patients)
    print(f"Total patients: {len(patients)}")
    
    # K-Fold splitter
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(patients)):
        print(f"\n--- Fold {fold+1}/{n_folds} ---")
        
        train_patients = patients[train_idx].tolist()
        val_patients = patients[val_idx].tolist()
        
        print(f"Train patients: {len(train_patients)}, Val patients: {len(val_patients)}")
        
        # Get data
        train_data = dataset.get_patient_slices(train_patients, is_3d=is_3d)
        val_data = dataset.get_patient_slices(val_patients, is_3d=is_3d)
        
        print(f"Train samples: {len(train_data)}, Val samples: {len(val_data)}")
        
        # Create datasets
        if is_3d:
            train_dataset = VolumeDataset3D(train_data, depth=16, img_size=128)
            val_dataset = VolumeDataset3D(val_data, depth=16, img_size=128)
            in_channels = 1
        else:
            train_dataset = SliceDataset2D(train_data, img_size=256)
            val_dataset = SliceDataset2D(val_data, img_size=256)
            in_channels = 3
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        # Create model
        model = create_model(model_name, device, in_channels=in_channels)
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        
        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f"Model parameters: {num_params:,}")
        
        best_dice = 0
        best_scores = None
        
        for epoch in range(epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, device, is_3d=is_3d)
            val_dice = validate(model, val_loader, device, is_3d=is_3d)
            scheduler.step()
            
            mean_dice = np.mean(val_dice)
            
            if mean_dice > best_dice:
                best_dice = mean_dice
                best_scores = val_dice
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:03d}/{epochs}  Loss={train_loss:.4f}  "
                      f"RV={val_dice[0]:.4f} MYO={val_dice[1]:.4f} LV={val_dice[2]:.4f}  "
                      f"Mean={mean_dice:.4f}")
        
        print(f"Fold {fold+1} Best: RV={best_scores[0]:.4f} MYO={best_scores[1]:.4f} LV={best_scores[2]:.4f} Mean={best_dice:.4f}")
        
        fold_results.append({
            'fold': fold + 1,
            'best_mean_dice': best_dice,
            'rv': best_scores[0],
            'myo': best_scores[1],
            'lv': best_scores[2],
            'train_patients': train_patients,
            'val_patients': val_patients
        })
        
        # Clear memory
        del model, optimizer, scheduler
        torch.cuda.empty_cache()
    
    # Calculate overall statistics
    all_means = [r['best_mean_dice'] for r in fold_results]
    all_rv = [r['rv'] for r in fold_results]
    all_myo = [r['myo'] for r in fold_results]
    all_lv = [r['lv'] for r in fold_results]
    
    overall_results = {
        'model': model_name,
        'n_folds': n_folds,
        'epochs_per_fold': epochs,
        'mean_dice': {
            'mean': np.mean(all_means),
            'std': np.std(all_means),
            'min': np.min(all_means),
            'max': np.max(all_means)
        },
        'rv_dice': {
            'mean': np.mean(all_rv),
            'std': np.std(all_rv)
        },
        'myo_dice': {
            'mean': np.mean(all_myo),
            'std': np.std(all_myo)
        },
        'lv_dice': {
            'mean': np.mean(all_lv),
            'std': np.std(all_lv)
        },
        'fold_results': fold_results,
        'timestamp': datetime.now().isoformat()
    }
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"K-FOLD CROSS-VALIDATION COMPLETE: {model_name.upper()}")
    print(f"{'='*60}")
    print(f"Mean Dice: {np.mean(all_means):.4f} ± {np.std(all_means):.4f}")
    print(f"RV Dice:   {np.mean(all_rv):.4f} ± {np.std(all_rv):.4f}")
    print(f"MYO Dice:  {np.mean(all_myo):.4f} ± {np.std(all_myo):.4f}")
    print(f"LV Dice:   {np.mean(all_lv):.4f} ± {np.std(all_lv):.4f}")
    print(f"\nPer-Fold Results:")
    for r in fold_results:
        print(f"  Fold {r['fold']}: Mean={r['best_mean_dice']:.4f} (RV={r['rv']:.4f}, MYO={r['myo']:.4f}, LV={r['lv']:.4f})")
    
    # Save results
    if output_file:
        with open(output_file, 'w') as f:
            f.write(f"K-Fold Cross-Validation Results\n")
            f.write(f"{'='*60}\n")
            f.write(f"Model: {model_name}\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Folds: {n_folds}\n")
            f.write(f"Epochs per fold: {epochs}\n")
            f.write(f"Batch size: {batch_size}\n")
            f.write(f"Learning rate: {lr}\n")
            f.write(f"\n{'='*60}\n")
            f.write(f"OVERALL RESULTS\n")
            f.write(f"{'='*60}\n")
            f.write(f"Mean Dice: {np.mean(all_means):.4f} ± {np.std(all_means):.4f}\n")
            f.write(f"RV Dice:   {np.mean(all_rv):.4f} ± {np.std(all_rv):.4f}\n")
            f.write(f"MYO Dice:  {np.mean(all_myo):.4f} ± {np.std(all_myo):.4f}\n")
            f.write(f"LV Dice:   {np.mean(all_lv):.4f} ± {np.std(all_lv):.4f}\n")
            f.write(f"\n{'='*60}\n")
            f.write(f"PER-FOLD RESULTS\n")
            f.write(f"{'='*60}\n")
            for r in fold_results:
                f.write(f"\nFold {r['fold']}:\n")
                f.write(f"  Mean Dice: {r['best_mean_dice']:.4f}\n")
                f.write(f"  RV:  {r['rv']:.4f}\n")
                f.write(f"  MYO: {r['myo']:.4f}\n")
                f.write(f"  LV:  {r['lv']:.4f}\n")
                f.write(f"  Val patients: {', '.join(r['val_patients'])}\n")
            f.write(f"\n{'='*60}\n")
        
        # Also save JSON for programmatic access
        json_file = output_file.replace('.txt', '.json')
        with open(json_file, 'w') as f:
            json.dump(overall_results, f, indent=2)
        
        print(f"\nResults saved to: {output_file}")
        print(f"JSON saved to: {json_file}")
    
    return overall_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="K-Fold Cross-Validation for ACDC Segmentation")
    parser.add_argument("--model", type=str, required=True,
                       choices=["attention_unet", "efficientnet", "nnunet", "eff_attention", "resunet3d"],
                       help="Model to evaluate")
    parser.add_argument("--folds", type=int, default=5, help="Number of folds")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per fold")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--output", type=str, default=None, help="Output file for results")
    
    args = parser.parse_args()
    
    if args.output is None:
        args.output = f"kfold_{args.model}_results.txt"
    
    run_kfold(
        model_name=args.model,
        n_folds=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_file=args.output
    )
