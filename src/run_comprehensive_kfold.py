"""
COMPREHENSIVE K-Fold Cross-Validation for EfficientNet models WITHOUT pretrained weights
Full training configuration:
- Mixed Precision (FP16) for speedup
- 5-fold cross-validation
- 50 epochs per fold
- cudnn.benchmark enabled
- Multi-worker DataLoader
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler
from sklearn.model_selection import KFold
import nibabel as nib
from tqdm import tqdm
from datetime import datetime
import json

# Enable optimizations
cudnn.benchmark = True
cudnn.deterministic = False

# Import models
from model_eff_only import EffUNet
from model_eff_attn import EfficientAttentionUNet


class ACDCPatientDataset:
    """Load all patient data from ACDC for K-fold splitting"""
    
    def __init__(self, data_dir="data/ACDC/database/training"):
        self.data_dir = data_dir
        self.patients = []
        self.patient_data = {}
        
        for folder in sorted(os.listdir(data_dir)):
            if folder.startswith("patient"):
                patient_path = os.path.join(data_dir, folder)
                if os.path.isdir(patient_path):
                    ed_img = None
                    ed_mask = None
                    es_img = None
                    es_mask = None
                    
                    for file in os.listdir(patient_path):
                        if "_frame01.nii.gz" in file and "_gt" not in file:
                            ed_img = os.path.join(patient_path, file)
                        elif "_frame01_gt.nii.gz" in file:
                            ed_mask = os.path.join(patient_path, file)
                        elif "_frame12.nii.gz" in file and "_gt" not in file:  
                            es_img = os.path.join(patient_path, file)
                        elif "_frame12_gt.nii.gz" in file:
                            es_mask = os.path.join(patient_path, file)
                    
                    if all([ed_img, ed_mask, es_img, es_mask]):
                        patient_id = folder
                        self.patients.append(patient_id)
                        self.patient_data[patient_id] = {
                            'ed_img': ed_img, 'ed_mask': ed_mask,
                            'es_img': es_img, 'es_mask': es_mask
                        }


class ACDCSliceDataset(Dataset):
    """Dataset for individual slices"""
    
    def __init__(self, patient_ids, patient_data, is_train=True):
        self.patient_data = patient_data
        self.samples = []
        self.is_train = is_train
        
        for patient_id in patient_ids:
            data = patient_data[patient_id]
            for phase in ['ed', 'es']:
                img_path = data[f'{phase}_img']
                mask_path = data[f'{phase}_mask']
                
                img = nib.load(img_path).get_fdata()
                mask = nib.load(mask_path).get_fdata()
                
                for z in range(img.shape[2]):
                    img_slice = img[:, :, z]
                    mask_slice = mask[:, :, z]
                    
                    if mask_slice.max() > 0:  # Only slices with annotations
                        self.samples.append((img_slice, mask_slice))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img, mask = self.samples[idx]
        
        # Normalize image
        img = (img - img.mean()) / (img.std() + 1e-8)
        
        # Convert to tensor and add channel dimension
        img = torch.FloatTensor(img).unsqueeze(0)  # [1, H, W]
        mask = torch.LongTensor(mask)  # [H, W]
        
        # Resize to standard size
        img = F.interpolate(img.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False).squeeze(0)
        mask = F.interpolate(mask.float().unsqueeze(0).unsqueeze(0), size=(224, 224), mode='nearest').squeeze().long()
        
        return img, mask


def dice_coefficient(pred, target, num_classes=4):
    """Calculate Dice coefficient for each class"""
    dice_scores = []
    
    for class_id in range(1, num_classes):  # Skip background (class 0)
        pred_mask = (pred == class_id).float()
        target_mask = (target == class_id).float()
        
        intersection = (pred_mask * target_mask).sum()
        union = pred_mask.sum() + target_mask.sum()
        
        if union == 0:
            dice = 1.0  # Both masks are empty
        else:
            dice = (2.0 * intersection) / union
        dice_scores.append(dice.item())
    
    return dice_scores


def train_epoch(model, train_loader, optimizer, criterion, scaler, device):
    """Train for one epoch with mixed precision"""
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(train_loader, desc="Training", leave=False)
    for images, masks in progress_bar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        with autocast():
            outputs = model(images)
            loss = criterion(outputs, masks)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    return total_loss / len(train_loader)


def validate_epoch(model, val_loader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    total_loss = 0
    all_dice_scores = [[] for _ in range(3)]  # RV, MYO, LV
    
    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc="Validating", leave=False)
        for images, masks in progress_bar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, masks)
            
            total_loss += loss.item()
            
            # Calculate Dice scores
            predictions = torch.argmax(outputs, dim=1)
            for i in range(predictions.size(0)):
                dice_scores = dice_coefficient(predictions[i], masks[i])
                for j, score in enumerate(dice_scores):
                    all_dice_scores[j].append(score)
    
    # Average Dice scores
    avg_dice = [np.mean(scores) if scores else 0.0 for scores in all_dice_scores]
    mean_dice = np.mean(avg_dice)
    
    return total_loss / len(val_loader), avg_dice, mean_dice


def run_kfold_validation(model_name, model_class, device, num_folds=5, epochs=50, lr=1e-4, batch_size=16):
    """Run K-fold cross-validation for a model"""
    
    print(f"\n{'='*60}")
    print(f"COMPREHENSIVE K-Fold: {model_name.upper()}")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Folds: {num_folds}, Epochs: {epochs}")
    print(f"Batch size: {batch_size}, LR: {lr}")
    print("Mixed Precision: ENABLED")
    print("cuDNN Benchmark: ENABLED")
    
    # Load patient data
    dataset = ACDCPatientDataset()
    patients = dataset.patients
    print(f"Total patients: {len(patients)}")
    
    # K-fold setup
    kfold = KFold(n_splits=num_folds, shuffle=True, random_state=42)
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(patients)):
        print(f"\n--- Fold {fold+1}/{num_folds} ---")
        
        # Split patients
        train_patients = [patients[i] for i in train_idx]
        val_patients = [patients[i] for i in val_idx]
        print(f"Train: {len(train_patients)}, Val: {len(val_patients)}")
        
        # Create datasets
        train_dataset = ACDCSliceDataset(train_patients, dataset.patient_data, is_train=True)
        val_dataset = ACDCSliceDataset(val_patients, dataset.patient_data, is_train=False)
        print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
        
        # Data loaders
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, 
            num_workers=4, pin_memory=True, drop_last=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=4, pin_memory=True
        )
        
        # Initialize model
        if model_class == EffUNet:
            model = model_class(n_classes=4, pretrained=False, in_channels=1)
        else:  # EfficientAttentionUNet
            model = model_class(num_classes=4, pretrained=False, in_channels=1)
        
        # Log model info
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Loaded {model_class.__name__} with RANDOM initialization (no pretrained weights)")
        print(f"Parameters: {total_params:,}")
        
        model = model.to(device)
        
        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = GradScaler()
        
        # Training loop
        best_dice = 0
        best_metrics = None
        
        for epoch in range(epochs):
            # Train
            train_loss = train_epoch(model, train_loader, optimizer, criterion, scaler, device)
            
            # Validate
            val_loss, dice_scores, mean_dice = validate_epoch(model, val_loader, criterion, device)
            
            # Update best
            if mean_dice > best_dice:
                best_dice = mean_dice
                best_metrics = {
                    'epoch': epoch + 1,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'rv_dice': dice_scores[0],
                    'myo_dice': dice_scores[1],
                    'lv_dice': dice_scores[2],
                    'mean_dice': mean_dice
                }
            
            # Print progress every 5 epochs
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1:03d}/{epochs}  "
                      f"Loss={train_loss:.4f}  "
                      f"RV={dice_scores[0]:.4f} "
                      f"MYO={dice_scores[1]:.4f} "
                      f"LV={dice_scores[2]:.4f}  "
                      f"Mean={mean_dice:.4f}")
            
            scheduler.step()
        
        # Store fold results
        fold_results.append(best_metrics)
        print(f"Fold {fold+1} Best: Mean={best_dice:.4f} "
              f"RV={best_metrics['rv_dice']:.4f} "
              f"MYO={best_metrics['myo_dice']:.4f} "
              f"LV={best_metrics['lv_dice']:.4f}")
    
    return fold_results


def main():
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("="*80)
    print("COMPREHENSIVE K-FOLD: EfficientNet Models FROM SCRATCH (No Pretrained Weights)")
    print("="*80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    print("Full Training Configuration:")
    print("  ✓ Mixed Precision (FP16) - faster training")
    print("  ✓ 5-fold cross-validation - comprehensive evaluation")
    print("  ✓ 50 epochs per fold - full convergence")
    print("  ✓ cuDNN benchmark - optimized convolutions")
    print("  ✓ Multi-worker DataLoader - faster data loading")
    print()
    
    # Models to train
    models = [
        ("efficientnet_scratch", EffUNet),
        ("eff_attention_scratch", EfficientAttentionUNet)
    ]
    
    all_results = {}
    
    for model_name, model_class in models:
        print(f"\n{'#'*80}")
        print(f"# MODEL: {model_name}")
        print(f"{'#'*80}")
        
        # Run K-fold validation
        fold_results = run_kfold_validation(
            model_name, model_class, device, 
            num_folds=5, epochs=50, lr=1e-4, batch_size=16
        )
        
        # Calculate statistics
        rv_scores = [r['rv_dice'] for r in fold_results]
        myo_scores = [r['myo_dice'] for r in fold_results]
        lv_scores = [r['lv_dice'] for r in fold_results]
        mean_scores = [r['mean_dice'] for r in fold_results]
        
        results = {
            'model_name': model_name,
            'fold_results': fold_results,
            'statistics': {
                'rv_dice': {
                    'mean': np.mean(rv_scores),
                    'std': np.std(rv_scores),
                    'scores': rv_scores
                },
                'myo_dice': {
                    'mean': np.mean(myo_scores),
                    'std': np.std(myo_scores),
                    'scores': myo_scores
                },
                'lv_dice': {
                    'mean': np.mean(lv_scores),
                    'std': np.std(lv_scores),
                    'scores': lv_scores
                },
                'mean_dice': {
                    'mean': np.mean(mean_scores),
                    'std': np.std(mean_scores),
                    'scores': mean_scores
                }
            }
        }
        
        all_results[model_name] = results
        
        # Save individual results
        with open(f'kfold_{model_name}_comprehensive_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save text summary
        with open(f'kfold_{model_name}_comprehensive_results.txt', 'w') as f:
            f.write(f"5-Fold Cross-Validation Results: {model_name}\n")
            f.write("="*50 + "\n\n")
            
            f.write("Fold Results:\n")
            for i, fold_result in enumerate(fold_results):
                f.write(f"Fold {i+1}: Mean={fold_result['mean_dice']:.4f}, "
                       f"RV={fold_result['rv_dice']:.4f}, "
                       f"MYO={fold_result['myo_dice']:.4f}, "
                       f"LV={fold_result['lv_dice']:.4f}\n")
            
            f.write(f"\nFinal Statistics:\n")
            f.write(f"Mean Dice: {np.mean(mean_scores):.4f} ± {np.std(mean_scores):.4f}\n")
            f.write(f"RV Dice:   {np.mean(rv_scores):.4f} ± {np.std(rv_scores):.4f}\n")
            f.write(f"MYO Dice:  {np.mean(myo_scores):.4f} ± {np.std(myo_scores):.4f}\n")
            f.write(f"LV Dice:   {np.mean(lv_scores):.4f} ± {np.std(lv_scores):.4f}\n")
        
        # Print summary
        print(f"\n🏆 {model_name.upper()} FINAL RESULTS:")
        print(f"Mean Dice: {np.mean(mean_scores):.4f} ± {np.std(mean_scores):.4f}")
        print(f"RV Dice:   {np.mean(rv_scores):.4f} ± {np.std(rv_scores):.4f}")
        print(f"MYO Dice:  {np.mean(myo_scores):.4f} ± {np.std(myo_scores):.4f}")
        print(f"LV Dice:   {np.mean(lv_scores):.4f} ± {np.std(lv_scores):.4f}")
    
    print(f"\n{'='*80}")
    print("✅ COMPREHENSIVE TRAINING COMPLETED!")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Results saved to *_comprehensive_results.txt and .json files")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()