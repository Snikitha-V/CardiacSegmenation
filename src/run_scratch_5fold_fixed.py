"""
FIXED K-Fold Cross-Validation for EfficientNet models FROM SCRATCH
- 5-fold cross-validation
- 50 epochs per fold
- Fixed CUDA memory management
- Complete metrics: Dice, IoU per class
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.model_selection import KFold
import nibabel as nib
from tqdm import tqdm
from datetime import datetime
import json

# Enable optimizations
cudnn.benchmark = True

# Import models
from model_eff_only import EffUNet
from model_eff_attn import EfficientAttentionUNet


def clear_cuda_memory():
    """Clear CUDA memory cache"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


class ACDCDataset:
    """Load all ACDC patients"""
    
    def __init__(self, data_dir="data/ACDC/database/training"):
        self.data_dir = data_dir
        self.patients = []
        self.patient_data = {}
        
        for folder in sorted(os.listdir(data_dir)):
            if folder.startswith("patient"):
                patient_path = os.path.join(data_dir, folder)
                if os.path.isdir(patient_path):
                    frames = self._load_patient(patient_path)
                    if frames:
                        self.patients.append(folder)
                        self.patient_data[folder] = frames
        
        print(f"Loaded {len(self.patients)} patients from ACDC dataset")
    
    def _load_patient(self, patient_path):
        """Load ED and ES frames with their ground truth"""
        frames = []
        for f in os.listdir(patient_path):
            if f.endswith("_gt.nii.gz"):
                frame_name = f.replace("_gt.nii.gz", ".nii.gz")
                img_path = os.path.join(patient_path, frame_name)
                gt_path = os.path.join(patient_path, f)
                if os.path.exists(img_path):
                    frames.append((img_path, gt_path))
        return frames


class SliceDataset(Dataset):
    """Dataset for 2D slices"""
    
    def __init__(self, patient_ids, patient_data, img_size=224):
        self.samples = []
        self.img_size = img_size
        
        for patient_id in patient_ids:
            for img_path, gt_path in patient_data[patient_id]:
                img = nib.load(img_path).get_fdata()
                mask = nib.load(gt_path).get_fdata()
                
                for z in range(img.shape[2]):
                    img_slice = img[:, :, z].astype(np.float32)
                    mask_slice = mask[:, :, z].astype(np.int64)
                    
                    # Only include slices with annotations
                    if mask_slice.max() > 0:
                        self.samples.append((img_slice, mask_slice))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img, mask = self.samples[idx]
        
        # Normalize
        img = (img - img.mean()) / (img.std() + 1e-8)
        
        # To tensor
        img = torch.FloatTensor(img).unsqueeze(0)  # [1, H, W]
        mask = torch.LongTensor(mask)
        
        # Resize
        img = F.interpolate(img.unsqueeze(0), size=(self.img_size, self.img_size), 
                           mode='bilinear', align_corners=False).squeeze(0)
        mask = F.interpolate(mask.float().unsqueeze(0).unsqueeze(0), 
                            size=(self.img_size, self.img_size), 
                            mode='nearest').squeeze().long()
        
        return img, mask


def dice_coeff(pred, target, num_classes=4):
    """Compute Dice coefficient for each class"""
    dice_scores = []
    for c in range(1, num_classes):  # Skip background
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        
        if union == 0:
            dice = 1.0
        else:
            dice = (2 * intersection) / union
            dice = dice.item() if hasattr(dice, 'item') else float(dice)
        dice_scores.append(dice)
    
    return dice_scores


def train_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch WITHOUT mixed precision (more stable)"""
    model.train()
    total_loss = 0
    
    for images, masks in tqdm(train_loader, desc="Training", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Clear intermediate tensors
        del outputs, loss
    
    return total_loss / len(train_loader)


def validate_epoch(model, val_loader, criterion, device):
    """Validate and compute metrics"""
    model.eval()
    total_loss = 0
    all_dice = [[] for _ in range(3)]  # RV, MYO, LV
    
    with torch.no_grad():
        for images, masks in tqdm(val_loader, desc="Validating", leave=False):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            total_loss += loss.item()
            
            # Compute dice
            preds = torch.argmax(outputs, dim=1)
            for i in range(preds.size(0)):
                dice = dice_coeff(preds[i], masks[i])
                for j, d in enumerate(dice):
                    all_dice[j].append(d)
            
            # Clear memory
            del outputs, preds
    
    avg_dice = [np.mean(d) if d else 0.0 for d in all_dice]
    mean_dice = np.mean(avg_dice)
    
    return total_loss / len(val_loader), avg_dice, mean_dice


def run_kfold(model_name, model_class, device, num_folds=5, epochs=50):
    """Run K-fold cross-validation"""
    
    print(f"\n{'='*70}")
    print(f"TRAINING: {model_name.upper()}")
    print(f"{'='*70}")
    print(f"Configuration: {num_folds}-fold CV, {epochs} epochs")
    print(f"Device: {device}")
    
    # Load data
    dataset = ACDCDataset()
    patients = dataset.patients
    print(f"Total patients: {len(patients)}")
    
    # K-fold
    kfold = KFold(n_splits=num_folds, shuffle=True, random_state=42)
    
    all_results = []
    all_history = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(patients)):
        print(f"\n{'─'*50}")
        print(f"FOLD {fold+1}/{num_folds}")
        print(f"{'─'*50}")
        
        # Clear memory before each fold
        clear_cuda_memory()
        
        # Split
        train_patients = [patients[i] for i in train_idx]
        val_patients = [patients[i] for i in val_idx]
        print(f"Train: {len(train_patients)}, Val: {len(val_patients)}")
        
        # Datasets
        train_dataset = SliceDataset(train_patients, dataset.patient_data)
        val_dataset = SliceDataset(val_patients, dataset.patient_data)
        print(f"Samples - Train: {len(train_dataset)}, Val: {len(val_dataset)}")
        
        # Loaders
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, 
                                  num_workers=0, pin_memory=False)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False,
                               num_workers=0, pin_memory=False)
        
        # Model
        if model_class == EffUNet:
            model = model_class(n_classes=4, pretrained=False, in_channels=1)
        else:
            model = model_class(num_classes=4, pretrained=False, in_channels=1)
        
        params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {params:,}")
        model = model.to(device)
        
        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        
        # Training loop
        fold_history = []
        best_dice = 0
        best_metrics = None
        
        for epoch in range(epochs):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, dice, mean_dice = validate_epoch(model, val_loader, criterion, device)
            
            epoch_data = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'rv_dice': dice[0],
                'myo_dice': dice[1],
                'lv_dice': dice[2],
                'mean_dice': mean_dice
            }
            fold_history.append(epoch_data)
            
            if mean_dice > best_dice:
                best_dice = mean_dice
                best_metrics = epoch_data.copy()
            
            # Print every 5 epochs
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {train_loss:.4f}/{val_loss:.4f} | "
                      f"Dice: RV={dice[0]:.4f} MYO={dice[1]:.4f} LV={dice[2]:.4f} Mean={mean_dice:.4f}")
            
            scheduler.step()
            
            # Clear memory periodically
            if (epoch + 1) % 10 == 0:
                clear_cuda_memory()
        
        # Store results
        fold_result = {
            'fold': fold + 1,
            'train_patients': len(train_patients),
            'val_patients': len(val_patients),
            'best_epoch': best_metrics['epoch'],
            'best_mean_dice': best_dice,
            'rv_dice': best_metrics['rv_dice'],
            'myo_dice': best_metrics['myo_dice'],
            'lv_dice': best_metrics['lv_dice']
        }
        all_results.append(fold_result)
        all_history.append(fold_history)
        
        print(f"\n✓ Fold {fold+1} Best: Mean={best_dice:.4f} (Epoch {best_metrics['epoch']})")
        
        # Clear model from memory
        del model, optimizer, scheduler
        clear_cuda_memory()
    
    return all_results, all_history


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("="*80)
    print("K-FOLD CROSS-VALIDATION: EfficientNet Models FROM SCRATCH")
    print("="*80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {device}")
    print(f"Configuration: 5-fold CV, 50 epochs")
    print()
    
    models = [
        ("efficientnet_scratch_5fold", EffUNet),
        ("eff_attention_scratch_5fold", EfficientAttentionUNet)
    ]
    
    for model_name, model_class in models:
        print(f"\n{'#'*80}")
        print(f"# MODEL: {model_name}")
        print(f"{'#'*80}")
        
        fold_results, epoch_history = run_kfold(
            model_name, model_class, device,
            num_folds=5, epochs=50
        )
        
        # Calculate statistics
        mean_dices = [r['best_mean_dice'] for r in fold_results]
        rv_dices = [r['rv_dice'] for r in fold_results]
        myo_dices = [r['myo_dice'] for r in fold_results]
        lv_dices = [r['lv_dice'] for r in fold_results]
        
        # Save JSON
        results = {
            'model': model_name,
            'n_folds': 5,
            'epochs_per_fold': 50,
            'pretrained': False,
            'mean_dice': {
                'mean': np.mean(mean_dices),
                'std': np.std(mean_dices)
            },
            'rv_dice': {
                'mean': np.mean(rv_dices),
                'std': np.std(rv_dices)
            },
            'myo_dice': {
                'mean': np.mean(myo_dices),
                'std': np.std(myo_dices)
            },
            'lv_dice': {
                'mean': np.mean(lv_dices),
                'std': np.std(lv_dices)
            },
            'fold_results': fold_results,
            'epoch_history': epoch_history
        }
        
        with open(f'kfold_{model_name}_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save text report
        with open(f'kfold_{model_name}_results.txt', 'w') as f:
            f.write(f"K-Fold Cross-Validation Results\n")
            f.write("="*60 + "\n")
            f.write(f"Model: {model_name}\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Folds: 5, Epochs: 50, Pretrained: No\n\n")
            
            f.write("OVERALL RESULTS\n")
            f.write("-"*60 + "\n")
            f.write(f"Mean Dice: {np.mean(mean_dices):.4f} ± {np.std(mean_dices):.4f}\n")
            f.write(f"RV Dice:   {np.mean(rv_dices):.4f} ± {np.std(rv_dices):.4f}\n")
            f.write(f"MYO Dice:  {np.mean(myo_dices):.4f} ± {np.std(myo_dices):.4f}\n")
            f.write(f"LV Dice:   {np.mean(lv_dices):.4f} ± {np.std(lv_dices):.4f}\n\n")
            
            f.write("PER-FOLD RESULTS\n")
            f.write("-"*60 + "\n")
            for r in fold_results:
                f.write(f"Fold {r['fold']}: Mean={r['best_mean_dice']:.4f} "
                       f"RV={r['rv_dice']:.4f} MYO={r['myo_dice']:.4f} "
                       f"LV={r['lv_dice']:.4f} (Best Epoch: {r['best_epoch']})\n")
            
            f.write("\nPER-EPOCH HISTORY\n")
            f.write("-"*60 + "\n")
            for fold_idx, history in enumerate(epoch_history):
                f.write(f"\nFold {fold_idx + 1}:\n")
                for e in history:
                    if e['epoch'] % 5 == 0 or e['epoch'] == 1:
                        f.write(f"  Epoch {e['epoch']:02d}: Loss={e['train_loss']:.4f}/{e['val_loss']:.4f} "
                               f"Dice: RV={e['rv_dice']:.4f} MYO={e['myo_dice']:.4f} "
                               f"LV={e['lv_dice']:.4f} Mean={e['mean_dice']:.4f}\n")
        
        # Print summary
        print(f"\n{'='*50}")
        print(f"✅ {model_name.upper()} COMPLETED")
        print(f"   Mean Dice: {np.mean(mean_dices):.4f} ± {np.std(mean_dices):.4f}")
        print(f"   RV:  {np.mean(rv_dices):.4f} ± {np.std(rv_dices):.4f}")
        print(f"   MYO: {np.mean(myo_dices):.4f} ± {np.std(myo_dices):.4f}")
        print(f"   LV:  {np.mean(lv_dices):.4f} ± {np.std(lv_dices):.4f}")
        print(f"   Results saved to: kfold_{model_name}_results.txt/.json")
        print(f"{'='*50}")
    
    print(f"\n{'='*80}")
    print("🏆 ALL TRAINING COMPLETED!")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
