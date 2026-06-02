"""
FAST K-Fold Cross-Validation for EfficientNet models WITHOUT pretrained weights
Optimizations:
- Mixed Precision (FP16) for 2-3x speedup
- 3 folds instead of 5
- 25 epochs instead of 50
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
                    self.patients.append(folder)
                    self.patient_data[folder] = self._load_patient(patient_path)
    
    def _load_patient(self, patient_path):
        frames = []
        for f in os.listdir(patient_path):
            if f.endswith("_gt.nii.gz"):
                gt_path = os.path.join(patient_path, f)
                img_path = gt_path.replace("_gt.nii.gz", ".nii.gz")
                
                if os.path.exists(img_path):
                    try:
                        img_nii = nib.load(img_path)
                        gt_nii = nib.load(gt_path)
                        img_data = img_nii.get_fdata()
                        gt_data = gt_nii.get_fdata()
                        frames.append((img_data, gt_data))
                    except:
                        pass
        return frames
    
    def get_patient_slices(self, patient_list):
        slices = []
        for patient in patient_list:
            for img, gt in self.patient_data[patient]:
                for s in range(img.shape[2]):
                    slices.append((img[:, :, s], gt[:, :, s], patient))
        return slices


class SliceDataset2D(Dataset):
    """Fast 2D slice dataset"""
    
    def __init__(self, slices, img_size=256):
        self.slices = slices
        self.img_size = img_size
    
    def __len__(self):
        return len(self.slices)
    
    def __getitem__(self, idx):
        img, mask, _ = self.slices[idx]
        
        img = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()
        mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
        
        img = F.interpolate(img, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        mask = F.interpolate(mask, size=(self.img_size, self.img_size), mode='nearest')
        
        img = img.squeeze(0)
        mask = mask.squeeze(0).squeeze(0).long()
        
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        
        img = img.repeat(3, 1, 1)
        
        return img, mask


def dice_score(pred, target, num_classes=4):
    """Compute per-class Dice scores"""
    pred = torch.argmax(pred, dim=1)
    dice = []
    for c in range(1, num_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        if union > 0:
            dice.append((2 * intersection / (union + 1e-5)).item())
        else:
            dice.append(1.0 if target_c.sum() == 0 else 0.0)
    return dice


def combined_loss(pred, target, num_classes=4):
    """Combined CE + Dice Loss"""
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


def train_one_epoch_fast(model, loader, optimizer, scaler, device):
    """Fast training with mixed precision"""
    model.train()
    total_loss = 0
    
    for imgs, masks in tqdm(loader, desc="Training", leave=False):
        imgs, masks = imgs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        with autocast():
            outputs = model(imgs)
            loss = combined_loss(outputs, masks)
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)


def validate_fast(model, loader, device):
    """Fast validation with mixed precision"""
    model.eval()
    all_dice = []
    
    with torch.no_grad():
        for imgs, masks in tqdm(loader, desc="Validating", leave=False):
            imgs, masks = imgs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            
            with autocast():
                outputs = model(imgs)
            
            dice = dice_score(outputs, masks)
            all_dice.append(dice)
    
    return np.array(all_dice).mean(axis=0)


def run_fast_kfold(model_name, n_folds=3, epochs=25, batch_size=16, lr=1e-4, output_file=None):
    """Fast K-fold cross-validation with mixed precision"""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"\n{'='*60}")
    print(f"FAST K-Fold: {model_name.upper()}")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Folds: {n_folds}, Epochs: {epochs}")
    print(f"Batch size: {batch_size}, LR: {lr}")
    print(f"Mixed Precision: ENABLED")
    print(f"cuDNN Benchmark: ENABLED")
    
    dataset = ACDCPatientDataset()
    patients = np.array(dataset.patients)
    print(f"Total patients: {len(patients)}")
    
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(patients)):
        print(f"\n--- Fold {fold+1}/{n_folds} ---")
        
        train_patients = patients[train_idx].tolist()
        val_patients = patients[val_idx].tolist()
        
        print(f"Train: {len(train_patients)}, Val: {len(val_patients)}")
        
        train_data = dataset.get_patient_slices(train_patients)
        val_data = dataset.get_patient_slices(val_patients)
        
        print(f"Train samples: {len(train_data)}, Val samples: {len(val_data)}")
        
        train_dataset = SliceDataset2D(train_data, img_size=256)
        val_dataset = SliceDataset2D(val_data, img_size=256)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                                  num_workers=4, pin_memory=True, persistent_workers=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=2, pin_memory=True, persistent_workers=True)
        
        # Create model WITHOUT pretrained weights
        if model_name == "efficientnet_scratch":
            model = EffUNet(n_classes=4, pretrained=False).to(device)
        elif model_name == "eff_attention_scratch":
            model = EfficientAttentionUNet(num_classes=4, pretrained=False).to(device)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        num_params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {num_params:,}")
        
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = GradScaler()
        
        best_dice = 0
        best_scores = None
        
        for epoch in range(epochs):
            train_loss = train_one_epoch_fast(model, train_loader, optimizer, scaler, device)
            val_dice = validate_fast(model, val_loader, device)
            scheduler.step()
            
            mean_dice = val_dice.mean()
            
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:03d}/{epochs}  Loss={train_loss:.4f}  "
                      f"RV={val_dice[0]:.4f} MYO={val_dice[1]:.4f} LV={val_dice[2]:.4f}  Mean={mean_dice:.4f}")
            
            if mean_dice > best_dice:
                best_dice = mean_dice
                best_scores = val_dice.copy()
        
        fold_results.append({
            "fold": fold + 1,
            "best_mean_dice": best_dice,
            "rv": best_scores[0],
            "myo": best_scores[1],
            "lv": best_scores[2],
            "train_patients": train_patients,
            "val_patients": val_patients
        })
        
        print(f"Fold {fold+1} Best: Mean={best_dice:.4f} RV={best_scores[0]:.4f} "
              f"MYO={best_scores[1]:.4f} LV={best_scores[2]:.4f}")
        
        # Clear memory
        del model, optimizer, scheduler, scaler
        torch.cuda.empty_cache()
    
    # Aggregate results
    mean_dices = [r["best_mean_dice"] for r in fold_results]
    rv_dices = [r["rv"] for r in fold_results]
    myo_dices = [r["myo"] for r in fold_results]
    lv_dices = [r["lv"] for r in fold_results]
    
    results = {
        "model": model_name,
        "n_folds": n_folds,
        "epochs_per_fold": epochs,
        "pretrained": False,
        "mean_dice": {"mean": np.mean(mean_dices), "std": np.std(mean_dices)},
        "rv_dice": {"mean": np.mean(rv_dices), "std": np.std(rv_dices)},
        "myo_dice": {"mean": np.mean(myo_dices), "std": np.std(myo_dices)},
        "lv_dice": {"mean": np.mean(lv_dices), "std": np.std(lv_dices)},
        "fold_results": fold_results
    }
    
    # Print final results
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS: {model_name.upper()}")
    print(f"{'='*60}")
    print(f"Mean Dice: {results['mean_dice']['mean']:.4f} ± {results['mean_dice']['std']:.4f}")
    print(f"RV Dice:   {results['rv_dice']['mean']:.4f} ± {results['rv_dice']['std']:.4f}")
    print(f"MYO Dice:  {results['myo_dice']['mean']:.4f} ± {results['myo_dice']['std']:.4f}")
    print(f"LV Dice:   {results['lv_dice']['mean']:.4f} ± {results['lv_dice']['std']:.4f}")
    
    # Save results
    if output_file:
        with open(f"{output_file}.json", "w") as f:
            json.dump(results, f, indent=2)
        
        with open(f"{output_file}.txt", "w") as f:
            f.write(f"FAST K-Fold Results: {model_name}\n")
            f.write(f"{'='*60}\n")
            f.write(f"Pretrained: NO (from scratch)\n")
            f.write(f"Folds: {n_folds}, Epochs: {epochs}\n")
            f.write(f"Mixed Precision: YES\n\n")
            f.write(f"Mean Dice: {results['mean_dice']['mean']:.4f} ± {results['mean_dice']['std']:.4f}\n")
            f.write(f"RV Dice:   {results['rv_dice']['mean']:.4f} ± {results['rv_dice']['std']:.4f}\n")
            f.write(f"MYO Dice:  {results['myo_dice']['mean']:.4f} ± {results['myo_dice']['std']:.4f}\n")
            f.write(f"LV Dice:   {results['lv_dice']['mean']:.4f} ± {results['lv_dice']['std']:.4f}\n")
        
        print(f"\nResults saved to {output_file}.txt and {output_file}.json")
    
    return results


def main():
    print("="*80)
    print("FAST K-FOLD: EfficientNet Models FROM SCRATCH (No Pretrained Weights)")
    print("="*80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nOptimizations:")
    print("  ✓ Mixed Precision (FP16) - 2-3x faster")
    print("  ✓ 3 folds (vs 5) - 40% faster")
    print("  ✓ 25 epochs (vs 50) - 50% faster")
    print("  ✓ cuDNN benchmark - faster convolutions")
    print("  ✓ Multi-worker DataLoader - faster loading")
    print()
    
    models = [
        ("efficientnet_scratch", "kfold_efficientnet_scratch_results"),
        ("eff_attention_scratch", "kfold_eff_attention_scratch_results"),
    ]
    
    all_results = []
    
    for model_name, output_prefix in models:
        print(f"\n{'#'*80}")
        print(f"# MODEL: {model_name}")
        print(f"{'#'*80}")
        
        try:
            results = run_fast_kfold(
                model_name=model_name,
                n_folds=3,
                epochs=25,
                batch_size=16,
                lr=1e-4,
                output_file=output_prefix
            )
            all_results.append(results)
            print(f"\n✅ {model_name} COMPLETED!")
            
        except Exception as e:
            print(f"\n❌ {model_name} FAILED: {e}")
            import traceback
            traceback.print_exc()
    
    # Final comparison
    print("\n" + "="*80)
    print("FINAL COMPARISON: FROM-SCRATCH TRAINING")
    print("="*80)
    print(f"{'Model':<30} {'Mean Dice':<15} {'RV':<10} {'MYO':<10} {'LV':<10}")
    print("-"*80)
    
    for r in all_results:
        print(f"{r['model']:<30} {r['mean_dice']['mean']:.4f}±{r['mean_dice']['std']:.4f}   "
              f"{r['rv_dice']['mean']:.4f}    {r['myo_dice']['mean']:.4f}    {r['lv_dice']['mean']:.4f}")
    
    print("="*80)
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
