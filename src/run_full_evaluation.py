"""
FULL K-Fold Cross-Validation for EfficientNet models FROM SCRATCH
- 5-fold cross-validation
- 50 epochs per fold
- Complete metrics: Dice, IoU, Precision, Recall, AUROC per class
- Detailed per-fold and per-epoch logging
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
from torch.amp import autocast, GradScaler
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
import nibabel as nib
from tqdm import tqdm
from datetime import datetime
import json

# Enable optimizations
cudnn.benchmark = True

# Import models
from model_eff_only import EffUNet
from model_eff_attn import EfficientAttentionUNet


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


def compute_metrics(pred, target, num_classes=4):
    """Compute comprehensive metrics for each class"""
    metrics = {
        'dice': [],
        'iou': [],
        'precision': [],
        'recall': [],
        'specificity': []
    }
    
    for class_id in range(1, num_classes):  # Skip background
        pred_mask = (pred == class_id).float()
        target_mask = (target == class_id).float()
        
        # True positives, false positives, false negatives, true negatives
        tp = (pred_mask * target_mask).sum()
        fp = (pred_mask * (1 - target_mask)).sum()
        fn = ((1 - pred_mask) * target_mask).sum()
        tn = ((1 - pred_mask) * (1 - target_mask)).sum()
        
        # Dice coefficient
        dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
        metrics['dice'].append(dice.item())
        
        # IoU (Jaccard)
        iou = tp / (tp + fp + fn + 1e-8)
        metrics['iou'].append(iou.item())
        
        # Precision
        precision = tp / (tp + fp + 1e-8)
        metrics['precision'].append(precision.item())
        
        # Recall (Sensitivity)
        recall = tp / (tp + fn + 1e-8)
        metrics['recall'].append(recall.item())
        
        # Specificity
        specificity = tn / (tn + fp + 1e-8)
        metrics['specificity'].append(specificity.item())
    
    return metrics


def compute_auroc(outputs, targets, num_classes=4):
    """Compute AUROC for each class"""
    # Softmax probabilities
    probs = F.softmax(outputs, dim=1)
    auroc_scores = []
    
    for class_id in range(1, num_classes):  # Skip background
        try:
            class_probs = probs[:, class_id].cpu().numpy().flatten()
            class_targets = (targets == class_id).cpu().numpy().flatten().astype(int)
            
            # Check if both classes are present
            if len(np.unique(class_targets)) > 1:
                auroc = roc_auc_score(class_targets, class_probs)
            else:
                auroc = 0.5  # Default when only one class present
            auroc_scores.append(auroc)
        except:
            auroc_scores.append(0.5)
    
    return auroc_scores


def train_epoch(model, train_loader, optimizer, criterion, scaler, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    for images, masks in tqdm(train_loader, desc="Training", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        with autocast(device_type='cuda'):
            outputs = model(images)
            loss = criterion(outputs, masks)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
    
    return total_loss / len(train_loader)


def validate_epoch(model, val_loader, criterion, device):
    """Validate and compute all metrics"""
    model.eval()
    total_loss = 0
    
    all_metrics = {
        'dice': [[] for _ in range(3)],
        'iou': [[] for _ in range(3)],
        'precision': [[] for _ in range(3)],
        'recall': [[] for _ in range(3)],
        'specificity': [[] for _ in range(3)]
    }
    all_auroc = [[] for _ in range(3)]
    
    with torch.no_grad():
        for images, masks in tqdm(val_loader, desc="Validating", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            
            with autocast(device_type='cuda'):
                outputs = model(images)
                loss = criterion(outputs, masks)
            
            total_loss += loss.item()
            
            # Compute metrics
            predictions = torch.argmax(outputs, dim=1)
            
            for i in range(predictions.size(0)):
                metrics = compute_metrics(predictions[i], masks[i])
                for key in all_metrics:
                    for j, score in enumerate(metrics[key]):
                        all_metrics[key][j].append(score)
            
            # AUROC
            auroc = compute_auroc(outputs, masks)
            for j, score in enumerate(auroc):
                all_auroc[j].append(score)
    
    # Average all metrics
    avg_metrics = {}
    for key in all_metrics:
        avg_metrics[key] = [np.mean(scores) if scores else 0.0 for scores in all_metrics[key]]
    
    avg_auroc = [np.mean(scores) if scores else 0.5 for scores in all_auroc]
    
    return total_loss / len(val_loader), avg_metrics, avg_auroc


def run_kfold(model_name, model_class, device, num_folds=5, epochs=50):
    """Run complete K-fold cross-validation"""
    
    print(f"\n{'='*70}")
    print(f"TRAINING: {model_name.upper()}")
    print(f"{'='*70}")
    print(f"Configuration: {num_folds}-fold CV, {epochs} epochs, batch_size=16, lr=1e-4")
    print(f"Device: {device}")
    
    # Load data
    dataset = ACDCDataset()
    patients = dataset.patients
    print(f"Total patients: {len(patients)}")
    
    # K-fold setup
    kfold = KFold(n_splits=num_folds, shuffle=True, random_state=42)
    
    # Store all results
    all_fold_results = []
    all_epoch_history = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(patients)):
        print(f"\n{'─'*50}")
        print(f"FOLD {fold+1}/{num_folds}")
        print(f"{'─'*50}")
        
        # Split patients
        train_patients = [patients[i] for i in train_idx]
        val_patients = [patients[i] for i in val_idx]
        print(f"Train patients: {len(train_patients)}, Val patients: {len(val_patients)}")
        
        # Create datasets
        train_dataset = SliceDataset(train_patients, dataset.patient_data)
        val_dataset = SliceDataset(val_patients, dataset.patient_data)
        print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
        
        # Data loaders (num_workers=0 for Windows compatibility)
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, 
                                  num_workers=0, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False,
                               num_workers=0, pin_memory=True)
        
        # Initialize model
        if model_class == EffUNet:
            model = model_class(n_classes=4, pretrained=False, in_channels=1)
        else:
            model = model_class(num_classes=4, pretrained=False, in_channels=1)
        
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {total_params:,}")
        model = model.to(device)
        
        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = GradScaler('cuda')
        
        # Epoch history for this fold
        fold_history = []
        best_dice = 0
        best_epoch_metrics = None
        
        for epoch in range(epochs):
            # Train
            train_loss = train_epoch(model, train_loader, optimizer, criterion, scaler, device)
            
            # Validate
            val_loss, metrics, auroc = validate_epoch(model, val_loader, criterion, device)
            
            # Mean dice
            mean_dice = np.mean(metrics['dice'])
            
            # Store epoch data
            epoch_data = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'dice': {
                    'RV': metrics['dice'][0],
                    'MYO': metrics['dice'][1],
                    'LV': metrics['dice'][2],
                    'Mean': mean_dice
                },
                'iou': {
                    'RV': metrics['iou'][0],
                    'MYO': metrics['iou'][1],
                    'LV': metrics['iou'][2],
                    'Mean': np.mean(metrics['iou'])
                },
                'precision': {
                    'RV': metrics['precision'][0],
                    'MYO': metrics['precision'][1],
                    'LV': metrics['precision'][2],
                    'Mean': np.mean(metrics['precision'])
                },
                'recall': {
                    'RV': metrics['recall'][0],
                    'MYO': metrics['recall'][1],
                    'LV': metrics['recall'][2],
                    'Mean': np.mean(metrics['recall'])
                },
                'auroc': {
                    'RV': auroc[0],
                    'MYO': auroc[1],
                    'LV': auroc[2],
                    'Mean': np.mean(auroc)
                }
            }
            fold_history.append(epoch_data)
            
            # Update best
            if mean_dice > best_dice:
                best_dice = mean_dice
                best_epoch_metrics = epoch_data.copy()
            
            # Print progress every 10 epochs
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1:02d}/{epochs} | "
                      f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                      f"Dice: RV={metrics['dice'][0]:.4f} MYO={metrics['dice'][1]:.4f} "
                      f"LV={metrics['dice'][2]:.4f} Mean={mean_dice:.4f} | "
                      f"AUROC: {np.mean(auroc):.4f}")
            
            scheduler.step()
        
        # Store fold results
        fold_result = {
            'fold': fold + 1,
            'train_patients': len(train_patients),
            'val_patients': len(val_patients),
            'train_samples': len(train_dataset),
            'val_samples': len(val_dataset),
            'best_epoch': best_epoch_metrics['epoch'],
            'best_metrics': best_epoch_metrics,
            'final_metrics': fold_history[-1]
        }
        all_fold_results.append(fold_result)
        all_epoch_history.append(fold_history)
        
        print(f"\nFold {fold+1} Best (Epoch {best_epoch_metrics['epoch']}): "
              f"Dice={best_dice:.4f}, AUROC={best_epoch_metrics['auroc']['Mean']:.4f}")
    
    return all_fold_results, all_epoch_history


def generate_report(model_name, fold_results, epoch_history):
    """Generate comprehensive results report"""
    
    # Calculate overall statistics
    best_dices = [f['best_metrics']['dice']['Mean'] for f in fold_results]
    best_aurocs = [f['best_metrics']['auroc']['Mean'] for f in fold_results]
    
    rv_dices = [f['best_metrics']['dice']['RV'] for f in fold_results]
    myo_dices = [f['best_metrics']['dice']['MYO'] for f in fold_results]
    lv_dices = [f['best_metrics']['dice']['LV'] for f in fold_results]
    
    rv_aurocs = [f['best_metrics']['auroc']['RV'] for f in fold_results]
    myo_aurocs = [f['best_metrics']['auroc']['MYO'] for f in fold_results]
    lv_aurocs = [f['best_metrics']['auroc']['LV'] for f in fold_results]
    
    rv_ious = [f['best_metrics']['iou']['RV'] for f in fold_results]
    myo_ious = [f['best_metrics']['iou']['MYO'] for f in fold_results]
    lv_ious = [f['best_metrics']['iou']['LV'] for f in fold_results]
    
    # Generate text report
    report = []
    report.append("="*80)
    report.append(f"COMPREHENSIVE K-FOLD VALIDATION RESULTS: {model_name.upper()}")
    report.append("="*80)
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Configuration: 5-fold cross-validation, 50 epochs per fold")
    report.append(f"Training: From scratch (NO pretrained weights)")
    report.append("")
    
    # Overall Summary
    report.append("-"*80)
    report.append("OVERALL SUMMARY")
    report.append("-"*80)
    report.append(f"Mean Dice Score:  {np.mean(best_dices):.4f} ± {np.std(best_dices):.4f}")
    report.append(f"Mean AUROC:       {np.mean(best_aurocs):.4f} ± {np.std(best_aurocs):.4f}")
    report.append("")
    
    # Per-class summary
    report.append("Per-Class Metrics (Mean ± Std across folds):")
    report.append(f"  Right Ventricle (RV):")
    report.append(f"    Dice:  {np.mean(rv_dices):.4f} ± {np.std(rv_dices):.4f}")
    report.append(f"    IoU:   {np.mean(rv_ious):.4f} ± {np.std(rv_ious):.4f}")
    report.append(f"    AUROC: {np.mean(rv_aurocs):.4f} ± {np.std(rv_aurocs):.4f}")
    report.append(f"  Myocardium (MYO):")
    report.append(f"    Dice:  {np.mean(myo_dices):.4f} ± {np.std(myo_dices):.4f}")
    report.append(f"    IoU:   {np.mean(myo_ious):.4f} ± {np.std(myo_ious):.4f}")
    report.append(f"    AUROC: {np.mean(myo_aurocs):.4f} ± {np.std(myo_aurocs):.4f}")
    report.append(f"  Left Ventricle (LV):")
    report.append(f"    Dice:  {np.mean(lv_dices):.4f} ± {np.std(lv_dices):.4f}")
    report.append(f"    IoU:   {np.mean(lv_ious):.4f} ± {np.std(lv_ious):.4f}")
    report.append(f"    AUROC: {np.mean(lv_aurocs):.4f} ± {np.std(lv_aurocs):.4f}")
    report.append("")
    
    # Per-fold detailed results
    report.append("-"*80)
    report.append("PER-FOLD RESULTS")
    report.append("-"*80)
    
    for fold in fold_results:
        report.append(f"\n>>> FOLD {fold['fold']}/5")
        report.append(f"    Train: {fold['train_patients']} patients ({fold['train_samples']} samples)")
        report.append(f"    Val:   {fold['val_patients']} patients ({fold['val_samples']} samples)")
        report.append(f"    Best Epoch: {fold['best_epoch']}/50")
        report.append(f"    ")
        report.append(f"    Best Metrics:")
        report.append(f"      Dice Scores:")
        report.append(f"        RV:   {fold['best_metrics']['dice']['RV']:.4f}")
        report.append(f"        MYO:  {fold['best_metrics']['dice']['MYO']:.4f}")
        report.append(f"        LV:   {fold['best_metrics']['dice']['LV']:.4f}")
        report.append(f"        Mean: {fold['best_metrics']['dice']['Mean']:.4f}")
        report.append(f"      IoU Scores:")
        report.append(f"        RV:   {fold['best_metrics']['iou']['RV']:.4f}")
        report.append(f"        MYO:  {fold['best_metrics']['iou']['MYO']:.4f}")
        report.append(f"        LV:   {fold['best_metrics']['iou']['LV']:.4f}")
        report.append(f"        Mean: {fold['best_metrics']['iou']['Mean']:.4f}")
        report.append(f"      AUROC Scores:")
        report.append(f"        RV:   {fold['best_metrics']['auroc']['RV']:.4f}")
        report.append(f"        MYO:  {fold['best_metrics']['auroc']['MYO']:.4f}")
        report.append(f"        LV:   {fold['best_metrics']['auroc']['LV']:.4f}")
        report.append(f"        Mean: {fold['best_metrics']['auroc']['Mean']:.4f}")
        report.append(f"      Precision:")
        report.append(f"        RV:   {fold['best_metrics']['precision']['RV']:.4f}")
        report.append(f"        MYO:  {fold['best_metrics']['precision']['MYO']:.4f}")
        report.append(f"        LV:   {fold['best_metrics']['precision']['LV']:.4f}")
        report.append(f"      Recall:")
        report.append(f"        RV:   {fold['best_metrics']['recall']['RV']:.4f}")
        report.append(f"        MYO:  {fold['best_metrics']['recall']['MYO']:.4f}")
        report.append(f"        LV:   {fold['best_metrics']['recall']['LV']:.4f}")
    
    report.append("")
    report.append("="*80)
    
    return "\n".join(report)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("="*80)
    print("COMPREHENSIVE K-FOLD EVALUATION")
    print("EfficientNet Models FROM SCRATCH (No Pretrained Weights)")
    print("="*80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {device}")
    print(f"Configuration: 5-fold CV, 50 epochs")
    print()
    
    models = [
        ("efficientnet_scratch", EffUNet),
        ("eff_attention_scratch", EfficientAttentionUNet)
    ]
    
    all_results = {}
    
    for model_name, model_class in models:
        print(f"\n{'#'*80}")
        print(f"# TRAINING: {model_name.upper()}")
        print(f"{'#'*80}")
        
        # Run K-fold
        fold_results, epoch_history = run_kfold(
            model_name, model_class, device,
            num_folds=5, epochs=50
        )
        
        # Generate and save report
        report = generate_report(model_name, fold_results, epoch_history)
        
        with open(f'results_{model_name}_full.txt', 'w') as f:
            f.write(report)
        
        # Save JSON
        json_data = {
            'model_name': model_name,
            'configuration': {
                'folds': 5,
                'epochs': 50,
                'pretrained': False,
                'batch_size': 16,
                'learning_rate': 1e-4
            },
            'fold_results': fold_results,
            'epoch_history': epoch_history
        }
        
        with open(f'results_{model_name}_full.json', 'w') as f:
            json.dump(json_data, f, indent=2)
        
        all_results[model_name] = {
            'fold_results': fold_results,
            'epoch_history': epoch_history
        }
        
        # Print summary
        best_dices = [f['best_metrics']['dice']['Mean'] for f in fold_results]
        best_aurocs = [f['best_metrics']['auroc']['Mean'] for f in fold_results]
        
        print(f"\n{'='*50}")
        print(f"✅ {model_name.upper()} COMPLETED")
        print(f"   Mean Dice: {np.mean(best_dices):.4f} ± {np.std(best_dices):.4f}")
        print(f"   Mean AUROC: {np.mean(best_aurocs):.4f} ± {np.std(best_aurocs):.4f}")
        print(f"   Results saved to: results_{model_name}_full.txt/.json")
        print(f"{'='*50}")
    
    print(f"\n{'='*80}")
    print("🏆 ALL TRAINING COMPLETED!")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
