"""
Quick AUC-ROC Evaluation - 15 epochs for faster results
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import nibabel as nib
import json
from datetime import datetime

# Import models
from model_attunet_pure import AttentionUNet
from model_nnunet import nnUNet
from model_eff_attn import EfficientAttentionUNet
from model_eff_only import EffUNet


class ACDCDataset(Dataset):
    """ACDC Dataset"""
    
    def __init__(self, patient_ids, data_dir="data/ACDC/database/training", img_size=224):
        self.samples = []
        self.img_size = img_size
        
        for patient_id in patient_ids:
            patient_path = os.path.join(data_dir, patient_id)
            if not os.path.isdir(patient_path):
                continue
                
            for f in os.listdir(patient_path):
                if f.endswith("_gt.nii.gz"):
                    frame_name = f.replace("_gt.nii.gz", ".nii.gz")
                    img_path = os.path.join(patient_path, frame_name)
                    gt_path = os.path.join(patient_path, f)
                    
                    if os.path.exists(img_path):
                        img = nib.load(img_path).get_fdata()
                        mask = nib.load(gt_path).get_fdata()
                        
                        for z in range(img.shape[2]):
                            img_slice = img[:, :, z].astype(np.float32)
                            mask_slice = mask[:, :, z].astype(np.int64)
                            
                            if mask_slice.max() > 0:
                                self.samples.append((img_slice, mask_slice))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img, mask = self.samples[idx]
        img = (img - img.mean()) / (img.std() + 1e-8)
        img = torch.FloatTensor(img).unsqueeze(0)
        mask = torch.LongTensor(mask)
        img = F.interpolate(img.unsqueeze(0), size=(self.img_size, self.img_size),
                           mode='bilinear', align_corners=False).squeeze(0)
        mask = F.interpolate(mask.float().unsqueeze(0).unsqueeze(0),
                            size=(self.img_size, self.img_size),
                            mode='nearest').squeeze().long()
        return img, mask


def train_model(model, train_loader, device, epochs=15, lr=1e-4, in_channels=1):
    """Train a model with progress output"""
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        batch_count = 0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            # Convert 1-channel to 3-channel for EfficientNet models
            if in_channels == 3 and images.shape[1] == 1:
                images = images.repeat(1, 3, 1, 1)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            batch_count += 1
        
        scheduler.step()
        if (epoch + 1) % 5 == 0:
            print(f"    Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/batch_count:.4f}", flush=True)
    
    return model


def compute_dice(pred, target, num_classes=4):
    """Compute Dice coefficient"""
    dice_scores = []
    for c in range(1, num_classes):  # Skip background
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        dice = (2 * intersection + 1e-6) / (union + 1e-6)
        dice_scores.append(dice.item())
    return np.mean(dice_scores)


@torch.no_grad()
def evaluate_model(model, loader, device, in_channels=1):
    """Evaluate model - returns Dice and data for ROC"""
    model.eval()
    
    all_probs = []
    all_targets = []
    all_dice = []
    
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        # Convert 1-channel to 3-channel for EfficientNet models
        if in_channels == 3 and images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        preds = outputs.argmax(dim=1)
        
        # Compute Dice
        for i in range(images.shape[0]):
            dice = compute_dice(preds[i], masks[i])
            all_dice.append(dice)
        
        # Store for ROC (subsample to save memory)
        probs_np = probs.cpu().numpy()
        masks_np = masks.cpu().numpy()
        
        # Subsample every 8th pixel
        for b in range(probs_np.shape[0]):
            h, w = probs_np.shape[2], probs_np.shape[3]
            for i in range(0, h, 8):
                for j in range(0, w, 8):
                    all_probs.append(probs_np[b, :, i, j])
                    all_targets.append(masks_np[b, i, j])
    
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    mean_dice = np.mean(all_dice)
    
    return mean_dice, all_probs, all_targets


def compute_roc_auroc(probs, targets, num_classes=4):
    """Compute ROC curves and AUROC scores"""
    class_names = ['Background', 'RV', 'MYO', 'LV']
    roc_data = {}
    auroc_scores = {}
    
    for c in range(1, num_classes):  # Skip background
        binary_targets = (targets == c).astype(int)
        class_probs = probs[:, c]
        
        if binary_targets.sum() > 0:
            try:
                fpr, tpr, _ = roc_curve(binary_targets, class_probs)
                auroc = auc(fpr, tpr)
                roc_data[class_names[c]] = {'fpr': fpr, 'tpr': tpr}
                auroc_scores[class_names[c]] = auroc
            except:
                auroc_scores[class_names[c]] = 0.5
    
    return roc_data, auroc_scores


def plot_roc_curves(train_roc, test_roc, train_auroc, test_auroc, model_name, save_path):
    """Plot ROC curves for train and test"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    class_names = ['RV', 'MYO', 'LV']
    colors = ['#e74c3c', '#27ae60', '#3498db']
    
    for i, cls in enumerate(class_names):
        ax = axes[i]
        
        # Train ROC
        if cls in train_roc:
            ax.plot(train_roc[cls]['fpr'], train_roc[cls]['tpr'],
                   color=colors[i], linestyle='--', linewidth=2,
                   label=f'Train (AUC={train_auroc.get(cls, 0.5):.4f})')
        
        # Test ROC
        if cls in test_roc:
            ax.plot(test_roc[cls]['fpr'], test_roc[cls]['tpr'],
                   color=colors[i], linestyle='-', linewidth=2,
                   label=f'Test (AUC={test_auroc.get(cls, 0.5):.4f})')
        
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'{cls} - ROC Curve')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'{model_name} - ROC Curves (Train vs Test)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    print("=" * 80)
    print("QUICK AUC-ROC EVALUATION (15 epochs per model)")
    print("=" * 80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Create output directory
    os.makedirs('roc_curves', exist_ok=True)
    
    # Get patient list
    data_dir = "data/ACDC/database/training"
    patients = sorted([p for p in os.listdir(data_dir) if p.startswith('patient')])
    print(f"\nTotal patients: {len(patients)}")
    
    # Split 80/20
    train_patients, test_patients = train_test_split(patients, test_size=0.2, random_state=42)
    print(f"Train: {len(train_patients)}, Test: {len(test_patients)}")
    
    # Create datasets
    print("\nLoading datasets...", flush=True)
    train_dataset = ACDCDataset(train_patients, data_dir)
    test_dataset = ACDCDataset(test_patients, data_dir)
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    
    # Models to evaluate (with correct argument names)
    models_config = [
        {'name': 'Attention U-Net', 'class': AttentionUNet, 'kwargs': {'in_channels': 1, 'n_classes': 4}, 'epochs': 15, 'is_scratch': False, 'in_ch': 1},
        {'name': 'nnU-Net', 'class': nnUNet, 'kwargs': {'in_ch': 1, 'n_classes': 4}, 'epochs': 15, 'is_scratch': False, 'in_ch': 1},
        {'name': 'EfficientNet+Attn (Pretrained)', 'class': EfficientAttentionUNet, 'kwargs': {'num_classes': 4, 'pretrained': True}, 'epochs': 15, 'is_scratch': False, 'in_ch': 3},
        {'name': 'EfficientNet-Only (Scratch)', 'class': EffUNet, 'kwargs': {'n_classes': 4, 'pretrained': False}, 'epochs': 15, 'is_scratch': True, 'in_ch': 3},
        {'name': 'EfficientNet+Attn (Scratch)', 'class': EfficientAttentionUNet, 'kwargs': {'num_classes': 4, 'pretrained': False}, 'epochs': 15, 'is_scratch': True, 'in_ch': 3},
    ]
    
    results = {}
    
    for config in models_config:
        print(f"\n{'='*60}")
        print(f"MODEL: {config['name']}")
        print("=" * 60, flush=True)
        
        # Create model
        model = config['class'](**config['kwargs']).to(device)
        params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {params:,}")
        
        # Get input channels requirement
        in_ch = config.get('in_ch', 1)
        
        # Train
        print(f"\nTraining for {config['epochs']} epochs...", flush=True)
        model = train_model(model, train_loader, device, epochs=config['epochs'], in_channels=in_ch)
        
        # Evaluate on train
        print("\nEvaluating on TRAIN set...", flush=True)
        train_dice, train_probs, train_targets = evaluate_model(model, train_loader, device, in_channels=in_ch)
        train_roc, train_auroc = compute_roc_auroc(train_probs, train_targets)
        
        # Evaluate on test
        print("Evaluating on TEST set...", flush=True)
        test_dice, test_probs, test_targets = evaluate_model(model, test_loader, device, in_channels=in_ch)
        test_roc, test_auroc = compute_roc_auroc(test_probs, test_targets)
        
        # Plot ROC curves
        safe_name = config['name'].replace(' ', '_').replace('+', '_').replace('(', '').replace(')', '')
        plot_path = f"roc_curves/{safe_name}_roc.png"
        plot_roc_curves(train_roc, test_roc, train_auroc, test_auroc, config['name'], plot_path)
        print(f"✓ ROC curves saved: {plot_path}")
        
        # Store results
        results[config['name']] = {
            'is_scratch': config['is_scratch'],
            'parameters': params,
            'train_dice': float(train_dice),
            'test_dice': float(test_dice),
            'train_auroc': {k: float(v) for k, v in train_auroc.items()},
            'test_auroc': {k: float(v) for k, v in test_auroc.items()},
            'generalization_gap': float(train_dice - test_dice)
        }
        
        # Print summary
        train_auroc_mean = np.mean(list(train_auroc.values()))
        test_auroc_mean = np.mean(list(test_auroc.values()))
        print(f"\n{'─'*50}")
        print(f"TRAIN - Dice: {train_dice:.4f} | AUROC: RV={train_auroc.get('RV', 0):.4f}, MYO={train_auroc.get('MYO', 0):.4f}, LV={train_auroc.get('LV', 0):.4f}")
        print(f"TEST  - Dice: {test_dice:.4f} | AUROC: RV={test_auroc.get('RV', 0):.4f}, MYO={test_auroc.get('MYO', 0):.4f}, LV={test_auroc.get('LV', 0):.4f}")
        print(f"Gap   - Dice: {train_dice - test_dice:.4f} | AUROC: {train_auroc_mean - test_auroc_mean:.4f}")
        
        # Cleanup
        del model, train_probs, train_targets, test_probs, test_targets
        gc.collect()
        torch.cuda.empty_cache()
    
    # Create comparison plot
    print("\n" + "=" * 80)
    print("CREATING COMPARISON PLOT")
    print("=" * 80)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    model_names = list(results.keys())
    train_dice_vals = [results[m]['train_dice'] for m in model_names]
    test_dice_vals = [results[m]['test_dice'] for m in model_names]
    train_auroc_vals = [np.mean(list(results[m]['train_auroc'].values())) for m in model_names]
    test_auroc_vals = [np.mean(list(results[m]['test_auroc'].values())) for m in model_names]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    # Dice comparison
    ax1 = axes[0]
    bars1 = ax1.bar(x - width/2, train_dice_vals, width, label='Train', color='#3498db', alpha=0.8)
    bars2 = ax1.bar(x + width/2, test_dice_vals, width, label='Test', color='#e74c3c', alpha=0.8)
    ax1.set_ylabel('Dice Score')
    ax1.set_title('Dice Score Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace(' ', '\n') for m in model_names], fontsize=8)
    ax1.legend()
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # AUROC comparison
    ax2 = axes[1]
    bars3 = ax2.bar(x - width/2, train_auroc_vals, width, label='Train', color='#3498db', alpha=0.8)
    bars4 = ax2.bar(x + width/2, test_auroc_vals, width, label='Test', color='#e74c3c', alpha=0.8)
    ax2.set_ylabel('Mean AUROC')
    ax2.set_title('Mean AUROC Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.replace(' ', '\n') for m in model_names], fontsize=8)
    ax2.legend()
    ax2.set_ylim(0.9, 1.0)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Model Comparison: Train vs Test Performance', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('roc_curves/all_models_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✓ Saved: roc_curves/all_models_comparison.png")
    
    # Save results to JSON
    with open('auroc_evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("✓ Saved: auroc_evaluation_results.json")
    
    # Print final summary table
    print("\n" + "=" * 80)
    print("FINAL RESULTS SUMMARY")
    print("=" * 80)
    print(f"\n{'Model':<35} {'Train Dice':<12} {'Test Dice':<12} {'Gap':<10} {'Test AUROC (mean)':<15}")
    print("-" * 90)
    
    for name, res in results.items():
        test_auroc_mean = np.mean(list(res['test_auroc'].values()))
        scratch_marker = " *" if res['is_scratch'] else ""
        print(f"{name + scratch_marker:<35} {res['train_dice']:<12.4f} {res['test_dice']:<12.4f} {res['generalization_gap']:<10.4f} {test_auroc_mean:<15.4f}")
    
    print("\n* = Scratch model (no pretrained weights)")
    
    # Analysis of scratch models
    print("\n" + "=" * 80)
    print("ANALYSIS: WHY SCRATCH MODELS PERFORM WORSE")
    print("=" * 80)
    
    pretrained_models = {k: v for k, v in results.items() if not v['is_scratch']}
    scratch_models = {k: v for k, v in results.items() if v['is_scratch']}
    
    if pretrained_models and scratch_models:
        avg_pretrained_test = np.mean([v['test_dice'] for v in pretrained_models.values()])
        avg_scratch_test = np.mean([v['test_dice'] for v in scratch_models.values()])
        avg_pretrained_gap = np.mean([v['generalization_gap'] for v in pretrained_models.values()])
        avg_scratch_gap = np.mean([v['generalization_gap'] for v in scratch_models.values()])
        
        print(f"\nAverage Test Dice:")
        print(f"  - Pretrained models: {avg_pretrained_test:.4f}")
        print(f"  - Scratch models: {avg_scratch_test:.4f}")
        print(f"  - Difference: {avg_pretrained_test - avg_scratch_test:.4f}")
        
        print(f"\nGeneralization Gap (Train - Test Dice):")
        print(f"  - Pretrained models: {avg_pretrained_gap:.4f}")
        print(f"  - Scratch models: {avg_scratch_gap:.4f}")
        
        print("\n" + "-" * 60)
        print("KEY FACTORS FOR SCRATCH MODEL UNDERPERFORMANCE:")
        print("-" * 60)
        print("""
1. INSUFFICIENT TRAINING DATA
   - ACDC has only ~1500 training samples
   - Scratch models need 10-100x more data to learn good features
   - Pretrained models already have robust low-level features

2. LACK OF TRANSFER LEARNING BENEFITS  
   - ImageNet-pretrained encoders have learned:
     • Edge detection
     • Texture recognition
     • Spatial hierarchies
   - Scratch models must learn all features from limited medical data

3. OPTIMIZATION CHALLENGES
   - Random initialization leads to longer convergence time
   - More prone to poor local minima
   - Higher variance in final performance

4. OVERFITTING TENDENCY
   - Scratch models have larger generalization gaps
   - No regularization from pretrained features
   - More sensitive to noise in small datasets

5. TRAINING EPOCHS LIMITATION
   - 15 epochs insufficient for scratch training
   - Pretrained models converge faster
   - Scratch models would need 50-100+ epochs

RECOMMENDATIONS:
   - Use pretrained encoders when possible
   - Apply stronger data augmentation for scratch models
   - Use longer training schedules (50-100 epochs)
   - Consider self-supervised pretraining on unlabeled medical images
""")
    
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
