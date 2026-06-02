"""
Proper AUC-ROC Evaluation - Trains models fresh and evaluates
This ensures we have valid weights that match the model architecture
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
from tqdm import tqdm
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


def train_model(model, train_loader, device, epochs=30, lr=1e-4):
    """Train a model"""
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        scheduler.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(train_loader):.4f}")
    
    return model


def evaluate_model(model, dataloader, device, num_classes=4):
    """Evaluate model and compute metrics"""
    model.eval()
    
    all_probs = [[] for _ in range(num_classes)]
    all_labels = [[] for _ in range(num_classes)]
    dice_scores = [[] for _ in range(num_classes - 1)]
    
    with torch.no_grad():
        for images, masks in dataloader:
            images, masks = images.to(device), masks.to(device)
            
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            # Collect for AUC-ROC (subsample)
            for c in range(num_classes):
                prob_c = probs[:, c].cpu().numpy().flatten()[::10]
                label_c = (masks == c).cpu().numpy().flatten()[::10].astype(np.int8)
                all_probs[c].extend(prob_c.tolist())
                all_labels[c].extend(label_c.tolist())
            
            # Compute Dice
            for i in range(preds.size(0)):
                for c in range(1, num_classes):
                    pred_c = (preds[i] == c).float()
                    target_c = (masks[i] == c).float()
                    
                    intersection = (pred_c * target_c).sum()
                    union = pred_c.sum() + target_c.sum()
                    
                    if union > 0:
                        dice = (2 * intersection / union).item()
                        dice_scores[c-1].append(dice)
    
    # Compute AUC-ROC
    auroc_scores = {}
    class_names = ['Background', 'RV', 'MYO', 'LV']
    
    for c in range(num_classes):
        try:
            labels = np.array(all_labels[c], dtype=np.int8)
            probs_arr = np.array(all_probs[c], dtype=np.float32)
            
            if len(np.unique(labels)) > 1:
                auroc = roc_auc_score(labels, probs_arr)
            else:
                auroc = float('nan')
            auroc_scores[class_names[c]] = auroc
        except:
            auroc_scores[class_names[c]] = float('nan')
    
    # Compute mean Dice
    mean_dice = {
        'RV': np.mean(dice_scores[0]) if dice_scores[0] else 0,
        'MYO': np.mean(dice_scores[1]) if dice_scores[1] else 0,
        'LV': np.mean(dice_scores[2]) if dice_scores[2] else 0
    }
    mean_dice['Mean'] = np.mean([mean_dice['RV'], mean_dice['MYO'], mean_dice['LV']])
    
    return auroc_scores, mean_dice, all_probs, all_labels


def plot_roc_curves(all_probs, all_labels, model_name, save_dir="roc_curves"):
    """Generate ROC curve plots"""
    os.makedirs(save_dir, exist_ok=True)
    
    class_names = ['Background', 'RV', 'MYO', 'LV']
    colors = ['gray', 'blue', 'green', 'red']
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle(f'ROC Curves - {model_name}', fontsize=14, fontweight='bold')
    
    auroc_values = []
    
    for c, (ax, name, color) in enumerate(zip(axes, class_names, colors)):
        labels = np.array(all_labels[c][::5], dtype=np.int8)
        probs = np.array(all_probs[c][::5], dtype=np.float32)
        
        if len(np.unique(labels)) > 1:
            fpr, tpr, _ = roc_curve(labels, probs)
            roc_auc = auc(fpr, tpr)
            auroc_values.append(roc_auc)
            
            ax.plot(fpr, tpr, color=color, lw=2, label=f'AUC = {roc_auc:.4f}')
            ax.plot([0, 1], [0, 1], 'k--', lw=1)
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'{name}')
            ax.legend(loc='lower right')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=20)
            ax.set_title(f'{name}')
            auroc_values.append(float('nan'))
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, f'{model_name.replace(" ", "_").replace("+", "_")}_roc.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return save_path, auroc_values


def plot_combined_roc(all_model_data, save_dir="roc_curves"):
    """Plot all models' ROC curves together"""
    os.makedirs(save_dir, exist_ok=True)
    
    class_names = ['RV', 'MYO', 'LV']
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('ROC Curve Comparison - All Models', fontsize=14, fontweight='bold')
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for ax, (class_idx, class_name) in zip(axes, enumerate(class_names, 1)):
        for (model_name, probs, labels), color in zip(all_model_data, colors):
            class_labels = np.array(labels[class_idx][::5], dtype=np.int8)
            class_probs = np.array(probs[class_idx][::5], dtype=np.float32)
            
            if len(np.unique(class_labels)) > 1:
                fpr, tpr, _ = roc_curve(class_labels, class_probs)
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, color=color, lw=2, label=f'{model_name}: {roc_auc:.3f}')
        
        ax.plot([0, 1], [0, 1], 'k--', lw=1)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'{class_name} Segmentation')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'all_models_roc_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return save_path


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("="*80)
    print("COMPREHENSIVE AUC-ROC EVALUATION")
    print("Training Fresh Models & Computing Metrics")
    print("="*80)
    print(f"Device: {device}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load data
    data_dir = "data/ACDC/database/training"
    all_patients = sorted([d for d in os.listdir(data_dir) if d.startswith("patient")])
    print(f"\nTotal patients: {len(all_patients)}")
    
    # Train/Test split
    train_patients, test_patients = train_test_split(all_patients, test_size=0.2, random_state=42)
    print(f"Train: {len(train_patients)}, Test: {len(test_patients)}")
    
    # Create datasets
    train_dataset = ACDCDataset(train_patients)
    test_dataset = ACDCDataset(test_patients)
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    # Models to evaluate
    models_config = [
        {
            'name': 'Attention U-Net',
            'class': AttentionUNet,
            'init_args': {'in_channels': 1, 'n_classes': 4},
            'epochs': 30,
            'scratch': True
        },
        {
            'name': 'nnU-Net',
            'class': nnUNet,
            'init_args': {'in_ch': 1, 'n_classes': 4},
            'epochs': 30,
            'scratch': True
        },
        {
            'name': 'EfficientNet+Attn (Pretrained)',
            'class': EfficientAttentionUNet,
            'init_args': {'num_classes': 4, 'pretrained': True, 'in_channels': 1},
            'epochs': 30,
            'scratch': False
        },
        {
            'name': 'EfficientNet-Only (Scratch)',
            'class': EffUNet,
            'init_args': {'n_classes': 4, 'pretrained': False, 'in_channels': 1},
            'epochs': 30,
            'scratch': True
        },
        {
            'name': 'EfficientNet+Attn (Scratch)',
            'class': EfficientAttentionUNet,
            'init_args': {'num_classes': 4, 'pretrained': False, 'in_channels': 1},
            'epochs': 30,
            'scratch': True
        }
    ]
    
    results = []
    all_model_roc_data = []
    
    for config in models_config:
        print(f"\n{'='*60}")
        print(f"MODEL: {config['name']}")
        print(f"{'='*60}")
        
        # Initialize model
        try:
            model = config['class'](**config['init_args'])
            params = sum(p.numel() for p in model.parameters())
            print(f"Parameters: {params:,}")
            model = model.to(device)
        except Exception as e:
            print(f"⚠️ Error initializing model: {e}")
            continue
        
        # Train
        print(f"\nTraining for {config['epochs']} epochs...")
        model = train_model(model, train_loader, device, epochs=config['epochs'])
        
        # Evaluate on train set
        print("\nEvaluating on TRAIN set...")
        train_auroc, train_dice, _, _ = evaluate_model(model, train_loader, device)
        
        # Evaluate on test set
        print("Evaluating on TEST set...")
        test_auroc, test_dice, test_probs, test_labels = evaluate_model(model, test_loader, device)
        
        # Generate ROC curves
        roc_path, _ = plot_roc_curves(test_probs, test_labels, config['name'])
        print(f"✓ ROC curves saved to: {roc_path}")
        
        # Store for combined plot
        all_model_roc_data.append((config['name'], test_probs, test_labels))
        
        # Store results
        result = {
            'model': config['name'],
            'scratch': config['scratch'],
            'epochs': config['epochs'],
            'params': params,
            'train': {
                'dice': train_dice,
                'auroc': {k: v if not np.isnan(v) else None for k, v in train_auroc.items()}
            },
            'test': {
                'dice': test_dice,
                'auroc': {k: v if not np.isnan(v) else None for k, v in test_auroc.items()}
            }
        }
        results.append(result)
        
        # Print summary
        print(f"\n{'─'*50}")
        print(f"TRAIN - Dice: {train_dice['Mean']:.4f} | AUROC: RV={train_auroc.get('RV', 0):.4f}, MYO={train_auroc.get('MYO', 0):.4f}, LV={train_auroc.get('LV', 0):.4f}")
        print(f"TEST  - Dice: {test_dice['Mean']:.4f} | AUROC: RV={test_auroc.get('RV', 0):.4f}, MYO={test_auroc.get('MYO', 0):.4f}, LV={test_auroc.get('LV', 0):.4f}")
        
        # Cleanup
        del model
        gc.collect()
        torch.cuda.empty_cache()
    
    # Combined ROC plot
    if all_model_roc_data:
        combined_path = plot_combined_roc(all_model_roc_data)
        print(f"\n✓ Combined ROC comparison saved to: {combined_path}")
    
    # Save JSON results
    output = {
        'generated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'train_patients': len(train_patients),
        'test_patients': len(test_patients),
        'results': results
    }
    
    with open('auroc_fresh_evaluation.json', 'w') as f:
        json.dump(output, f, indent=2, default=str)
    
    # Print final summary
    print("\n" + "="*80)
    print("FINAL RESULTS SUMMARY")
    print("="*80)
    
    print("\n" + "─"*80)
    print("                      AUC-ROC SCORES (TEST SET)")
    print("─"*80)
    print(f"{'Model':<35} {'RV':>10} {'MYO':>10} {'LV':>10} {'Mean':>10}")
    print("─"*80)
    
    for r in results:
        auroc = r['test']['auroc']
        rv = auroc.get('RV', 0) or 0
        myo = auroc.get('MYO', 0) or 0
        lv = auroc.get('LV', 0) or 0
        mean_auroc = np.nanmean([rv, myo, lv])
        print(f"{r['model']:<35} {rv:>10.4f} {myo:>10.4f} {lv:>10.4f} {mean_auroc:>10.4f}")
    
    print("\n" + "─"*80)
    print("                      DICE SCORES (TEST SET)")
    print("─"*80)
    print(f"{'Model':<35} {'RV':>10} {'MYO':>10} {'LV':>10} {'Mean':>10}")
    print("─"*80)
    
    for r in results:
        dice = r['test']['dice']
        print(f"{r['model']:<35} {dice['RV']:>10.4f} {dice['MYO']:>10.4f} {dice['LV']:>10.4f} {dice['Mean']:>10.4f}")
    
    print("\n" + "─"*80)
    print("                   TRAIN vs TEST COMPARISON")
    print("─"*80)
    print(f"{'Model':<35} {'Train Dice':>12} {'Test Dice':>12} {'Gap':>10} {'Type':>15}")
    print("─"*80)
    
    for r in results:
        train_d = r['train']['dice']['Mean']
        test_d = r['test']['dice']['Mean']
        gap = train_d - test_d
        model_type = "Scratch" if r['scratch'] else "Pretrained"
        print(f"{r['model']:<35} {train_d:>12.4f} {test_d:>12.4f} {gap:>+10.4f} {model_type:>15}")
    
    # Analysis
    print("\n" + "="*80)
    print("SCRATCH vs PRETRAINED ANALYSIS")
    print("="*80)
    
    scratch_results = [r for r in results if r['scratch']]
    pretrained_results = [r for r in results if not r['scratch']]
    
    if scratch_results:
        scratch_mean = np.mean([r['test']['dice']['Mean'] for r in scratch_results])
        print(f"\nScratch Models Average Dice: {scratch_mean:.4f}")
    
    if pretrained_results:
        pretrained_mean = np.mean([r['test']['dice']['Mean'] for r in pretrained_results])
        print(f"Pretrained Models Average Dice: {pretrained_mean:.4f}")
        
        if scratch_results:
            diff = pretrained_mean - scratch_mean
            print(f"Pretrained Advantage: {diff:+.4f}")
    
    print("\n" + "─"*60)
    print("WHY SCRATCH MODELS MAY SCORE LOWER:")
    print("─"*60)
    print("""
1. INSUFFICIENT EPOCHS (30 epochs used for this evaluation)
   - Scratch models need 100+ epochs to converge properly
   - Pretrained models converge in 20-30 epochs
   
2. NO TRANSFER LEARNING BENEFIT
   - Pretrained weights encode useful low-level features
   - Edges, textures, shapes are already learned
   
3. LIMITED MEDICAL DATA (100 patients)
   - Not enough diversity to train 65M params from scratch
   - Overfitting risk is higher
   
4. LEARNING RATE SCHEDULE
   - Scratch training may need warmup
   - Different LR strategies may help

RECOMMENDATIONS FOR BETTER SCRATCH PERFORMANCE:
   • Train for 100+ epochs
   • Use aggressive data augmentation
   • Implement learning rate warmup
   • Consider smaller architectures
   • Use heavier regularization (dropout, weight decay)
""")
    
    print("\n" + "="*80)
    print("FILES GENERATED:")
    print("="*80)
    print("├── roc_curves/")
    for config in models_config:
        name = config['name'].replace(" ", "_").replace("+", "_")
        print(f"│   ├── {name}_roc.png")
    print("│   └── all_models_roc_comparison.png")
    print("└── auroc_fresh_evaluation.json")
    
    print(f"\n✅ Analysis complete! {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
