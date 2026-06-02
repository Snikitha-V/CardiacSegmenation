"""
Comprehensive AUC-ROC Analysis for All Trained Models
- Computes AUC-ROC scores for each class (RV, MYO, LV)
- Generates ROC curve plots
- Analyzes train vs test performance
- Investigates scratch model issues
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import nibabel as nib
from tqdm import tqdm
import json
from datetime import datetime

# Import all models
from model_attunet_pure import AttentionUNet
from model_nnunet import nnUNet
from model_resunet3d import ResUNet3D
from model_eff_attn import EfficientAttentionUNet
from model_eff_only import EffUNet


class ACDCDataset(Dataset):
    """ACDC Dataset for evaluation"""
    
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
        
        # Normalize
        img = (img - img.mean()) / (img.std() + 1e-8)
        
        # To tensor
        img = torch.FloatTensor(img).unsqueeze(0)
        mask = torch.LongTensor(mask)
        
        # Resize
        img = F.interpolate(img.unsqueeze(0), size=(self.img_size, self.img_size),
                           mode='bilinear', align_corners=False).squeeze(0)
        mask = F.interpolate(mask.float().unsqueeze(0).unsqueeze(0),
                            size=(self.img_size, self.img_size),
                            mode='nearest').squeeze().long()
        
        return img, mask


def compute_metrics(model, dataloader, device, num_classes=4):
    """Compute Dice, IoU, and collect predictions for AUC-ROC - memory efficient"""
    model.eval()
    
    all_probs = [[] for _ in range(num_classes)]
    all_labels = [[] for _ in range(num_classes)]
    dice_scores = [[] for _ in range(num_classes - 1)]  # Skip background
    
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="Evaluating", leave=False):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            # Collect for AUC-ROC - subsample pixels to save memory
            batch_size = images.size(0)
            for c in range(num_classes):
                prob_c = probs[:, c].cpu().numpy()
                label_c = (masks == c).cpu().numpy().astype(np.int8)
                
                # Flatten and subsample (take every 5th pixel)
                prob_flat = prob_c.flatten()[::5]
                label_flat = label_c.flatten()[::5]
                
                all_probs[c].extend(prob_flat.tolist())
                all_labels[c].extend(label_flat.tolist())
            
            # Compute Dice per sample
            for i in range(preds.size(0)):
                for c in range(1, num_classes):
                    pred_c = (preds[i] == c).float()
                    target_c = (masks[i] == c).float()
                    
                    intersection = (pred_c * target_c).sum()
                    union = pred_c.sum() + target_c.sum()
                    
                    if union > 0:
                        dice = (2 * intersection / union).item()
                        dice_scores[c-1].append(dice)
            
            # Clear GPU memory
            del outputs, probs, preds
    
    # Compute AUC-ROC for each class
    auroc_scores = {}
    class_names = ['Background', 'RV', 'MYO', 'LV']
    
    for c in range(num_classes):
        try:
            labels = np.array(all_labels[c], dtype=np.int8)
            probs = np.array(all_probs[c], dtype=np.float32)
            
            # Only compute if we have both classes
            if len(np.unique(labels)) > 1:
                auroc = roc_auc_score(labels, probs)
            else:
                auroc = float('nan')
            auroc_scores[class_names[c]] = auroc
            
            del labels, probs
        except Exception as e:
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
    """Generate and save ROC curve plots - memory efficient version"""
    os.makedirs(save_dir, exist_ok=True)
    
    class_names = ['Background', 'RV', 'MYO', 'LV']
    colors = ['gray', 'blue', 'green', 'red']
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle(f'ROC Curves - {model_name}', fontsize=14, fontweight='bold')
    
    auroc_values = []
    
    for c, (ax, name, color) in enumerate(zip(axes, class_names, colors)):
        # Subsample to reduce memory - take every 10th point
        labels = np.array(all_labels[c][::10], dtype=np.int8)
        probs = np.array(all_probs[c][::10], dtype=np.float32)
        
        unique_labels = np.unique(labels)
        if len(unique_labels) > 1:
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
        
        # Clear memory
        del labels, probs
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, f'{model_name.replace(" ", "_")}_roc_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return save_path, auroc_values


def plot_combined_roc(all_model_data, save_dir="roc_curves"):
    """Plot all models' ROC curves together for comparison - memory efficient"""
    os.makedirs(save_dir, exist_ok=True)
    
    class_names = ['RV', 'MYO', 'LV']
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('ROC Curve Comparison - All Models', fontsize=14, fontweight='bold')
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_model_data)))
    
    for ax, (class_idx, class_name) in zip(axes, enumerate(class_names, 1)):
        for (model_name, probs, labels), color in zip(all_model_data, colors):
            # Subsample to reduce memory
            class_labels = np.array(labels[class_idx][::10], dtype=np.int8)
            class_probs = np.array(probs[class_idx][::10], dtype=np.float32)
            
            if len(np.unique(class_labels)) > 1:
                fpr, tpr, _ = roc_curve(class_labels, class_probs)
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, color=color, lw=2, label=f'{model_name}: {roc_auc:.3f}')
            
            del class_labels, class_probs
        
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


def analyze_scratch_models(train_metrics, test_metrics, model_name):
    """Analyze why scratch models perform worse"""
    analysis = {
        'model': model_name,
        'train_dice': train_metrics['Mean'],
        'test_dice': test_metrics['Mean'],
        'overfitting_gap': train_metrics['Mean'] - test_metrics['Mean'],
        'per_class_gaps': {
            'RV': train_metrics['RV'] - test_metrics['RV'],
            'MYO': train_metrics['MYO'] - test_metrics['MYO'],
            'LV': train_metrics['LV'] - test_metrics['LV']
        }
    }
    return analysis


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("="*80)
    print("AUC-ROC ANALYSIS FOR ALL TRAINED MODELS")
    print("="*80)
    print(f"Device: {device}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Get all patients
    data_dir = "data/ACDC/database/training"
    all_patients = sorted([d for d in os.listdir(data_dir) if d.startswith("patient")])
    print(f"Total patients: {len(all_patients)}")
    
    # Split into train/test (80/20)
    train_patients, test_patients = train_test_split(all_patients, test_size=0.2, random_state=42)
    print(f"Train patients: {len(train_patients)}, Test patients: {len(test_patients)}")
    
    # Create datasets
    print("\nLoading datasets...")
    train_dataset = ACDCDataset(train_patients)
    test_dataset = ACDCDataset(test_patients)
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    # Define models to evaluate
    models_config = [
        {
            'name': 'Attention U-Net',
            'class': AttentionUNet,
            'weight_file': 'best_attunet.pt',
            'init_args': {'in_channels': 1, 'n_classes': 4},
            'pretrained': False
        },
        {
            'name': 'nnU-Net',
            'class': nnUNet,
            'weight_file': 'best_nnunet_acdc.pt',
            'init_args': {'in_channels': 1, 'n_classes': 4},
            'pretrained': False
        },
        {
            'name': 'EfficientNet+Attn (Pretrained)',
            'class': EfficientAttentionUNet,
            'weight_file': 'best_effv2m.pt',
            'init_args': {'num_classes': 4, 'pretrained': False, 'in_channels': 1},
            'pretrained': True
        },
        {
            'name': 'EfficientNet-Only (Scratch)',
            'class': EffUNet,
            'weight_file': 'best_eff_only.pt',
            'init_args': {'n_classes': 4, 'pretrained': False, 'in_channels': 1},
            'pretrained': False
        },
        {
            'name': 'EfficientNet+Attn (Scratch)',
            'class': EfficientAttentionUNet,
            'weight_file': 'best_eff_only_acdc.pt',
            'init_args': {'num_classes': 4, 'pretrained': False, 'in_channels': 1},
            'pretrained': False
        }
    ]
    
    results = []
    all_model_roc_data = []
    scratch_analysis = []
    
    for config in models_config:
        print(f"\n{'='*60}")
        print(f"Evaluating: {config['name']}")
        print(f"{'='*60}")
        
        weight_path = config['weight_file']
        if not os.path.exists(weight_path):
            print(f"⚠️  Weight file not found: {weight_path}, skipping...")
            continue
        
        # Initialize model
        try:
            model = config['class'](**config['init_args'])
            
            # Load weights
            state_dict = torch.load(weight_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            model = model.to(device)
            print(f"✓ Loaded weights from {weight_path}")
        except Exception as e:
            print(f"⚠️  Error loading model: {e}")
            continue
        
        # Evaluate on TRAIN set
        print("\nEvaluating on TRAIN set...")
        train_auroc, train_dice, train_probs, train_labels = compute_metrics(
            model, train_loader, device
        )
        
        # Evaluate on TEST set
        print("Evaluating on TEST set...")
        test_auroc, test_dice, test_probs, test_labels = compute_metrics(
            model, test_loader, device
        )
        
        # Generate ROC curves (using test set)
        roc_path, _ = plot_roc_curves(test_probs, test_labels, config['name'])
        print(f"✓ ROC curves saved to: {roc_path}")
        
        # Store for combined plot
        all_model_roc_data.append((config['name'], test_probs, test_labels))
        
        # Analyze scratch models
        if 'Scratch' in config['name']:
            analysis = analyze_scratch_models(train_dice, test_dice, config['name'])
            scratch_analysis.append(analysis)
        
        # Store results
        result = {
            'model': config['name'],
            'pretrained': config['pretrained'],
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
        print(f"TRAIN - Dice: {train_dice['Mean']:.4f} | AUROC: RV={train_auroc['RV']:.4f}, MYO={train_auroc['MYO']:.4f}, LV={train_auroc['LV']:.4f}")
        print(f"TEST  - Dice: {test_dice['Mean']:.4f} | AUROC: RV={test_auroc['RV']:.4f}, MYO={test_auroc['MYO']:.4f}, LV={test_auroc['LV']:.4f}")
        print(f"Gap (Train-Test): {train_dice['Mean'] - test_dice['Mean']:.4f}")
        
        # Clear memory
        del model
        torch.cuda.empty_cache()
    
    # Generate combined ROC plot
    if all_model_roc_data:
        combined_path = plot_combined_roc(all_model_roc_data)
        print(f"\n✓ Combined ROC comparison saved to: {combined_path}")
    
    # Save results to JSON
    output = {
        'generated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'train_patients': len(train_patients),
        'test_patients': len(test_patients),
        'results': results,
        'scratch_model_analysis': scratch_analysis
    }
    
    with open('auroc_all_models_results.json', 'w') as f:
        json.dump(output, f, indent=2, default=str)
    
    # Generate summary report
    print("\n" + "="*80)
    print("COMPREHENSIVE RESULTS SUMMARY")
    print("="*80)
    
    print("\n" + "─"*80)
    print("                           AUC-ROC SCORES (TEST SET)")
    print("─"*80)
    print(f"{'Model':<35} {'RV':>10} {'MYO':>10} {'LV':>10} {'Mean':>10}")
    print("─"*80)
    
    for r in results:
        auroc = r['test']['auroc']
        rv = auroc.get('RV', 0) or 0
        myo = auroc.get('MYO', 0) or 0
        lv = auroc.get('LV', 0) or 0
        mean_auroc = np.mean([rv, myo, lv])
        print(f"{r['model']:<35} {rv:>10.4f} {myo:>10.4f} {lv:>10.4f} {mean_auroc:>10.4f}")
    
    print("\n" + "─"*80)
    print("                           DICE SCORES (TEST SET)")
    print("─"*80)
    print(f"{'Model':<35} {'RV':>10} {'MYO':>10} {'LV':>10} {'Mean':>10}")
    print("─"*80)
    
    for r in results:
        dice = r['test']['dice']
        print(f"{r['model']:<35} {dice['RV']:>10.4f} {dice['MYO']:>10.4f} {dice['LV']:>10.4f} {dice['Mean']:>10.4f}")
    
    print("\n" + "─"*80)
    print("                     TRAIN vs TEST COMPARISON")
    print("─"*80)
    print(f"{'Model':<35} {'Train Dice':>12} {'Test Dice':>12} {'Gap':>10}")
    print("─"*80)
    
    for r in results:
        train_d = r['train']['dice']['Mean']
        test_d = r['test']['dice']['Mean']
        gap = train_d - test_d
        indicator = "⚠️" if gap > 0.05 else "✓"
        print(f"{r['model']:<35} {train_d:>12.4f} {test_d:>12.4f} {gap:>10.4f} {indicator}")
    
    # Scratch model analysis
    if scratch_analysis:
        print("\n" + "="*80)
        print("SCRATCH MODEL ANALYSIS - Why Lower Scores?")
        print("="*80)
        
        for analysis in scratch_analysis:
            print(f"\n{analysis['model']}:")
            print(f"  Train Dice: {analysis['train_dice']:.4f}")
            print(f"  Test Dice:  {analysis['test_dice']:.4f}")
            print(f"  Overfitting Gap: {analysis['overfitting_gap']:.4f}")
            print(f"  Per-class gaps:")
            for cls, gap in analysis['per_class_gaps'].items():
                print(f"    {cls}: {gap:+.4f}")
        
        print("\n" + "─"*60)
        print("POTENTIAL REASONS FOR LOWER SCRATCH MODEL PERFORMANCE:")
        print("─"*60)
        print("""
1. NO PRETRAINED FEATURES
   - Pretrained models start with rich feature representations
   - Scratch models must learn everything from limited medical data
   - Medical imaging (100 patients) is insufficient for 65M parameters

2. FEATURE HIERARCHY DISADVANTAGE
   - Pretrained encoders already understand edges, textures, shapes
   - Scratch models struggle to learn these basic features first
   - More training time needed to converge

3. INSUFFICIENT TRAINING
   - 25-50 epochs may not be enough for scratch training
   - EfficientNetV2-M needs 100+ epochs when trained from scratch
   - Pretrained models converge much faster

4. DATA AUGMENTATION NEEDS
   - Scratch models benefit more from heavy augmentation
   - Current training uses minimal augmentation
   - More diverse training data would help

5. LEARNING RATE & OPTIMIZATION
   - Scratch models may need different learning rate schedules
   - Warmup strategies could help
   - Different optimizer settings may be beneficial

RECOMMENDATIONS:
   - Increase epochs to 100+ for scratch training
   - Add aggressive data augmentation
   - Use learning rate warmup
   - Consider smaller models for limited data
""")
    
    print("\n" + "="*80)
    print("FILES GENERATED:")
    print("="*80)
    print("├── roc_curves/")
    print("│   ├── Attention_U-Net_roc_curves.png")
    print("│   ├── nnU-Net_roc_curves.png")
    print("│   ├── EfficientNet+Attn_(Pretrained)_roc_curves.png")
    print("│   ├── EfficientNet-Only_(Scratch)_roc_curves.png")
    print("│   ├── EfficientNet+Attn_(Scratch)_roc_curves.png")
    print("│   └── all_models_roc_comparison.png")
    print("└── auroc_all_models_results.json")
    
    print(f"\n✅ Analysis complete! {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
