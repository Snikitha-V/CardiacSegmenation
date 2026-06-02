"""
==============================================================================
FINAL ROC CURVE GENERATOR - ALL MODELS
==============================================================================
Generates properly organized ROC curves for:
1. Attention U-Net
2. nnU-Net  
3. EfficientNet (Scratch)
4. EfficientNet + Attention
5. ResUNet (2D version)

Output: roc_curves_final/ folder with all plots and scores
==============================================================================
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gc
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
from datetime import datetime

# Import models
from model_attunet_pure import AttentionUNet
from model_nnunet import nnUNet
from model_eff_only import EffUNet
from model_eff_attn import EfficientAttentionUNet

# ============================================================================
# CONFIGURATION
# ============================================================================
OUTPUT_FOLDER = "roc_curves_final"
NUM_CLASSES = 4
CLASS_NAMES = ['Background', 'RV', 'MYO', 'LV']
EPOCHS = 15
BATCH_SIZE = 16
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 224


# ============================================================================
# DATASET
# ============================================================================
class ACDCDataset(Dataset):
    """ACDC Dataset loader"""
    
    def __init__(self, patient_ids, data_dir="data/ACDC/database/training"):
        self.samples = []
        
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
        img = F.interpolate(img.unsqueeze(0), size=(IMG_SIZE, IMG_SIZE),
                           mode='bilinear', align_corners=False).squeeze(0)
        mask = F.interpolate(mask.float().unsqueeze(0).unsqueeze(0),
                            size=(IMG_SIZE, IMG_SIZE),
                            mode='nearest').squeeze().long()
        return img, mask


# ============================================================================
# Simple 2D ResUNet (replaces 3D version for this evaluation)
# ============================================================================
class ResBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.conv(x) + self.skip(x))


class ResUNet2D(nn.Module):
    """2D Residual U-Net"""
    def __init__(self, in_channels=1, num_classes=4, base=32):
        super().__init__()
        # Encoder
        self.enc1 = ResBlock2D(in_channels, base)
        self.enc2 = ResBlock2D(base, base*2)
        self.enc3 = ResBlock2D(base*2, base*4)
        self.enc4 = ResBlock2D(base*4, base*8)
        
        self.pool = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = ResBlock2D(base*8, base*16)
        
        # Decoder
        self.up4 = nn.ConvTranspose2d(base*16, base*8, 2, stride=2)
        self.dec4 = ResBlock2D(base*16, base*8)
        self.up3 = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.dec3 = ResBlock2D(base*8, base*4)
        self.up2 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2 = ResBlock2D(base*4, base*2)
        self.up1 = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.dec1 = ResBlock2D(base*2, base)
        
        self.head = nn.Conv2d(base, num_classes, 1)
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        b = self.bottleneck(self.pool(e4))
        
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        
        return self.head(d1)


# ============================================================================
# TRAINING AND EVALUATION FUNCTIONS
# ============================================================================
def get_patient_split():
    """80/20 patient-based split"""
    data_dir = "data/ACDC/database/training"
    patients = sorted([d for d in os.listdir(data_dir) 
                      if os.path.isdir(os.path.join(data_dir, d)) and d.startswith('patient')])
    np.random.seed(42)
    np.random.shuffle(patients)
    split = int(len(patients) * 0.8)
    return patients[:split], patients[split:]


def train_model(model, train_loader, in_channels=1):
    """Train model for EPOCHS"""
    model.to(DEVICE)
    model.train()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(EPOCHS):
        total_loss = 0
        for images, masks in train_loader:
            if in_channels == 3 and images.shape[1] == 1:
                images = images.repeat(1, 3, 1, 1)
            
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            # Handle deep supervision
            if isinstance(outputs, list):
                loss = 0
                weights = [0.5, 0.25, 0.125, 0.0625]
                for i, out in enumerate(outputs[:4]):
                    target = F.interpolate(masks.unsqueeze(1).float(), 
                                          size=out.shape[2:], mode='nearest').squeeze(1).long()
                    loss += weights[i] * criterion(out, target)
                outputs = outputs[0]
            else:
                loss = criterion(outputs, masks)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        scheduler.step()
        
        if (epoch + 1) % 5 == 0:
            print(f"      Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(train_loader):.4f}")
    
    return model


def evaluate_model(model, loader, in_channels=1):
    """Evaluate and return ROC data"""
    model.eval()
    
    all_probs = {c: [] for c in range(1, NUM_CLASSES)}
    all_labels = {c: [] for c in range(1, NUM_CLASSES)}
    total_dice = 0
    num_samples = 0
    
    with torch.no_grad():
        for images, masks in loader:
            if in_channels == 3 and images.shape[1] == 1:
                images = images.repeat(1, 3, 1, 1)
            
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            
            outputs = model(images)
            if isinstance(outputs, list):
                outputs = outputs[0]
            
            probs = torch.softmax(outputs, dim=1)
            
            # Dice
            pred_cls = torch.argmax(outputs, dim=1)
            for c in range(1, NUM_CLASSES):
                pred_c = (pred_cls == c).float()
                target_c = (masks == c).float()
                inter = (pred_c * target_c).sum()
                union = pred_c.sum() + target_c.sum()
                if union > 0:
                    total_dice += (2 * inter / (union + 1e-8)).item()
                    num_samples += 1
            
            # ROC data
            for c in range(1, NUM_CLASSES):
                prob_c = probs[:, c].cpu().numpy().flatten()
                label_c = (masks == c).cpu().numpy().flatten().astype(int)
                all_probs[c].extend(prob_c)
                all_labels[c].extend(label_c)
    
    mean_dice = total_dice / max(num_samples, 1)
    
    roc_data = {}
    auroc_scores = {}
    
    for c in range(1, NUM_CLASSES):
        probs_arr = np.array(all_probs[c])
        labels_arr = np.array(all_labels[c])
        
        # Subsample
        if len(probs_arr) > 100000:
            idx = np.random.choice(len(probs_arr), 100000, replace=False)
            probs_arr, labels_arr = probs_arr[idx], labels_arr[idx]
        
        if len(np.unique(labels_arr)) > 1:
            fpr, tpr, _ = roc_curve(labels_arr, probs_arr)
            roc_auc = auc(fpr, tpr)
            roc_data[c] = {'fpr': fpr, 'tpr': tpr, 'auc': roc_auc}
            auroc_scores[CLASS_NAMES[c]] = roc_auc
        else:
            roc_data[c] = None
            auroc_scores[CLASS_NAMES[c]] = 0.0
    
    return {'dice': mean_dice, 'auroc': auroc_scores, 'roc_data': roc_data}


def plot_model_roc(name, train_res, test_res, folder):
    """Plot ROC curves for one model"""
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f'{name} - ROC Curves (Train vs Test)', fontsize=14, fontweight='bold')
    
    for idx, c in enumerate(range(1, NUM_CLASSES)):
        ax = axes[idx]
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
        
        # Train
        if train_res['roc_data'][c] is not None:
            ax.plot(train_res['roc_data'][c]['fpr'], train_res['roc_data'][c]['tpr'],
                   color=colors[idx], linestyle='-', linewidth=2,
                   label=f"Train AUC={train_res['roc_data'][c]['auc']:.4f}")
        
        # Test
        if test_res['roc_data'][c] is not None:
            ax.plot(test_res['roc_data'][c]['fpr'], test_res['roc_data'][c]['tpr'],
                   color=colors[idx], linestyle='--', linewidth=2,
                   label=f"Test AUC={test_res['roc_data'][c]['auc']:.4f}")
        
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'{CLASS_NAMES[c]}')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    safe_name = name.replace(' ', '_').replace('+', '_Plus_').replace('(', '').replace(')', '')
    filepath = os.path.join(folder, f'{safe_name}_ROC.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Saved: {filepath}")


def plot_comparison(all_results, folder):
    """Combined comparison plot"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('All Models - Test ROC Comparison', fontsize=14, fontweight='bold')
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_results)))
    
    for idx, c in enumerate(range(1, NUM_CLASSES)):
        ax = axes[idx]
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
        
        for m_idx, (name, res) in enumerate(all_results.items()):
            if res['test']['roc_data'][c] is not None:
                ax.plot(res['test']['roc_data'][c]['fpr'], 
                       res['test']['roc_data'][c]['tpr'],
                       color=colors[m_idx], linewidth=2,
                       label=f"{name} (AUC={res['test']['roc_data'][c]['auc']:.4f})")
        
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'{CLASS_NAMES[c]}')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(folder, 'ALL_MODELS_Comparison.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {filepath}")


def save_all_scores(all_results, folder):
    """Save scores to JSON and TXT"""
    # JSON
    scores = {}
    for name, res in all_results.items():
        scores[name] = {
            'train': {'dice': res['train']['dice'], 'auroc': res['train']['auroc']},
            'test': {'dice': res['test']['dice'], 'auroc': res['test']['auroc']},
            'gap': res['train']['dice'] - res['test']['dice']
        }
    
    json_path = os.path.join(folder, 'ALL_SCORES.json')
    with open(json_path, 'w') as f:
        json.dump(scores, f, indent=2)
    print(f"  ✓ Saved: {json_path}")
    
    # TXT Summary
    txt_path = os.path.join(folder, 'SCORES_SUMMARY.txt')
    with open(txt_path, 'w') as f:
        f.write("=" * 90 + "\n")
        f.write("AUC-ROC EVALUATION RESULTS - ALL MODELS\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 90 + "\n\n")
        
        f.write(f"{'Model':<30} {'Train Dice':<12} {'Test Dice':<12} {'Gap':<10} {'Test AUROC (Mean)':<18}\n")
        f.write("-" * 90 + "\n")
        
        for name, res in all_results.items():
            train_d = res['train']['dice']
            test_d = res['test']['dice']
            gap = train_d - test_d
            mean_auc = np.mean(list(res['test']['auroc'].values()))
            f.write(f"{name:<30} {train_d:<12.4f} {test_d:<12.4f} {gap:<10.4f} {mean_auc:<18.4f}\n")
        
        f.write("\n" + "=" * 90 + "\n")
        f.write("DETAILED AUROC BY CLASS\n")
        f.write("=" * 90 + "\n")
        
        for name, res in all_results.items():
            f.write(f"\n{name}\n")
            f.write("-" * 40 + "\n")
            f.write("  TRAIN: ")
            for cls, auc_val in res['train']['auroc'].items():
                f.write(f"{cls}={auc_val:.4f}  ")
            f.write("\n  TEST:  ")
            for cls, auc_val in res['test']['auroc'].items():
                f.write(f"{cls}={auc_val:.4f}  ")
            f.write("\n")
    
    print(f"  ✓ Saved: {txt_path}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 80)
    print("ROC CURVE GENERATOR - ALL 5 MODELS")
    print("=" * 80)
    print(f"Device: {DEVICE}")
    print(f"Output folder: {OUTPUT_FOLDER}/")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    # Load data
    print("\n[1/7] Loading datasets...")
    train_pats, test_pats = get_patient_split()
    print(f"  Train patients: {len(train_pats)}, Test patients: {len(test_pats)}")
    
    train_ds = ACDCDataset(train_pats)
    test_ds = ACDCDataset(test_pats)
    print(f"  Train samples: {len(train_ds)}, Test samples: {len(test_ds)}")
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Model configurations
    models = [
        ('Attention_UNet', lambda: AttentionUNet(in_channels=1, n_classes=NUM_CLASSES), 1),
        ('nnUNet', lambda: nnUNet(in_ch=1, n_classes=NUM_CLASSES), 1),
        ('ResUNet', lambda: ResUNet2D(in_channels=1, num_classes=NUM_CLASSES), 1),
        ('EfficientNet_Scratch', lambda: EffUNet(n_classes=NUM_CLASSES, pretrained=False), 3),
        ('EfficientNet_Attention', lambda: EfficientAttentionUNet(num_classes=NUM_CLASSES, pretrained=False), 3),
    ]
    
    all_results = {}
    
    for i, (name, model_fn, in_ch) in enumerate(models):
        print(f"\n{'='*60}")
        print(f"[{i+2}/7] MODEL: {name}")
        print(f"{'='*60}")
        
        try:
            model = model_fn()
            params = sum(p.numel() for p in model.parameters())
            print(f"  Parameters: {params:,}")
            
            print(f"\n  Training ({EPOCHS} epochs)...")
            model = train_model(model, train_loader, in_channels=in_ch)
            
            print("\n  Evaluating TRAIN set...")
            train_res = evaluate_model(model, train_loader, in_channels=in_ch)
            
            print("  Evaluating TEST set...")
            test_res = evaluate_model(model, test_loader, in_channels=in_ch)
            
            print(f"\n  Train Dice: {train_res['dice']:.4f}")
            print(f"  Test Dice:  {test_res['dice']:.4f}")
            print(f"  Gap:        {train_res['dice'] - test_res['dice']:.4f}")
            
            print(f"\n  Test AUROC: ", end="")
            for cls, auc_val in test_res['auroc'].items():
                print(f"{cls}={auc_val:.4f} ", end="")
            print()
            
            all_results[name] = {'train': train_res, 'test': test_res}
            
            print(f"\n  Generating ROC plot...")
            plot_model_roc(name, train_res, test_res, OUTPUT_FOLDER)
            
            del model
            torch.cuda.empty_cache()
            gc.collect()
            
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    # Final outputs
    print(f"\n{'='*60}")
    print("[7/7] GENERATING FINAL OUTPUTS")
    print(f"{'='*60}")
    
    plot_comparison(all_results, OUTPUT_FOLDER)
    save_all_scores(all_results, OUTPUT_FOLDER)
    
    # Summary
    print(f"\n{'='*80}")
    print("COMPLETE!")
    print(f"{'='*80}")
    print(f"\nOutput folder: {OUTPUT_FOLDER}/")
    print("\nGenerated files:")
    for f in sorted(os.listdir(OUTPUT_FOLDER)):
        print(f"  • {f}")
    
    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
