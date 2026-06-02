"""
Train remaining models: EfficientNet+Attn scratch and 3D ResUNet
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np
import nibabel as nib
import cv2

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ============== ACDC Dataset ==============
class ACDCDataset(Dataset):
    """ACDC 2D slice dataset from NIfTI files"""
    
    def __init__(self, patient_dirs, transform=None):
        """
        Args:
            patient_dirs: List of paths to patient folders
            transform: Optional transforms
        """
        self.slices = []
        self.transform = transform
        
        for patient_dir in patient_dirs:
            patient_name = os.path.basename(patient_dir)
            
            # Find ED and ES frame files
            for suffix in ['_frame01', '_frame12', '_frame13', '_frame14', '_frame15']:
                for frame_num in range(1, 30):
                    img_file = os.path.join(patient_dir, f"{patient_name}_frame{frame_num:02d}.nii.gz")
                    gt_file = os.path.join(patient_dir, f"{patient_name}_frame{frame_num:02d}_gt.nii.gz")
                    
                    if os.path.exists(img_file) and os.path.exists(gt_file):
                        # Load and get number of slices
                        try:
                            img = nib.load(img_file)
                            n_slices = img.shape[2]
                            for s in range(n_slices):
                                self.slices.append((img_file, gt_file, s))
                        except:
                            pass
        
        print(f"Loaded {len(self.slices)} slices from {len(patient_dirs)} patients")
    
    def __len__(self):
        return len(self.slices)
    
    def __getitem__(self, idx):
        img_file, gt_file, slice_idx = self.slices[idx]
        
        # Load images
        img = nib.load(img_file).get_fdata()[:, :, slice_idx]
        gt = nib.load(gt_file).get_fdata()[:, :, slice_idx]
        
        # Normalize image to [0, 1]
        img = img.astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        
        # Resize to 256x256
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
        gt = cv2.resize(gt, (256, 256), interpolation=cv2.INTER_NEAREST)
        
        # Convert to tensors
        img = torch.from_numpy(img).unsqueeze(0).float()  # (1, H, W)
        gt = torch.from_numpy(gt).long()  # (H, W)
        
        return img, gt


def get_acdc_patient_dirs(base_path):
    """Get list of patient directories"""
    patients = []
    for p in sorted(os.listdir(base_path)):
        patient_path = os.path.join(base_path, p)
        if os.path.isdir(patient_path) and p.startswith('patient'):
            patients.append(patient_path)
    return patients


# ============== Dice Loss ==============
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = F.softmax(pred, dim=1)
        n_classes = pred.shape[1]
        
        dice_sum = 0
        for c in range(1, n_classes):  # skip background
            pred_c = pred[:, c]
            target_c = (target == c).float()
            
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            
            dice_sum += (2 * intersection + self.smooth) / (union + self.smooth)
        
        return 1 - dice_sum / (n_classes - 1)


class CombinedLoss(nn.Module):
    def __init__(self, dice_weight=0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.dice = DiceLoss()
        self.ce = nn.CrossEntropyLoss()
    
    def forward(self, pred, target):
        return self.dice_weight * self.dice(pred, target) + (1 - self.dice_weight) * self.ce(pred, target)


# ============== Training Functions ==============
def compute_dice_per_class(pred, target, n_classes=4):
    """Compute Dice score per class"""
    pred = torch.argmax(pred, dim=1)
    dice_scores = []
    
    for c in range(n_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        
        if union > 0:
            dice = (2 * intersection) / union
        else:
            dice = torch.tensor(1.0)
        
        dice_scores.append(dice.item())
    
    return dice_scores


def train_model(model, train_loader, val_loader, n_epochs, lr, save_path, model_name):
    """Train model with validation"""
    criterion = CombinedLoss(dice_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    
    best_dice = 0
    best_epoch = 0
    
    for epoch in range(1, n_epochs + 1):
        # Training
        model.train()
        train_loss = 0
        
        pbar = tqdm(train_loader, desc=f"{model_name} Epoch {epoch:03d}", leave=False)
        for img, mask in pbar:
            img, mask = img.to(device), mask.to(device)
            
            optimizer.zero_grad()
            out = model(img)
            loss = criterion(out, mask)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        
        scheduler.step()
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_dice = [0, 0, 0, 0]  # BG, RV, MYO, LV
        n_val = 0
        
        with torch.no_grad():
            for img, mask in tqdm(val_loader, desc="Validating", leave=False):
                img, mask = img.to(device), mask.to(device)
                out = model(img)
                
                dice = compute_dice_per_class(out, mask)
                for c in range(4):
                    val_dice[c] += dice[c]
                n_val += 1
        
        val_dice = [d / n_val for d in val_dice]
        mean_dice = (val_dice[1] + val_dice[2] + val_dice[3]) / 3
        
        print(f"{model_name} Epoch {epoch:03d}  Loss={train_loss:.4f}  RV={val_dice[1]:.4f} MYO={val_dice[2]:.4f} LV={val_dice[3]:.4f}  Mean={mean_dice:.4f}")
        
        if mean_dice > best_dice:
            best_dice = mean_dice
            best_epoch = epoch
            torch.save(model.state_dict(), save_path)
            print(f"  -> New best! Saved to {save_path}")
    
    return best_dice, best_epoch


def evaluate_model(model, test_loader, desc="Testing"):
    """Evaluate model on test set"""
    model.eval()
    dice_scores = [0, 0, 0, 0]
    n_samples = 0
    
    with torch.no_grad():
        for img, mask in tqdm(test_loader, desc=desc, leave=False):
            img, mask = img.to(device), mask.to(device)
            out = model(img)
            
            dice = compute_dice_per_class(out, mask)
            for c in range(4):
                dice_scores[c] += dice[c]
            n_samples += 1
    
    dice_scores = [d / n_samples for d in dice_scores]
    return dice_scores


def main():
    # ========== Setup Data ==========
    train_dir = 'data/ACDC/database/training'
    test_dir = 'data/ACDC/database/testing'
    
    # Get all patients
    train_patients = get_acdc_patient_dirs(train_dir)
    test_patients = get_acdc_patient_dirs(test_dir)
    
    # Split training into train/val (90/10)
    n_val = 10
    val_patients = train_patients[-n_val:]
    train_patients = train_patients[:-n_val]
    
    print(f"Training patients: {len(train_patients)}")
    print(f"Validation patients: {len(val_patients)}")
    print(f"Test patients: {len(test_patients)}")
    
    # Create datasets
    train_ds = ACDCDataset(train_patients)
    val_ds = ACDCDataset(val_patients)
    test_ds = ACDCDataset(test_patients)
    
    # Create dataloaders
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    
    # Results dictionary
    results = {}
    
    print("\n" + "="*70)
    print("TRAINING REMAINING MODELS FOR FINAL TEST EVALUATION")
    print("="*70)
    
    # ========== 1. EfficientNet+Attention (scratch) ==========
    print("\n" + "="*70)
    print("1. TRAINING: EfficientNet+Attention (SCRATCH - no pretrained weights)")
    print("="*70)
    
    from model_eff import EffAttUNet
    
    model = EffAttUNet(n_classes=4, base=64, pretrained=False).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    best_val, best_ep = train_model(
        model, train_loader, val_loader, 
        n_epochs=100, lr=1e-3, 
        save_path='best_eff_attn_scratch.pt',
        model_name='EffAttn-Scratch'
    )
    
    # Test evaluation
    model.load_state_dict(torch.load('best_eff_attn_scratch.pt', map_location=device, weights_only=False))
    test_dice = evaluate_model(model, test_loader, "Testing EffAttn-Scratch")
    test_mean = (test_dice[1] + test_dice[2] + test_dice[3]) / 3
    
    results['EfficientNet+Attn_scratch'] = {
        'mean_dice': test_mean,
        'rv': test_dice[1],
        'myo': test_dice[2],
        'lv': test_dice[3],
        'best_val_dice': best_val,
        'best_epoch': best_ep
    }
    
    print(f"\nEfficientNet+Attn (scratch) TEST: mDice={test_mean:.4f} RV={test_dice[1]:.4f} MYO={test_dice[2]:.4f} LV={test_dice[3]:.4f}")
    
    # Cleanup
    del model
    torch.cuda.empty_cache()
    
    # ========== 2. 3D ResUNet ==========
    print("\n" + "="*70)
    print("2. TRAINING: 3D ResUNet (using 2D slices)")
    print("="*70)
    
    from model_resunet3d import ResUNet3D
    
    model = ResUNet3D(in_channels=1, out_channels=4).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    best_val, best_ep = train_model(
        model, train_loader, val_loader, 
        n_epochs=100, lr=1e-3, 
        save_path='best_resunet3d_acdc.pt',
        model_name='ResUNet3D'
    )
    
    # Test evaluation
    model.load_state_dict(torch.load('best_resunet3d_acdc.pt', map_location=device, weights_only=False))
    test_dice = evaluate_model(model, test_loader, "Testing ResUNet3D")
    test_mean = (test_dice[1] + test_dice[2] + test_dice[3]) / 3
    
    results['ResUNet3D'] = {
        'mean_dice': test_mean,
        'rv': test_dice[1],
        'myo': test_dice[2],
        'lv': test_dice[3],
        'best_val_dice': best_val,
        'best_epoch': best_ep
    }
    
    print(f"\n3D ResUNet TEST: mDice={test_mean:.4f} RV={test_dice[1]:.4f} MYO={test_dice[2]:.4f} LV={test_dice[3]:.4f}")
    
    # ========== Save Results ==========
    with open('remaining_models_test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*70)
    print("FINAL TEST RESULTS (ACDC Official Test Set - 50 patients)")
    print("="*70)
    
    print("\n" + "-"*70)
    print(f"{'Model':<40} {'mDice':>10} {'RV':>10} {'MYO':>10} {'LV':>10}")
    print("-"*70)
    
    for model_name, r in results.items():
        print(f"{model_name:<40} {r['mean_dice']:>10.4f} {r['rv']:>10.4f} {r['myo']:>10.4f} {r['lv']:>10.4f}")
    
    print("-"*70)
    
    print("\nResults saved to remaining_models_test_results.json")


if __name__ == '__main__':
    main()
