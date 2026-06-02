#!/usr/bin/env python3
"""
14-Day CSFGA Improvement Action Plan - Training Script
Each day/step trains a new model version and reports scores.
Models are saved incrementally for tracking.

Usage:
    python train_csfga_action_plan.py --day 1    # Day 1: Residual + shut-off
    python train_csfga_action_plan.py --day 2    # Day 2: Wavelet
    python train_csfga_action_plan.py --day 3    # Day 3: Dirty data generation
    python train_csfga_action_plan.py --day 4    # Day 4: Train on dirty + evaluate
    python train_csfga_action_plan.py --all      # Run all days sequentially
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import glob
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import json
import argparse
import cv2
from datetime import datetime
import random

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Baseline scores to compare against
BASELINE = {
    'attention_unet': {'RV': 0.9041, 'MYO': 0.8856, 'LV': 0.9456, 'mean': 0.9118},
    'csfga_original': {'RV': 0.8986, 'MYO': 0.8810, 'LV': 0.9443, 'mean': 0.9080}  # Avg from k-fold
}

# Success criteria
SUCCESS_RV_GAIN = 0.005   # +0.5% RV
SUCCESS_MYO_GAIN = 0.005  # +0.5% MYO  
SUCCESS_LV_DROP = 0.003   # -0.3% LV max drop allowed


class ACDCNiftiDataset(Dataset):
    """Dataset that loads from ACDC NIfTI files"""
    def __init__(self, patient_dirs, size=256, augment=True, dirty=False):
        self.size = size
        self.augment = augment
        self.dirty = dirty
        self.samples = []
        
        for pdir in patient_dirs:
            gt_files = sorted(glob.glob(os.path.join(pdir, '*_gt.nii.gz')))
            for gt_path in gt_files:
                img_path = gt_path.replace('_gt.nii.gz', '.nii.gz')
                if not os.path.exists(img_path):
                    continue
                gt_nib = nib.load(gt_path)
                n_slices = gt_nib.shape[2]
                for s in range(n_slices):
                    self.samples.append((img_path, gt_path, s))
        
        print(f'Loaded {len(self.samples)} slices from {len(patient_dirs)} patients')
    
    def __len__(self):
        return len(self.samples)
    
    def add_motion_blur(self, img):
        """Add random motion blur artifact"""
        if random.random() < 0.4:
            angle = random.randint(-30, 30)
            kernel_size = random.choice([5, 7, 9])
            M = cv2.getRotationMatrix2D((kernel_size//2, kernel_size//2), angle, 1)
            kernel = np.zeros((kernel_size, kernel_size))
            kernel[kernel_size//2, :] = np.ones(kernel_size)
            kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
            kernel = kernel / kernel.sum()
            img = cv2.filter2D(img, -1, kernel)
        return img
    
    def add_gibbs_ringing(self, img):
        """Add Gibbs ringing artifact via k-space truncation"""
        if random.random() < 0.4:
            k = np.fft.fftshift(np.fft.fft2(img))
            h, w = k.shape
            # Truncate high frequencies
            mask_size = random.randint(8, 16)
            k[h//2-mask_size:h//2+mask_size, w//2-mask_size:w//2+mask_size] *= 0.1
            img = np.abs(np.fft.ifft2(np.fft.ifftshift(k)))
        return img
    
    def __getitem__(self, idx):
        img_path, gt_path, slice_idx = self.samples[idx]
        
        img_nib = nib.load(img_path)
        gt_nib = nib.load(gt_path)
        
        img_data = img_nib.get_fdata()[:, :, slice_idx].astype(np.float32)
        gt_data = gt_nib.get_fdata()[:, :, slice_idx].astype(np.int64)
        
        # Normalize to [0, 1]
        img_data = img_data - img_data.min()
        if img_data.max() > 0:
            img_data = img_data / img_data.max()
        
        gt_data = np.clip(gt_data, 0, 3)
        
        # Add dirty artifacts if enabled
        if self.dirty:
            img_data = self.add_motion_blur(img_data)
            img_data = self.add_gibbs_ringing(img_data)
        
        # Resize
        img_data = cv2.resize(img_data, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        gt_data = cv2.resize(gt_data.astype(np.float32), (self.size, self.size), 
                            interpolation=cv2.INTER_NEAREST).astype(np.int64)
        
        # Normalize to [-1, 1]
        img_data = (img_data - 0.5) / 0.5
        
        if self.augment:
            if np.random.rand() > 0.5:
                img_data = np.flip(img_data, axis=1).copy()
                gt_data = np.flip(gt_data, axis=1).copy()
            if np.random.rand() > 0.8:
                img_data = np.flip(img_data, axis=0).copy()
                gt_data = np.flip(gt_data, axis=0).copy()
            k = np.random.randint(0, 4)
            if k > 0:
                img_data = np.rot90(img_data, k).copy()
                gt_data = np.rot90(gt_data, k).copy()
        
        img_tensor = torch.from_numpy(img_data).float().unsqueeze(0)
        gt_tensor = torch.from_numpy(gt_data).long()
        
        return img_tensor, gt_tensor


def dice_loss(pred, tgt, smooth=1.0):
    pred = F.softmax(pred, dim=1)
    tgt = torch.clamp(tgt, 0, 3)
    tgt_oh = F.one_hot(tgt, num_classes=4).permute(0, 3, 1, 2).float()
    inter = (pred * tgt_oh).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + tgt_oh.sum(dim=(2, 3))
    dice = (2.0 * inter + smooth) / (union + smooth)
    return 1.0 - dice.mean()


def compute_dice_per_class(pred, gt, num_classes=4):
    pred = torch.argmax(pred, dim=1)
    dice_scores = {}
    for c in range(1, num_classes):
        pred_c = (pred == c).float()
        gt_c = (gt == c).float()
        inter = (pred_c * gt_c).sum()
        union = pred_c.sum() + gt_c.sum()
        if union > 0:
            dice_scores[c] = (2 * inter / union).item()
        else:
            dice_scores[c] = 1.0 if gt_c.sum() == 0 else 0.0
    return dice_scores


def evaluate_model(model, dataloader, desc="Evaluating"):
    model.eval()
    all_dice = {1: [], 2: [], 3: []}
    with torch.no_grad():
        for img, gt in tqdm(dataloader, desc=desc, leave=False):
            img, gt = img.to(device), gt.to(device)
            out = model(img)
            dice = compute_dice_per_class(out, gt)
            for c in [1, 2, 3]:
                all_dice[c].append(dice[c])
    return {c: np.mean(v) for c, v in all_dice.items()}


def train_model(model, train_loader, val_loader, n_epochs, lr, save_path, model_name, 
                scheduler_type='cosine'):
    """Train model with specified scheduler"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    if scheduler_type == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    best_dice = 0.0
    best_epoch = 0
    history = []
    
    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"{model_name} Epoch {epoch:03d}", leave=False)
        for img, gt in pbar:
            img, gt = img.to(device), gt.to(device)
            optimizer.zero_grad()
            out = model(img)
            loss = dice_loss(out, gt) + 0.5 * F.cross_entropy(out, gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        if scheduler_type == 'cosine':
            scheduler.step()
        
        avg_loss = train_loss / len(train_loader)
        
        # Validation
        val_dice = evaluate_model(model, val_loader, "Validating")
        rv_dice, myo_dice, lv_dice = val_dice[1], val_dice[2], val_dice[3]
        mean_dice = (rv_dice + myo_dice + lv_dice) / 3
        
        if scheduler_type != 'cosine':
            scheduler.step(mean_dice)
        
        history.append({
            'epoch': epoch, 'loss': avg_loss,
            'rv': rv_dice, 'myo': myo_dice, 'lv': lv_dice, 'mean': mean_dice
        })
        
        print(f'{model_name} Epoch {epoch:03d}  Loss={avg_loss:.4f}  '
              f'RV={rv_dice:.4f} MYO={myo_dice:.4f} LV={lv_dice:.4f}  Mean={mean_dice:.4f}')
        
        if mean_dice > best_dice:
            best_dice = mean_dice
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_dice': {'rv': rv_dice, 'myo': myo_dice, 'lv': lv_dice, 'mean': mean_dice}
            }, save_path)
            print(f'  -> New best! Saved to {save_path}')
    
    return best_dice, best_epoch, history


def check_success(results, baseline_key='attention_unet'):
    """Check if improvement meets success criteria"""
    baseline = BASELINE[baseline_key]
    
    rv_gain = results['rv'] - baseline['RV']
    myo_gain = results['myo'] - baseline['MYO']
    lv_drop = baseline['LV'] - results['lv']
    
    # Success: RV or MYO gain >= 0.5% AND LV drop <= 0.3%
    rv_success = rv_gain >= SUCCESS_RV_GAIN
    myo_success = myo_gain >= SUCCESS_MYO_GAIN
    lv_ok = lv_drop <= SUCCESS_LV_DROP
    
    is_success = (rv_success or myo_success) and lv_ok
    
    return {
        'is_success': bool(is_success),
        'rv_gain': float(rv_gain),
        'myo_gain': float(myo_gain),
        'lv_drop': float(lv_drop),
        'rv_success': bool(rv_success),
        'myo_success': bool(myo_success),
        'lv_ok': bool(lv_ok)
    }


def get_data_loaders(train_dir, test_dir, dirty=False):
    """Create data loaders"""
    train_patients = sorted([os.path.join(train_dir, d) for d in os.listdir(train_dir) 
                            if d.startswith('patient')])
    np.random.seed(42)
    np.random.shuffle(train_patients)
    n_val = 10
    val_patients = train_patients[:n_val]
    train_patients_list = train_patients[n_val:]
    
    test_patients = sorted([os.path.join(test_dir, d) for d in os.listdir(test_dir) 
                           if d.startswith('patient')])
    
    train_dataset = ACDCNiftiDataset(train_patients_list, augment=True, dirty=dirty)
    val_dataset = ACDCNiftiDataset(val_patients, augment=False, dirty=False)
    test_dataset = ACDCNiftiDataset(test_patients, augment=False, dirty=False)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader


def run_day1(args):
    """Day 1: Add residual + shut-off path"""
    print("\n" + "="*70)
    print("DAY 1: CSFGA V1 - RESIDUAL + SHUT-OFF PATH")
    print("="*70)
    print("Change: Added residual connection with init_scale=0.01")
    print("Goal: Make module identity at init so LV can't drop")
    
    train_loader, val_loader, test_loader = get_data_loaders(
        'data/ACDC/database/training', 'data/ACDC/database/testing')
    
    from model_csfga_v1_residual import CSFGAUNetV1Residual
    
    model = CSFGAUNetV1Residual(in_channels=1, n_classes=4, base=64, 
                                 use_csfga=True, init_scale=0.01).to(device)
    
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    save_path = 'weights/csfga_versions/csfga_v1_day1_residual.pt'
    
    best_val, best_epoch, history = train_model(
        model, train_loader, val_loader,
        n_epochs=args.epochs, lr=1e-3,
        save_path=save_path,
        model_name='CSFGA-V1-Residual',
        scheduler_type='cosine'
    )
    
    # Evaluate on test set
    checkpoint = torch.load(save_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_dice = evaluate_model(model, test_loader, "Testing Day 1 Model")
    
    results = {
        'day': 1,
        'version': 'v1_residual',
        'description': 'Residual + init-scale shut-off path',
        'rv': test_dice[1],
        'myo': test_dice[2],
        'lv': test_dice[3],
        'mean': (test_dice[1] + test_dice[2] + test_dice[3]) / 3,
        'best_epoch': best_epoch,
        'save_path': save_path
    }
    
    # Check success
    success = check_success(results)
    results['success_check'] = success
    
    print(f"\n*** DAY 1 TEST RESULTS ***")
    print(f"RV:  {results['rv']:.4f} (gain: {success['rv_gain']:+.4f})")
    print(f"MYO: {results['myo']:.4f} (gain: {success['myo_gain']:+.4f})")
    print(f"LV:  {results['lv']:.4f} (drop: {success['lv_drop']:+.4f})")
    print(f"Mean: {results['mean']:.4f}")
    print(f"\nSUCCESS: {'✓ GREEN' if success['is_success'] else '✗ RED'}")
    
    # Save results
    with open('weights/csfga_versions/day1_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def run_day2(args):
    """Day 2: Replace FFT with learnable wavelet"""
    print("\n" + "="*70)
    print("DAY 2: CSFGA V2 - LEARNABLE WAVELET")
    print("="*70)
    print("Change: Replaced FFT with SoftWaveletFast edge enhancement")
    print("Goal: Better edge localization for thin structures")
    
    train_loader, val_loader, test_loader = get_data_loaders(
        'data/ACDC/database/training', 'data/ACDC/database/testing')
    
    from model_csfga_v2_wavelet import CSFGAUNetV2Wavelet
    
    model = CSFGAUNetV2Wavelet(in_channels=1, n_classes=4, base=64, 
                                use_csfga=True, init_scale=0.01,
                                use_fast_wavelet=True).to(device)
    
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    save_path = 'weights/csfga_versions/csfga_v2_day2_wavelet.pt'
    
    best_val, best_epoch, history = train_model(
        model, train_loader, val_loader,
        n_epochs=args.epochs, lr=1e-3,
        save_path=save_path,
        model_name='CSFGA-V2-Wavelet',
        scheduler_type='cosine'
    )
    
    # Evaluate on test set
    checkpoint = torch.load(save_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_dice = evaluate_model(model, test_loader, "Testing Day 2 Model")
    
    results = {
        'day': 2,
        'version': 'v2_wavelet',
        'description': 'Learnable wavelet edge enhancement',
        'rv': test_dice[1],
        'myo': test_dice[2],
        'lv': test_dice[3],
        'mean': (test_dice[1] + test_dice[2] + test_dice[3]) / 3,
        'best_epoch': best_epoch,
        'save_path': save_path
    }
    
    success = check_success(results)
    results['success_check'] = success
    
    print(f"\n*** DAY 2 TEST RESULTS ***")
    print(f"RV:  {results['rv']:.4f} (gain: {success['rv_gain']:+.4f})")
    print(f"MYO: {results['myo']:.4f} (gain: {success['myo_gain']:+.4f})")
    print(f"LV:  {results['lv']:.4f} (drop: {success['lv_drop']:+.4f})")
    print(f"Mean: {results['mean']:.4f}")
    print(f"\nSUCCESS: {'✓ GREEN' if success['is_success'] else '✗ RED'}")
    
    with open('weights/csfga_versions/day2_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def run_day3_4(args):
    """Day 3-4: Train on dirty data and compare"""
    print("\n" + "="*70)
    print("DAY 3-4: DIRTY DATA TRAINING & EVALUATION")
    print("="*70)
    print("Change: Train both Attention U-Net and CSFGA on artificially corrupted data")
    print("Goal: Show CSFGA robustness on motion-blurred/Gibbs-ringing images")
    
    # Train on dirty data
    train_loader_dirty, val_loader, test_loader_clean = get_data_loaders(
        'data/ACDC/database/training', 'data/ACDC/database/testing', dirty=True)
    
    # Also create dirty test loader
    test_patients = sorted([os.path.join('data/ACDC/database/testing', d) 
                           for d in os.listdir('data/ACDC/database/testing') 
                           if d.startswith('patient')])
    test_dataset_dirty = ACDCNiftiDataset(test_patients, augment=False, dirty=True)
    test_loader_dirty = DataLoader(test_dataset_dirty, batch_size=16, shuffle=False, num_workers=0)
    
    results = {}
    
    # Train Attention U-Net on dirty data
    print("\n--- Training Attention U-Net on dirty data ---")
    from model_attunet_pure import AttentionUNet
    
    att_model = AttentionUNet(in_channels=1, n_classes=4, base=64).to(device)
    att_save_path = 'weights/csfga_versions/attunet_dirty.pt'
    
    train_model(att_model, train_loader_dirty, val_loader,
                n_epochs=args.epochs, lr=1e-3,
                save_path=att_save_path,
                model_name='AttUNet-Dirty',
                scheduler_type='cosine')
    
    # Train CSFGA V2 on dirty data
    print("\n--- Training CSFGA V2 on dirty data ---")
    from model_csfga_v2_wavelet import CSFGAUNetV2Wavelet
    
    csfga_model = CSFGAUNetV2Wavelet(in_channels=1, n_classes=4, base=64, 
                                      use_csfga=True, init_scale=0.01).to(device)
    csfga_save_path = 'weights/csfga_versions/csfga_v2_dirty.pt'
    
    train_model(csfga_model, train_loader_dirty, val_loader,
                n_epochs=args.epochs, lr=1e-3,
                save_path=csfga_save_path,
                model_name='CSFGA-V2-Dirty',
                scheduler_type='cosine')
    
    # Evaluate both models on clean and dirty test sets
    print("\n--- Evaluating models ---")
    
    # Load best checkpoints
    att_ckpt = torch.load(att_save_path, map_location=device, weights_only=False)
    att_model.load_state_dict(att_ckpt['model_state_dict'])
    
    csfga_ckpt = torch.load(csfga_save_path, map_location=device, weights_only=False)
    csfga_model.load_state_dict(csfga_ckpt['model_state_dict'])
    
    # Evaluate on clean test
    att_clean = evaluate_model(att_model, test_loader_clean, "AttUNet on Clean")
    csfga_clean = evaluate_model(csfga_model, test_loader_clean, "CSFGA on Clean")
    
    # Evaluate on dirty test
    att_dirty = evaluate_model(att_model, test_loader_dirty, "AttUNet on Dirty")
    csfga_dirty = evaluate_model(csfga_model, test_loader_dirty, "CSFGA on Dirty")
    
    results = {
        'day': '3-4',
        'version': 'dirty_data_comparison',
        'attunet_clean': {'rv': att_clean[1], 'myo': att_clean[2], 'lv': att_clean[3]},
        'attunet_dirty': {'rv': att_dirty[1], 'myo': att_dirty[2], 'lv': att_dirty[3]},
        'csfga_clean': {'rv': csfga_clean[1], 'myo': csfga_clean[2], 'lv': csfga_clean[3]},
        'csfga_dirty': {'rv': csfga_dirty[1], 'myo': csfga_dirty[2], 'lv': csfga_dirty[3]},
        'delta_dirty': {
            'rv': csfga_dirty[1] - att_dirty[1],
            'myo': csfga_dirty[2] - att_dirty[2],
            'lv': csfga_dirty[3] - att_dirty[3]
        }
    }
    
    # Check success on dirty data
    delta = results['delta_dirty']
    is_success = (delta['rv'] >= SUCCESS_RV_GAIN or delta['myo'] >= SUCCESS_MYO_GAIN) and delta['lv'] >= -SUCCESS_LV_DROP
    results['is_success'] = is_success
    
    print(f"\n*** DAY 3-4 RESULTS ***")
    print(f"\nOn CLEAN test set:")
    print(f"  AttUNet:  RV={att_clean[1]:.4f}  MYO={att_clean[2]:.4f}  LV={att_clean[3]:.4f}")
    print(f"  CSFGA:    RV={csfga_clean[1]:.4f}  MYO={csfga_clean[2]:.4f}  LV={csfga_clean[3]:.4f}")
    
    print(f"\nOn DIRTY test set:")
    print(f"  AttUNet:  RV={att_dirty[1]:.4f}  MYO={att_dirty[2]:.4f}  LV={att_dirty[3]:.4f}")
    print(f"  CSFGA:    RV={csfga_dirty[1]:.4f}  MYO={csfga_dirty[2]:.4f}  LV={csfga_dirty[3]:.4f}")
    
    print(f"\nDelta (CSFGA - AttUNet) on DIRTY:")
    print(f"  RV:  {delta['rv']:+.4f}  {'✓' if delta['rv'] >= SUCCESS_RV_GAIN else ''}")
    print(f"  MYO: {delta['myo']:+.4f}  {'✓' if delta['myo'] >= SUCCESS_MYO_GAIN else ''}")
    print(f"  LV:  {delta['lv']:+.4f}  {'✓' if delta['lv'] >= -SUCCESS_LV_DROP else ''}")
    
    print(f"\nSUCCESS: {'✓ GREEN' if is_success else '✗ RED'}")
    
    with open('weights/csfga_versions/day3_4_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def generate_summary():
    """Generate summary of all results"""
    print("\n" + "="*70)
    print("CSFGA ACTION PLAN - SUMMARY OF ALL RESULTS")
    print("="*70)
    
    all_results = []
    
    # Load all saved results
    result_files = [
        'weights/csfga_versions/day1_results.json',
        'weights/csfga_versions/day2_results.json',
        'weights/csfga_versions/day3_4_results.json'
    ]
    
    for f in result_files:
        if os.path.exists(f):
            with open(f, 'r') as fp:
                all_results.append(json.load(fp))
    
    print(f"\nBaseline (Attention U-Net): RV={BASELINE['attention_unet']['RV']:.4f} "
          f"MYO={BASELINE['attention_unet']['MYO']:.4f} LV={BASELINE['attention_unet']['LV']:.4f}")
    
    print(f"\n{'Day':<8} {'Version':<25} {'RV':>10} {'MYO':>10} {'LV':>10} {'Mean':>10} {'Status':>10}")
    print("-"*83)
    
    for r in all_results:
        if 'rv' in r:
            status = '✓ GREEN' if r.get('success_check', {}).get('is_success', False) else '✗ RED'
            print(f"{r['day']:<8} {r['version']:<25} {r['rv']:>10.4f} {r['myo']:>10.4f} "
                  f"{r['lv']:>10.4f} {r['mean']:>10.4f} {status:>10}")
        elif 'delta_dirty' in r:
            status = '✓ GREEN' if r.get('is_success', False) else '✗ RED'
            print(f"{r['day']:<8} {'dirty_comparison':<25} "
                  f"Δ={r['delta_dirty']['rv']:+.4f} Δ={r['delta_dirty']['myo']:+.4f} "
                  f"Δ={r['delta_dirty']['lv']:+.4f} {'---':>10} {status:>10}")
    
    # Save combined summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'baseline': BASELINE,
        'results': all_results
    }
    
    with open('weights/csfga_versions/action_plan_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\nSummary saved to: weights/csfga_versions/action_plan_summary.json")


def main():
    parser = argparse.ArgumentParser(description='CSFGA 14-Day Action Plan')
    parser.add_argument('--day', type=int, default=0, help='Day to run (1, 2, 3, 4) or 0 for all')
    parser.add_argument('--all', action='store_true', help='Run all days')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs per day')
    parser.add_argument('--summary', action='store_true', help='Generate summary only')
    args = parser.parse_args()
    
    if args.summary:
        generate_summary()
        return
    
    if args.all or args.day == 0:
        # Run all days sequentially
        run_day1(args)
        run_day2(args)
        run_day3_4(args)
        generate_summary()
    elif args.day == 1:
        run_day1(args)
    elif args.day == 2:
        run_day2(args)
    elif args.day in [3, 4]:
        run_day3_4(args)
    else:
        print(f"Invalid day: {args.day}")


if __name__ == '__main__':
    main()
