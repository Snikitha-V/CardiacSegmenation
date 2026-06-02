#!/usr/bin/env python3
"""
Evaluate ALL models on the official ACDC TEST set (50 patients)
Reports Dice scores for each model
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
import cv2
from tqdm import tqdm
import json
from datetime import datetime

# Import all models
from model_attunet_pure import AttentionUNet
from model_eff import EffAttUNet  # EfficientNet + Attention (what best_effv2m.pt was trained with)
from model_eff_only import EffUNet
from model_resunet3d import ResUNet3D
from model_nnunet import nnUNet
from model_csfga_unet_light import CSFGAUNetLight

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")


class ACDCTestDataset(Dataset):
    """ACDC Test Dataset (2D slices)"""
    
    def __init__(self, data_dir, size=256):
        self.data_dir = data_dir
        self.size = size
        self.samples = []
        
        patients = sorted([d for d in os.listdir(data_dir) if d.startswith('patient')])
        
        for patient in patients:
            patient_path = os.path.join(data_dir, patient)
            gt_files = sorted([f for f in os.listdir(patient_path) if f.endswith('_gt.nii.gz')])
            
            for gt_file in gt_files:
                img_file = gt_file.replace('_gt.nii.gz', '.nii.gz')
                img_path = os.path.join(patient_path, img_file)
                gt_path = os.path.join(patient_path, gt_file)
                
                if not os.path.exists(img_path):
                    continue
                
                try:
                    nib_img = nib.load(img_path)
                    n_slices = nib_img.shape[2]
                    
                    for slice_idx in range(n_slices):
                        self.samples.append({
                            'img_path': img_path,
                            'gt_path': gt_path,
                            'slice_idx': slice_idx,
                            'patient': patient
                        })
                except:
                    continue
        
        print(f"Loaded {len(self.samples)} test samples from {len(patients)} patients")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        nib_img = nib.load(sample['img_path'])
        nib_gt = nib.load(sample['gt_path'])
        
        img = nib_img.get_fdata()[:, :, sample['slice_idx']].astype(np.float32)
        gt = nib_gt.get_fdata()[:, :, sample['slice_idx']].astype(np.int64)
        
        # Normalize to [-1, 1] (same as training)
        img = img - img.min()
        if img.max() > 0:
            img = img / img.max()
        img = (img - 0.5) / 0.5
        
        # Resize
        if img.shape != (self.size, self.size):
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
            gt = cv2.resize(gt.astype(np.float32), (self.size, self.size), interpolation=cv2.INTER_NEAREST).astype(np.int64)
        
        gt = np.clip(gt, 0, 3)
        img = np.expand_dims(img, axis=0)
        
        return torch.from_numpy(img).float(), torch.from_numpy(gt).long()


def compute_dice_2d(pred, gt, num_classes=4):
    """Compute Dice scores per class for 2D"""
    pred = torch.argmax(pred, dim=1).cpu().numpy()
    gt = gt.cpu().numpy()
    
    dice_scores = []
    for c in range(num_classes):
        pred_c = (pred == c).astype(np.float32)
        gt_c = (gt == c).astype(np.float32)
        
        intersection = np.sum(pred_c * gt_c)
        union = np.sum(pred_c) + np.sum(gt_c)
        
        if union == 0:
            dice = 1.0 if np.sum(gt_c) == 0 else 0.0
        else:
            dice = 2 * intersection / union
        
        dice_scores.append(dice)
    
    return dice_scores


def evaluate_2d_model(model, test_loader, model_name):
    """Evaluate a 2D model on test set"""
    model.eval()
    all_dice = [0, 0, 0, 0]
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc=f"Testing {model_name}")
        for img, gt in pbar:
            img = img.to(device)
            gt = gt.to(device)
            
            out = model(img)
            dice = compute_dice_2d(out, gt)
            all_dice = [all_dice[i] + dice[i] for i in range(4)]
    
    avg_dice = [d / len(test_loader) for d in all_dice]
    mean_dice = np.mean(avg_dice[1:])  # Exclude background
    
    return {
        'model': model_name,
        'mean_dice': float(mean_dice),
        'bg': float(avg_dice[0]),
        'rv': float(avg_dice[1]),
        'myo': float(avg_dice[2]),
        'lv': float(avg_dice[3])
    }


def main():
    test_dir = 'data/ACDC/database/testing'
    
    # Check test directory
    if not os.path.exists(test_dir):
        print(f"ERROR: Test directory not found: {test_dir}")
        return
    
    print("="*70)
    print("ACDC TEST SET EVALUATION - ALL MODELS")
    print("="*70)
    print(f"Test directory: {test_dir}")
    print()
    
    # Create datasets
    test_dataset_2d = ACDCTestDataset(test_dir, size=256)
    test_loader_2d = DataLoader(test_dataset_2d, batch_size=16, shuffle=False, num_workers=2)
    
    results = []
    
    # ========== Model 1: Attention U-Net ==========
    print("\n" + "="*70)
    print("1. ATTENTION U-NET")
    print("="*70)
    weight_path = 'best_attunet_pure_acdc.pt'
    if os.path.exists(weight_path):
        try:
            model = AttentionUNet(in_channels=1, n_classes=4, base=64).to(device)
            model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=False))
            result = evaluate_2d_model(model, test_loader_2d, "Attention U-Net")
            results.append(result)
            print(f"  mDice: {result['mean_dice']:.4f} | RV: {result['rv']:.4f} | MYO: {result['myo']:.4f} | LV: {result['lv']:.4f}")
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR: {e}")
    else:
        print(f"  Weight file not found: {weight_path}")
    
    # ========== Model 2: EfficientNet + Attention U-Net ==========
    print("\n" + "="*70)
    print("2. EFFICIENTNET + ATTENTION U-NET")
    print("="*70)
    weight_path = 'best_effv2m.pt'
    if os.path.exists(weight_path):
        try:
            model = EffAttUNet(n_classes=4, base=64).to(device)
            model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=False))
            result = evaluate_2d_model(model, test_loader_2d, "EfficientNet+Attention")
            results.append(result)
            print(f"  mDice: {result['mean_dice']:.4f} | RV: {result['rv']:.4f} | MYO: {result['myo']:.4f} | LV: {result['lv']:.4f}")
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR: {e}")
    else:
        print(f"  Weight file not found: {weight_path}")
    
    # ========== Model 3: EfficientNet Only ==========
    print("\n" + "="*70)
    print("3. EFFICIENTNET ONLY (NO ATTENTION)")
    print("="*70)
    weight_path = 'best_eff_only_acdc.pt'
    if os.path.exists(weight_path):
        try:
            model = EffUNet(n_classes=4, base=64, pretrained=False, in_channels=1).to(device)
            model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=False))
            result = evaluate_2d_model(model, test_loader_2d, "EfficientNet Only")
            results.append(result)
            print(f"  mDice: {result['mean_dice']:.4f} | RV: {result['rv']:.4f} | MYO: {result['myo']:.4f} | LV: {result['lv']:.4f}")
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR: {e}")
    else:
        print(f"  Weight file not found: {weight_path}")
    
    # ========== Model 4: 3D ResUNet ==========
    print("\n" + "="*70)
    print("4. 3D RESIDUAL U-NET")
    print("="*70)
    # Check for 3D model weights
    weight_paths_3d = ['best_resunet3d.pt', 'best_resunet3d_acdc.pt', 'weights/best_resunet3d.pt']
    weight_found = None
    for wp in weight_paths_3d:
        if os.path.exists(wp):
            weight_found = wp
            break
    
    if weight_found:
        print(f"  Found weights: {weight_found}")
        print(f"  (3D model evaluation requires volumetric processing - skipping for now)")
        results.append({'model': '3D ResUNet', 'mean_dice': None, 'rv': None, 'myo': None, 'lv': None, 'note': '3D eval pending'})
    else:
        print(f"  Weight files not found. Tried: {weight_paths_3d}")
        results.append({'model': '3D ResUNet', 'mean_dice': None, 'rv': None, 'myo': None, 'lv': None, 'note': 'weights not found'})
    
    # ========== Model 5: nnU-Net ==========
    print("\n" + "="*70)
    print("5. nnU-NET")
    print("="*70)
    weight_path = 'best_nnunet_acdc.pt'
    if os.path.exists(weight_path):
        try:
            model = nnUNet(in_ch=1, n_classes=4, base_filters=32).to(device)
            ckpt = torch.load(weight_path, map_location=device, weights_only=False)
            # Handle checkpoint dict
            if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
                model.load_state_dict(ckpt['model_state_dict'])
            else:
                model.load_state_dict(ckpt)
            result = evaluate_2d_model(model, test_loader_2d, "nnU-Net")
            results.append(result)
            print(f"  mDice: {result['mean_dice']:.4f} | RV: {result['rv']:.4f} | MYO: {result['myo']:.4f} | LV: {result['lv']:.4f}")
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR: {e}")
    else:
        print(f"  Weight file not found: {weight_path}")
    
    # ========== Model 6: CSFGA U-Net ==========
    print("\n" + "="*70)
    print("6. CSFGA U-NET (CROSS-STRUCTURE FREQUENCY-GUIDED ATTENTION)")
    print("="*70)
    csfga_weights = []
    for i in range(1, 6):
        wp = f'weights/csfga/best_csfga_fold{i}.pt'
        if os.path.exists(wp):
            csfga_weights.append(wp)
    
    if csfga_weights:
        print(f"  Found {len(csfga_weights)} fold weights")
        csfga_results = []
        for wp in csfga_weights:
            try:
                model = CSFGAUNetLight(in_channels=1, n_classes=4, base=64, use_csfga=True).to(device)
                ckpt = torch.load(wp, map_location=device, weights_only=False)
                # Handle checkpoint dict
                if isinstance(ckpt, dict) and 'model_state' in ckpt:
                    model.load_state_dict(ckpt['model_state'])
                elif isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
                    model.load_state_dict(ckpt['model_state_dict'])
                else:
                    model.load_state_dict(ckpt)
                result = evaluate_2d_model(model, test_loader_2d, f"CSFGA ({os.path.basename(wp)})")
                csfga_results.append(result)
                print(f"  {os.path.basename(wp)}: mDice: {result['mean_dice']:.4f} | RV: {result['rv']:.4f} | MYO: {result['myo']:.4f} | LV: {result['lv']:.4f}")
                del model
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"  ERROR loading {wp}: {e}")
        
        if csfga_results:
            # Average across folds
            avg_result = {
                'model': 'CSFGA U-Net (avg)',
                'mean_dice': np.mean([r['mean_dice'] for r in csfga_results]),
                'rv': np.mean([r['rv'] for r in csfga_results]),
                'myo': np.mean([r['myo'] for r in csfga_results]),
                'lv': np.mean([r['lv'] for r in csfga_results])
            }
            results.append(avg_result)
            print(f"\n  CSFGA AVERAGE: mDice: {avg_result['mean_dice']:.4f} | RV: {avg_result['rv']:.4f} | MYO: {avg_result['myo']:.4f} | LV: {avg_result['lv']:.4f}")
    else:
        print("  No CSFGA weights found")
    
    # ========== FINAL SUMMARY ==========
    print("\n" + "="*70)
    print("FINAL TEST SET RESULTS SUMMARY (50 UNSEEN PATIENTS)")
    print("="*70)
    print(f"{'Model':<35} {'mDice':>8} {'RV':>8} {'MYO':>8} {'LV':>8}")
    print("-"*70)
    
    for r in results:
        if r.get('mean_dice') is not None:
            print(f"{r['model']:<35} {r['mean_dice']:>8.4f} {r['rv']:>8.4f} {r['myo']:>8.4f} {r['lv']:>8.4f}")
        else:
            note = r.get('note', 'N/A')
            print(f"{r['model']:<35} {'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>8}  ({note})")
    
    # Save results
    output_file = 'test_set_results_all_models.json'
    with open(output_file, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'test_dir': test_dir,
            'n_test_patients': 50,
            'n_samples': len(test_dataset_2d),
            'results': results
        }, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
