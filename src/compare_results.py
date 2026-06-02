#!/usr/bin/env python3
"""
Compare CSFGA-UNet results with baseline models.
"""

import json
import os
from pathlib import Path

def load_results(filepath):
    """Load results from JSON file"""
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return None


def print_comparison():
    """Print comparison of all models"""
    
    results_files = {
        'Attention U-Net': 'kfold_attention_unet_results.json',
        'CSFGA-UNet Light': 'weights/csfga/csfga_kfold_results.json',
        'EfficientNet-only': 'kfold_efficientnet_scratch_5fold_results.json',
        'nnU-Net': 'kfold_nnunet_results.json',
        'ResUNet-3D': 'kfold_resunet3d_results.json',
    }
    
    print("=" * 80)
    print("CARDIAC SEGMENTATION MODEL COMPARISON")
    print("=" * 80)
    
    results = {}
    
    for model_name, filepath in results_files.items():
        data = load_results(filepath)
        if data:
            results[model_name] = {
                'mean_dice': data.get('mean_dice', 0),
                'std_dice': data.get('std_dice', 0),
                'fold_results': data.get('fold_results', [])
            }
            print(f"\n{model_name}:")
            print(f"  Mean Dice: {data.get('mean_dice', 0):.4f} ± {data.get('std_dice', 0):.4f}")
            
            # Per-class results if available
            if 'fold_results' in data and len(data['fold_results']) > 0:
                last_fold = data['fold_results'][-1]
                if 'final_metrics' in last_fold:
                    metrics = last_fold['final_metrics']
                    print(f"  Per-class (last fold): RV={metrics.get('dice_RV', 0):.4f}, "
                          f"MYO={metrics.get('dice_MYO', 0):.4f}, "
                          f"LV={metrics.get('dice_LV', 0):.4f}")
        else:
            print(f"\n{model_name}: Results not found ({filepath})")
    
    print("\n" + "=" * 80)
    
    return results


if __name__ == '__main__':
    print_comparison()
