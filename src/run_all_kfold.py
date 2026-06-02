"""
Master script to run K-fold Cross-Validation for ALL models
Runs sequentially: Attention U-Net, EfficientNet, nnU-Net, Eff+Attention, 3D Res U-Net
"""

import os
import sys
import time
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kfold_validation import run_kfold


def run_all_kfold_validations():
    """Run K-fold validation for all 5 models"""
    
    print("=" * 80)
    print("MASTER K-FOLD CROSS-VALIDATION SCRIPT")
    print("Running 5-fold CV for 5 models on ACDC dataset")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    # Configuration
    n_folds = 5
    epochs_2d = 50  # Epochs for 2D models
    epochs_3d = 30  # Fewer epochs for 3D (more compute intensive)
    batch_size_2d = 16
    batch_size_3d = 2  # Smaller batch for 3D
    lr = 1e-4
    
    # Models to evaluate
    models = [
        {
            'name': 'attention_unet',
            'display_name': '1. Pure Attention U-Net',
            'output': 'kfold_attention_unet_results.txt',
            'epochs': epochs_2d,
            'batch_size': batch_size_2d,
            'is_3d': False
        },
        {
            'name': 'efficientnet',
            'display_name': '2. EfficientNet-only',
            'output': 'kfold_efficientnet_results.txt',
            'epochs': epochs_2d,
            'batch_size': batch_size_2d,
            'is_3d': False
        },
        {
            'name': 'nnunet',
            'display_name': '3. nnU-Net',
            'output': 'kfold_nnunet_results.txt',
            'epochs': epochs_2d,
            'batch_size': batch_size_2d,
            'is_3d': False
        },
        {
            'name': 'eff_attention',
            'display_name': '4. EfficientNet + Attention U-Net',
            'output': 'kfold_eff_attention_results.txt',
            'epochs': epochs_2d,
            'batch_size': batch_size_2d,
            'is_3d': False
        },
        {
            'name': 'resunet3d',
            'display_name': '5. 3D Res U-Net',
            'output': 'kfold_resunet3d_results.txt',
            'epochs': epochs_3d,
            'batch_size': batch_size_3d,
            'is_3d': True
        }
    ]
    
    all_results = {}
    
    for i, model_config in enumerate(models):
        print(f"\n{'#' * 80}")
        print(f"# MODEL {i+1}/5: {model_config['display_name']}")
        print(f"{'#' * 80}")
        
        start_time = time.time()
        
        try:
            results = run_kfold(
                model_name=model_config['name'],
                n_folds=n_folds,
                epochs=model_config['epochs'],
                batch_size=model_config['batch_size'],
                lr=lr,
                output_file=model_config['output']
            )
            
            all_results[model_config['name']] = results
            
            elapsed = time.time() - start_time
            print(f"\n✓ {model_config['display_name']} completed in {elapsed/60:.1f} minutes")
            
        except Exception as e:
            print(f"\n✗ {model_config['display_name']} FAILED: {str(e)}")
            import traceback
            traceback.print_exc()
            all_results[model_config['name']] = {'error': str(e)}
    
    # Generate summary report
    print("\n" + "=" * 80)
    print("FINAL SUMMARY - ALL MODELS")
    print("=" * 80)
    
    summary_file = "kfold_all_models_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("K-Fold Cross-Validation Summary - All Models\n")
        f.write("=" * 60 + "\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Folds: {n_folds}\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("RESULTS COMPARISON\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Model':<30} {'Mean Dice':<15} {'RV':<10} {'MYO':<10} {'LV':<10}\n")
        f.write("-" * 60 + "\n")
        
        for model_config in models:
            model_name = model_config['name']
            display_name = model_config['display_name']
            
            if model_name in all_results and 'error' not in all_results[model_name]:
                r = all_results[model_name]
                mean = r['mean_dice']['mean']
                std = r['mean_dice']['std']
                rv = r['rv_dice']['mean']
                myo = r['myo_dice']['mean']
                lv = r['lv_dice']['mean']
                
                line = f"{display_name:<30} {mean:.4f}±{std:.4f}  {rv:.4f}    {myo:.4f}    {lv:.4f}\n"
                print(line.strip())
                f.write(line)
            else:
                line = f"{display_name:<30} ERROR\n"
                print(line.strip())
                f.write(line)
        
        f.write("-" * 60 + "\n")
        f.write("\nNote: Results are Best Mean Dice across folds (mean ± std)\n")
    
    print(f"\nSummary saved to: {summary_file}")
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return all_results


if __name__ == "__main__":
    run_all_kfold_validations()
