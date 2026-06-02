"""
Run K-Fold Cross-Validation for EfficientNet and EfficientNet+Attention
WITHOUT pretrained weights (training from scratch on ACDC only)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kfold_validation import run_kfold
from datetime import datetime

def main():
    print("="*80)
    print("K-FOLD VALIDATION: TRAINING FROM SCRATCH (NO PRETRAINED WEIGHTS)")
    print("="*80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    models_to_run = [
        ("efficientnet_scratch", "kfold_efficientnet_scratch_results"),
        ("eff_attention_scratch", "kfold_eff_attention_scratch_results"),
    ]
    
    results_summary = []
    
    for model_name, output_prefix in models_to_run:
        print()
        print("#" * 80)
        print(f"# MODEL: {model_name}")
        print("#" * 80)
        
        try:
            results = run_kfold(
                model_name=model_name,
                n_folds=5,
                epochs=50,
                batch_size=16,
                lr=1e-4,
                output_file=output_prefix
            )
            
            results_summary.append({
                "model": model_name,
                "mean_dice": results["mean_dice"]["mean"],
                "std": results["mean_dice"]["std"],
                "rv": results["rv_dice"]["mean"],
                "myo": results["myo_dice"]["mean"],
                "lv": results["lv_dice"]["mean"],
                "status": "SUCCESS"
            })
            
            print(f"\n✅ {model_name} completed successfully!")
            print(f"   Mean Dice: {results['mean_dice']['mean']:.4f} ± {results['mean_dice']['std']:.4f}")
            
        except Exception as e:
            print(f"\n❌ {model_name} FAILED: {e}")
            import traceback
            traceback.print_exc()
            results_summary.append({
                "model": model_name,
                "status": "FAILED",
                "error": str(e)
            })
    
    # Print final summary
    print("\n" + "=" * 80)
    print("FINAL SUMMARY: FROM-SCRATCH TRAINING RESULTS")
    print("=" * 80)
    print(f"{'Model':<30} {'Mean Dice':<15} {'RV':<10} {'MYO':<10} {'LV':<10}")
    print("-" * 80)
    
    for r in results_summary:
        if r["status"] == "SUCCESS":
            print(f"{r['model']:<30} {r['mean_dice']:.4f}±{r['std']:.4f}   "
                  f"{r['rv']:.4f}    {r['myo']:.4f}    {r['lv']:.4f}")
        else:
            print(f"{r['model']:<30} FAILED: {r.get('error', 'Unknown error')}")
    
    print("=" * 80)
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Save summary
    with open("kfold_scratch_summary.txt", "w") as f:
        f.write("K-FOLD VALIDATION: FROM-SCRATCH TRAINING RESULTS\n")
        f.write("=" * 60 + "\n")
        f.write(f"{'Model':<30} {'Mean Dice':<15} {'RV':<10} {'MYO':<10} {'LV':<10}\n")
        f.write("-" * 60 + "\n")
        for r in results_summary:
            if r["status"] == "SUCCESS":
                f.write(f"{r['model']:<30} {r['mean_dice']:.4f}±{r['std']:.4f}   "
                      f"{r['rv']:.4f}    {r['myo']:.4f}    {r['lv']:.4f}\n")
            else:
                f.write(f"{r['model']:<30} FAILED\n")

if __name__ == "__main__":
    main()
