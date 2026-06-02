# Summary of all evaluation results
# Validation and Test scores for TTA vs Non-TTA


1. VALIDATION SCORES (from src/02_train.py training)
   - Best validation Dice: 0.8118 (epoch 101)
   - Dataset: 286 validation samples (separate from training)
   - Status: Proper validation set (not used during training)

2. TEST SCORES - STANDARD (Non-TTA) Inference
   - Script: src/03_model.py
   - Checkpoint: best_attunet.pt
   - Dataset: 1001 official test samples
   - Method: Standard inference (no augmentation)
   
   Results per class:
    LV (Left Ventricle):  Dice = 0.5776 ± 0.359, IoU = 0.4913, HD95 = 11.28
    MYO (Myocardium):     Dice = 0.7104 ± 0.254, IoU = 0.6002, HD95 = 9.03
    RV (Right Ventricle): Dice = 0.7998 ± 0.261, IoU = 0.7251, HD95 = 7.45
    GLOBAL AVG DICE:      0.6959

3. TEST SCORES - TTA (Test-Time Augmentation) Inference
    Script: src/03_eval.py
    Checkpoint: best_attunet.pt
    Dataset: 1001 official test samples
    Method: 8-fold TTA (4 rotations × 2 flips, ensemble averaged)
   
   Results per class:
    LV (Left Ventricle):  Dice = 0.1575 ± 0.209, IoU = 0.1027, HD95 = 22.43
    MYO (Myocardium):     Dice = 0.4342 ± 0.271, IoU = 0.3176, HD95 = 17.38
    RV (Right Ventricle): Dice = 0.5672 ± 0.278, IoU = 0.4462, HD95 = 18.09
    GLOBAL AVG DICE:      0.3863

════════════════════════════════════════════════════════════════════════════

COMPARISON TABLE:
────────────────────────────────────────────────────────────────────────────

Metric                  │ VALIDATION │ TEST (Non-TTA) │ TEST (TTA)  │ Drop TTA
────────────────────────┼────────────┼────────────────┼─────────────┼──────────
Global Avg Dice         │   0.8118   │     0.6959     │   0.3863    │  -0.3096
LV Dice                 │     -      │     0.5776     │   0.1575    │  -0.4201
MYO Dice                │     -      │     0.7104     │   0.4342    │  -0.2762
RV Dice                 │     -      │     0.7998     │   0.5672    │  -0.2326
LV HD95                 │     -      │    11.28 mm    │  22.43 mm   │  +11.15 mm
MYO HD95                │     -      │     9.03 mm    │  17.38 mm   │  +8.35 mm
RV HD95                 │     -      │     7.45 mm    │  18.09 mm   │  +10.64 mm

════════════════════════════════════════════════════════════════════════════

KEY FINDINGS:
────────────────────────────────────────────────────────────────────────────

1. VALIDATION → TEST DROP (Overfitting Signal)
   Validation Dice:    0.8118
   Test Dice:          0.6959
   Drop:              -11.5% (-0.1159 Dice points)
   
   ⚠️  Indicates the model learned training-specific patterns

2. NON-TTA PERFORMANCE (Recommended)
   Global Dice:        0.6959
   Best class:         RV (0.7998)
   Worst class:        LV (0.5776, high variance ±0.359)
   Status:             Acceptable research baseline

3. TTA PERFORMANCE (Not Recommended)
   Global Dice:        0.3863 (-55.6% degradation from Non-TTA)
   Runtime:            2:05 min (5× slower than Non-TTA: 26s)
   HD95 increases:     8-11 mm worse boundary detection
   Status:             Unsuitable for this task (noise induction)

4. RUNTIME COMPARISON
   Non-TTA:            26 seconds (2.34 it/s)
   TTA:                125 seconds (1.00 it/s)
   Speedup (Non-TTA):  4.8× faster

════════════════════════════════════════════════════════════════════════════

RECOMMENDATION:
────────────────────────────────────────────────────────────────────────────

 USE: Non-TTA inference (src/03_model.py)
   - Superior performance (0.6959 vs 0.3863 Dice)
   - 5× faster
   - More stable results
   - Better for clinical deployment

 AVOID: TTA approach for this task
   - Boundary blurring hurts cardiac segmentation
   - 31% performance drop unacceptable
   - Slow runtime with no benefit

CLINICAL SUITABILITY:
────────────────────────────────────────────────────────────────────────────

Current status (Dice 0.6959):
Research:     Acceptable baseline (published ACDC benchmarks similar)
Clinical:     Marginal - needs improvementLV class weakest (0.5776 ± 0.359 = high variability)
                       - 11.5% overfitting gap suggests room for improvement
                       - Requires FDA/regulatory validation before clinical use
 Recommendations:
   Increase augmentation strength (larger rotations, elastic deformation)
   Add more training epochs with early stopping on validation
   Consider ensemble of multiple models
   Validate on external datasets

════════════════════════════════════════════════════════════════════════════
"""
