# Complete K-Fold Cross-Validation Results
## All Trained Models - Detailed Per-Fold & Per-Class Scores

Generated: 2026-01-17

---

## 🏆 MODEL RANKING (by Mean Dice Score)

| Rank | Model | Folds | Epochs | Mean Dice | Std |
|------|-------|-------|--------|-----------|-----|
| 1 | **Attention U-Net** | 5 | 50 | **0.9104** | ±0.0060 |
| 2 | 3D Res U-Net | 5 | 30 | 0.8541 | ±0.0059 |
| 3 | nnU-Net | 5 | 50 | 0.8491 | ±0.0104 |
| 4 | EfficientNet+Attn (Pretrained) | 5 | 50 | 0.8313 | ±0.0199 |
| 5 | EfficientNet-Only (Scratch) | 3 | 25 | 0.8207 | ±0.0093 |
| 6 | EfficientNet+Attn (Scratch) | 3 | 25 | 0.7879 | ±0.0136 |

---

## 📊 DETAILED RESULTS BY MODEL

---

### 1. ATTENTION U-NET 🥇
**Configuration:** 5-fold CV, 50 epochs per fold

#### Overall Metrics
| Metric | Mean | Std |
|--------|------|-----|
| **Mean Dice** | **0.9104** | ±0.0060 |
| RV Dice | 0.9033 | ±0.0071 |
| MYO Dice | 0.8819 | ±0.0087 |
| LV Dice | 0.9460 | ±0.0041 |

#### Per-Fold Results
| Fold | Mean Dice | RV | MYO | LV |
|------|-----------|-----|-----|-----|
| Fold 1 | 0.9136 | 0.9015 | 0.8902 | 0.9490 |
| Fold 2 | 0.9166 | 0.9093 | 0.8899 | 0.9507 |
| Fold 3 | 0.9022 | 0.8934 | 0.8686 | 0.9445 |
| Fold 4 | 0.9174 | 0.9148 | 0.8894 | 0.9479 |
| Fold 5 | 0.9022 | 0.8975 | 0.8712 | 0.9378 |

---

### 2. 3D RES U-NET 🥈
**Configuration:** 5-fold CV, 30 epochs per fold

#### Overall Metrics
| Metric | Mean | Std |
|--------|------|-----|
| **Mean Dice** | **0.8541** | ±0.0059 |
| RV Dice | 0.8491 | ±0.0086 |
| MYO Dice | 0.8001 | ±0.0149 |
| LV Dice | 0.9131 | ±0.0058 |

#### Per-Fold Results
| Fold | Mean Dice | RV | MYO | LV |
|------|-----------|-----|-----|-----|
| Fold 1 | 0.8595 | 0.8415 | 0.8182 | 0.9187 |
| Fold 2 | 0.8611 | 0.8580 | 0.8165 | 0.9089 |
| Fold 3 | 0.8456 | 0.8345 | 0.7788 | 0.9236 |
| Fold 4 | 0.8549 | 0.8532 | 0.8022 | 0.9093 |
| Fold 5 | 0.8493 | 0.8581 | 0.7848 | 0.9051 |

---

### 3. nnU-NET 🥉
**Configuration:** 5-fold CV, 50 epochs per fold

#### Overall Metrics
| Metric | Mean | Std |
|--------|------|-----|
| **Mean Dice** | **0.8491** | ±0.0104 |
| RV Dice | 0.8313 | ±0.0065 |
| MYO Dice | 0.8077 | ±0.0193 |
| LV Dice | 0.9085 | ±0.0080 |

#### Per-Fold Results
| Fold | Mean Dice | RV | MYO | LV |
|------|-----------|-----|-----|-----|
| Fold 1 | 0.8636 | 0.8346 | 0.8352 | 0.9210 |
| Fold 2 | 0.8508 | 0.8365 | 0.8127 | 0.9031 |
| Fold 3 | 0.8315 | 0.8219 | 0.7730 | 0.8996 |
| Fold 4 | 0.8528 | 0.8328 | 0.8179 | 0.9076 |
| Fold 5 | 0.8470 | 0.8307 | 0.7995 | 0.9109 |

---

### 4. EFFICIENTNET + ATTENTION (Pretrained)
**Configuration:** 5-fold CV, 50 epochs per fold
**Note:** Uses ImageNet pretrained EfficientNetV2-M backbone

#### Overall Metrics
| Metric | Mean | Std |
|--------|------|-----|
| **Mean Dice** | **0.8313** | ±0.0199 |
| RV Dice | 0.8181 | ±0.0128 |
| MYO Dice | 0.7787 | ±0.0311 |
| LV Dice | 0.8969 | ±0.0186 |

#### Per-Fold Results
| Fold | Mean Dice | RV | MYO | LV |
|------|-----------|-----|-----|-----|
| Fold 1 | 0.8446 | 0.8176 | 0.8006 | 0.9155 |
| Fold 2 | 0.8472 | 0.8247 | 0.8070 | 0.9098 |
| Fold 3 | 0.7926 | 0.8057 | 0.7133 | 0.8587 |
| Fold 4 | 0.8362 | 0.8336 | 0.7841 | 0.8909 |
| Fold 5 | 0.8356 | 0.8088 | 0.7887 | 0.9097 |

---

### 5. EFFICIENTNET-ONLY (From Scratch)
**Configuration:** 3-fold CV, 25 epochs per fold
**Note:** Trained WITHOUT pretrained weights (random initialization)

#### Overall Metrics
| Metric | Mean | Std |
|--------|------|-----|
| **Mean Dice** | **0.8207** | ±0.0093 |
| RV Dice | 0.8011 | ±0.0166 |
| MYO Dice | 0.7717 | ±0.0154 |
| LV Dice | 0.8893 | ±0.0131 |

#### Per-Fold Results
| Fold | Mean Dice | RV | MYO | LV |
|------|-----------|-----|-----|-----|
| Fold 1 | 0.8219 | 0.7801 | 0.7798 | 0.9058 |
| Fold 2 | 0.8309 | 0.8210 | 0.7793 | 0.8923 |
| Fold 3 | 0.8092 | 0.8021 | 0.7560 | 0.8697 |

---

### 6. EFFICIENTNET + ATTENTION (From Scratch)
**Configuration:** 3-fold CV, 25 epochs per fold
**Note:** Trained WITHOUT pretrained weights (random initialization)

#### Overall Metrics
| Metric | Mean | Std |
|--------|------|-----|
| **Mean Dice** | **0.7879** | ±0.0136 |
| RV Dice | 0.7876 | ±0.0142 |
| MYO Dice | 0.7143 | ±0.0190 |
| LV Dice | 0.8618 | ±0.0103 |

#### Per-Fold Results
| Fold | Mean Dice | RV | MYO | LV |
|------|-----------|-----|-----|-----|
| Fold 1 | 0.7834 | 0.7739 | 0.7136 | 0.8628 |
| Fold 2 | 0.8033 | 0.8037 | 0.7340 | 0.8721 |
| Fold 3 | 0.7770 | 0.7850 | 0.6953 | 0.8506 |

---

## 📈 PER-CLASS ANALYSIS

### RV (Right Ventricle) Dice Scores
| Model | Mean | Std | Best Fold |
|-------|------|-----|-----------|
| Attention U-Net | **0.9033** | 0.0071 | Fold 4: 0.9148 |
| 3D Res U-Net | 0.8491 | 0.0086 | Fold 5: 0.8581 |
| nnU-Net | 0.8313 | 0.0065 | Fold 2: 0.8365 |
| EfficientNet+Attn (PT) | 0.8181 | 0.0128 | Fold 4: 0.8336 |
| EfficientNet (Scratch) | 0.8011 | 0.0166 | Fold 2: 0.8210 |
| EfficientNet+Attn (S) | 0.7876 | 0.0142 | Fold 2: 0.8037 |

### MYO (Myocardium) Dice Scores
| Model | Mean | Std | Best Fold |
|-------|------|-----|-----------|
| Attention U-Net | **0.8819** | 0.0087 | Fold 2: 0.8899 |
| nnU-Net | 0.8077 | 0.0193 | Fold 1: 0.8352 |
| 3D Res U-Net | 0.8001 | 0.0149 | Fold 1: 0.8182 |
| EfficientNet+Attn (PT) | 0.7787 | 0.0311 | Fold 2: 0.8070 |
| EfficientNet (Scratch) | 0.7717 | 0.0154 | Fold 1: 0.7798 |
| EfficientNet+Attn (S) | 0.7143 | 0.0190 | Fold 2: 0.7340 |

### LV (Left Ventricle) Dice Scores
| Model | Mean | Std | Best Fold |
|-------|------|-----|-----------|
| Attention U-Net | **0.9460** | 0.0041 | Fold 2: 0.9507 |
| 3D Res U-Net | 0.9131 | 0.0058 | Fold 3: 0.9236 |
| nnU-Net | 0.9085 | 0.0080 | Fold 1: 0.9210 |
| EfficientNet+Attn (PT) | 0.8969 | 0.0186 | Fold 1: 0.9155 |
| EfficientNet (Scratch) | 0.8893 | 0.0131 | Fold 1: 0.9058 |
| EfficientNet+Attn (S) | 0.8618 | 0.0103 | Fold 2: 0.8721 |

---

## 🔬 KEY OBSERVATIONS

1. **Attention U-Net is the clear winner** with the highest Mean Dice (0.9104) and best performance across all cardiac structures.

2. **Pretrained weights help significantly** - EfficientNet models with pretrained weights outperform their from-scratch counterparts.

3. **Stability comparison** (by Std):
   - Most stable: 3D Res U-Net (±0.0059)
   - Least stable: EfficientNet+Attn Pretrained (±0.0199)

4. **Class difficulty ranking** (from easiest to hardest):
   - LV (Left Ventricle): Highest Dice scores across all models
   - RV (Right Ventricle): Moderate difficulty
   - MYO (Myocardium): Most challenging to segment

5. **Training configuration impact**:
   - More epochs (50 vs 25-30) generally improve results
   - More folds (5 vs 3) provide more reliable estimates

---

## 📁 Source Files

- `kfold_attention_unet_results.json` - Attention U-Net detailed results
- `kfold_nnunet_results.json` - nnU-Net detailed results
- `kfold_resunet3d_results.json` - 3D Res U-Net detailed results
- `kfold_eff_attention_results.json` - EfficientNet+Attention (pretrained) results
- `kfold_efficientnet_scratch_results.json` - EfficientNet-Only (scratch) results
- `kfold_eff_attention_scratch_results.json` - EfficientNet+Attention (scratch) results

---

## ⏳ IN PROGRESS

Currently running: **5-fold, 50-epoch training** for:
- EfficientNet-Only (Scratch) - upgrading from 3-fold, 25 epochs
- EfficientNet+Attention (Scratch) - upgrading from 3-fold, 25 epochs

Results will be saved to:
- `kfold_efficientnet_scratch_5fold_results.json`
- `kfold_eff_attention_scratch_5fold_results.json`
