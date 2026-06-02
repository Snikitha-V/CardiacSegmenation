# src/train_eff_only.py
# Train EfficientNet-only U-Net (no attention) on clean ACDC dataset
# For comparison with EfficientNet + Attention U-Net

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
from torch.utils.data import DataLoader
from dataset import ACDCPngDataset
from model_eff_only import EffUNet
from tqdm import tqdm
from contextlib import nullcontext

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def dice_loss(pred, tgt, smooth=1.):
    pred = F.softmax(pred, dim=1)
    tgt = torch.clamp(tgt, 0, 3)
    tgt_oh = F.one_hot(tgt, num_classes=4).permute(0, 3, 1, 2).float()
    inter = (pred * tgt_oh).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + tgt_oh.sum(dim=(2, 3))
    return (1 - (2. * inter + smooth) / (union + smooth)).mean()


def per_class_dice(preds, targets, classes=[1, 2, 3]):
    """Compute per-class Dice scores (exclude background by default)."""
    dices = {c: [] for c in classes}
    preds_np = preds.cpu().numpy()
    tgt_np = targets.cpu().numpy()
    for b in range(preds_np.shape[0]):
        for c in classes:
            p = (preds_np[b] == c).astype(int)
            g = (tgt_np[b] == c).astype(int)
            if p.sum() == 0 and g.sum() == 0:
                d = 1.0
            elif p.sum() == 0 or g.sum() == 0:
                d = 0.0
            else:
                d = (2.0 * (p * g).sum()) / (p.sum() + g.sum())
            dices[c].append(d)
    return {c: (sum(v) / len(v) if len(v) > 0 else 0.0) for c, v in dices.items()}


def run(train_loader, val_loader, epochs=150, lr=3e-4, save_path='best_eff_only.pt'):
    print(f'\n{"="*60}')
    print(f'Training EfficientNet-Only U-Net (NO Attention)')
    print(f'Saving best model to: {save_path}')
    print(f'{"="*60}\n')
    
    net = EffUNet(n_classes=4, base=64, dropout=0.1).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    # AMP setup
    if device.type == 'cuda':
        scaler = torch.amp.GradScaler(device='cuda')
        amp_context = lambda: torch.amp.autocast(device_type='cuda', dtype=torch.float16)
    else:
        scaler = None
        amp_context = nullcontext

    best = 0.0
    best_scores = {}
    
    for epoch in range(epochs):
        net.train()
        train_loss = 0.0
        for x, y in tqdm(train_loader, leave=False, desc=f'Epoch {epoch+1}/{epochs}'):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            
            if scaler is not None:
                with amp_context():
                    logits = net(x)
                    ce = criterion(logits, y)
                    loss = ce + dice_loss(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                logits = net(x)
                ce = criterion(logits, y)
                loss = ce + dice_loss(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            
            train_loss += loss.item()
        
        sched.step()
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation: compute per-class dice
        net.eval()
        with torch.no_grad():
            class_dices = {1: [], 2: [], 3: []}
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                if scaler is not None:
                    with amp_context():
                        preds = F.softmax(net(x), 1).argmax(1)
                else:
                    preds = F.softmax(net(x), 1).argmax(1)
                per = per_class_dice(preds, y, classes=[1, 2, 3])
                for c, v in per.items():
                    class_dices[c].append(v)
            
            avg = {c: (sum(v) / len(v) if len(v) > 0 else 0.0) for c, v in class_dices.items()}
            foreground_mean = sum(avg.values()) / len(avg)
        
        print(f'Epoch {epoch+1:03d}/{epochs}  Loss={avg_train_loss:.4f}  '
              f'LV={avg[1]:.4f} MYO={avg[2]:.4f} RV={avg[3]:.4f}  FG-mean={foreground_mean:.4f}')
        
        if foreground_mean > best:
            best = foreground_mean
            best_scores = avg.copy()
            torch.save(net.state_dict(), save_path)
            print(f'  -> New best! Saved to {save_path}')
    
    print(f'\n{"="*60}')
    print(f'TRAINING COMPLETE - EfficientNet-Only U-Net')
    print(f'{"="*60}')
    print(f'Best Foreground Mean Dice: {best:.4f}')
    print(f'  LV (Class 1):  {best_scores.get(1, 0):.4f}')
    print(f'  MYO (Class 2): {best_scores.get(2, 0):.4f}')
    print(f'  RV (Class 3):  {best_scores.get(3, 0):.4f}')
    print(f'Model saved to: {save_path}')
    print(f'{"="*60}\n')
    
    return best, best_scores


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Train EfficientNet-Only U-Net on clean ACDC')
    parser.add_argument('--epochs', type=int, default=150, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=24, help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--train_dir', type=str, default='data/png/train_clean', 
                        help='Training data directory (clean images)')
    parser.add_argument('--val_dir', type=str, default='data/png/val_clean',
                        help='Validation data directory')
    parser.add_argument('--save_path', type=str, default='best_eff_only.pt',
                        help='Path to save best model')
    args = parser.parse_args()

    print(f'Device: {device}')
    print(f'Training on CLEAN ACDC dataset')
    print(f'Train dir: {args.train_dir}')
    print(f'Val dir: {args.val_dir}')
    
    # Load datasets
    train_img = f"{args.train_dir}/img"
    train_msk = f"{args.train_dir}/mask"
    val_img = f"{args.val_dir}/img"
    val_msk = f"{args.val_dir}/mask"
    
    train_ds = ACDCPngDataset(train_img, train_msk, aug=True)
    val_ds = ACDCPngDataset(val_img, val_msk, aug=False)
    
    print(f'Train dataset: {len(train_ds)} samples')
    print(f'Val dataset: {len(val_ds)} samples')
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, 
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=False)
    
    # Train
    run(train_loader, val_loader, epochs=args.epochs, lr=args.lr, save_path=args.save_path)
