import torch, torch.nn.functional as F, os, sys, torch.nn as nn
from torch.utils.data import DataLoader
from dataset import ACDCPngDataset
from model_eff import EffAttUNet as AttUNet
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def dice_loss(pred, tgt, smooth=1.):
    pred = F.softmax(pred, dim=1)
    # Clamp target to valid class range [0, 3]
    tgt = torch.clamp(tgt, 0, 3)
    tgt_oh = F.one_hot(tgt, num_classes=4).permute(0,3,1,2).float()
    inter = (pred * tgt_oh).sum(dim=(2,3))
    union = pred.sum(dim=(2,3)) + tgt_oh.sum(dim=(2,3))
    return (1 - (2.*inter + smooth)/(union + smooth)).mean()


def per_class_dice(preds, targets, classes=[1,2,3]):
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
    return {c: (sum(v)/len(v) if len(v)>0 else 0.0) for c, v in dices.items()}


def run(train_loader, val_loader, epochs=150, lr=3e-4, class_weights=None):
    net = AttUNet(n_classes=4, base=64).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    # setup criterion with optional class weights
    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    best = 0.0
    for epoch in range(epochs):
        net.train()
        for x, y in tqdm(train_loader, leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = net(x)
            ce = criterion(logits, y)
            loss = ce + dice_loss(logits, y)
            loss.backward()
            opt.step()
        sched.step()
        # validation: compute per-class dice (exclude background)
        net.eval()
        with torch.no_grad():
            class_dices = {1: [], 2: [], 3: []}
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds = F.softmax(net(x), 1).argmax(1)
                per = per_class_dice(preds, y, classes=[1,2,3])
                for c, v in per.items():
                    class_dices[c].append(v)
            avg = {c: (sum(v)/len(v) if len(v)>0 else 0.0) for c, v in class_dices.items()}
            foreground_mean = sum(avg.values()) / len(avg)
        print(f'Epoch {epoch:03d}  val-dice-classes LV={avg[1]:.4f} MYO={avg[2]:.4f} RV={avg[3]:.4f}  FG-mean={foreground_mean:.4f}')
        if foreground_mean > best:
            best = foreground_mean
            torch.save(net.state_dict(), 'best_attunet.pt')
    print('Best foreground mean dice', best)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch_size', type=int, default=24)
    parser.add_argument('--train_dir', type=str, default='data/png/train')
    parser.add_argument('--val_dir', type=str, default='data/png/val')
    parser.add_argument('--extra_train_dir', type=str, default='')
    parser.add_argument('--use_class_weights', action='store_true', help='Compute class weights from masks and use in CE')
    args = parser.parse_args()

    print('Loading datasets...')
    # primary train dataset
    train_img = f"{args.train_dir}/img"
    train_msk = f"{args.train_dir}/mask"
    train_ds = ACDCPngDataset(train_img, train_msk, aug=True)

    # optional extra train dataset (e.g., artifacts)
    if args.extra_train_dir:
        from torch.utils.data import ConcatDataset
        extra_img = f"{args.extra_train_dir}/img"
        extra_msk = f"{args.extra_train_dir}/mask"
        extra_ds = ACDCPngDataset(extra_img, extra_msk, aug=True)
        train_ds = ConcatDataset([train_ds, extra_ds])

    val_ds = ACDCPngDataset(f"{args.val_dir}/img", f"{args.val_dir}/mask", aug=False)
    print(f'Train dataset: {len(train_ds)} samples')
    print(f'Val dataset: {len(val_ds)} samples')

    # compute class weights from training masks if requested
    class_weights = None
    if args.use_class_weights:
        import numpy as np, glob, cv2 as _cv2
        mask_paths = glob.glob(f"{args.train_dir}/mask/*.png") + glob.glob(f"{args.extra_train_dir}/mask/*.png") if args.extra_train_dir else glob.glob(f"{args.train_dir}/mask/*.png")
        counts = np.zeros(4, dtype=np.float64)
        for mp in mask_paths:
            m = _cv2.imread(mp, _cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            for c in range(4):
                counts[c] += (m == c).sum()
        # invert frequency (avoid div by zero)
        freq = counts / counts.sum()
        weights = 1.0 / (freq + 1e-6)
        weights = weights / weights.mean()
        class_weights = torch.tensor(weights, dtype=torch.float32)
        print('Using class weights (background included):', class_weights.numpy())

    # Use num_workers=0 for Windows compatibility, disable pin_memory
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)
    print('Starting training...')
    run(train_loader, val_loader, epochs=args.epochs, lr=3e-4, class_weights=class_weights)