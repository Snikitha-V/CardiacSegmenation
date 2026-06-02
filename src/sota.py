# src/02_sota.py
import os
import glob
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from model_eff import EffAttUNet
from tqdm import tqdm
import albumentations as A
from contextlib import nullcontext

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------- loss ----------
def dice_loss(pred, tgt, smooth=1.):
    pred = F.softmax(pred, dim=1)
    tgt_oh = F.one_hot(tgt, num_classes=4).permute(0, 3, 1, 2).float()
    inter = (pred * tgt_oh).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + tgt_oh.sum(dim=(2, 3))
    return (1 - (2. * inter + smooth) / (union + smooth)).mean()

def loss_fn(p, t):
    return F.cross_entropy(p, t) + dice_loss(p, t)

# ---------- dataset ----------
class ACDCPngDataset(Dataset):
    def __init__(self, img_dir, mask_dir, size=256, aug=True):
        self.img_f = sorted(glob.glob(os.path.join(img_dir, '*.png')))
        self.mask_f = sorted(glob.glob(os.path.join(mask_dir, '*.png')))
        assert len(self.img_f) == len(self.mask_f), 'Mismatch'
        self.aug = aug
        common = [
            A.Resize(size, size, interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=[0.485], std=[0.229], max_pixel_value=255.0)
        ]
        aug_list = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=15, p=0.8),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(var_limit=(0.0, 0.05 * 255), p=0.5),
        ] + common
        self.trans = A.Compose(aug_list, additional_targets={'mask': 'mask'}) if aug else \
                     A.Compose(common, additional_targets={'mask': 'mask'})

    def __len__(self):
        return len(self.img_f)

    def __getitem__(self, idx):
        img = cv2.imread(self.img_f[idx], cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(self.mask_f[idx], cv2.IMREAD_GRAYSCALE)
        msk = np.clip(msk, 0, 3).astype(np.uint8)

        img = np.expand_dims(img, axis=-1)
        aug = self.trans(image=img, mask=msk)
        img_norm = aug['image']
        msk_aug = aug['mask']

        img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).float()
        msk_tensor = torch.from_numpy(msk_aug).long()
        return img_tensor, msk_tensor


# ---------- data ----------
train_ds = ACDCPngDataset('data/png/train/img', 'data/png/train/mask', aug=True)
val_ds   = ACDCPngDataset('data/png/val/img',   'data/png/val/mask',   aug=False)

print(f'[OK] Train: {len(train_ds)}  Val: {len(val_ds)}')

train_loader = DataLoader(train_ds, batch_size=24, shuffle=True, num_workers=0, pin_memory=False)
val_loader   = DataLoader(val_ds,   batch_size=24, shuffle=False, num_workers=0, pin_memory=False)


# ---------- train ----------
def run(train_loader, val_loader, epochs=120, lr=3e-4, wd_start=1e-4, wd_end=5e-5, clip_max_norm=1.0, dropout=0.1):
    net = EffAttUNet(n_classes=4, dropout=dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd_start)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if device.type == 'cuda':
        scaler = torch.amp.GradScaler(device='cuda')
        amp_context = lambda: torch.amp.autocast(device_type='cuda', dtype=torch.float16)
    else:
        scaler = None
        amp_context = nullcontext

    def set_weight_decay(value):
        for group in opt.param_groups:
            group['weight_decay'] = value
    best = 0
    for epoch in range(epochs):
        net.train()
        for x, y in tqdm(train_loader, leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with amp_context():
                logits = net(x)
                loss = loss_fn(logits, y)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip_max_norm)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip_max_norm)
                opt.step()
        sched.step()

        progress = (epoch + 1) / max(epochs, 1)
        target_wd = wd_start + (wd_end - wd_start) * progress
        set_weight_decay(target_wd)

        # quick val
        net.eval()
        with torch.no_grad():
            dice_sum, n = 0., 0
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                with amp_context():
                    dice_sum += dice_loss(net(x), y).item() * y.size(0)
                n += y.size(0)
            dice = 1 - dice_sum / n
        print(f'Epoch {epoch:03d}  val-dice {dice:.4f}')
        if dice > best:
            best = dice
            torch.save(net.state_dict(), 'best_effv2m.pt')
    print('Best val dice', best)


if __name__ == '__main__':
    print('Starting EfficientNet-V2-M training...')
    print(f'Device: {device}')
    run(train_loader, val_loader, epochs=120, lr=3e-4)