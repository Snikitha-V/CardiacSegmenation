# src/check_dice.py
import torch
import torch.nn.functional as F
import cv2
import numpy as np
import glob
import os
from model_eff import EffAttUNet

device = torch.device('cuda')
net = EffAttUNet(n_classes=4).to(device)
net.eval()

# ---------- ONE sample ----------
img_path = glob.glob('data/png/train/img/*.png')[0]
mask_path = glob.glob('data/png/train/mask/*.png')[0]

# Load as GRAYSCALE (1 channel) - model expects this!
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # 1 channel
msk = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
msk = np.clip(msk, 0, 3).astype(np.uint8)

# ---------- albumentations (your exact pipeline) ----------
import albumentations as A
trans = A.Compose([
    A.Resize(256, 256, interpolation=cv2.INTER_LINEAR),
])
aug = trans(image=img)
img_resized = aug['image'].astype(np.float32)
# Manually normalize grayscale image
img_norm = img_resized / 255.0
img_norm = (img_norm - np.array([0.485])) / np.array([0.229])
# Add channel dimension for model: (H, W) -> (1, H, W)
img_norm = np.expand_dims(img_norm, axis=0)  # (1, H, W)

# Mask stays as is
trans_mask = A.Compose([A.Resize(256, 256, interpolation=cv2.INTER_NEAREST)])
aug_mask = trans_mask(image=img, mask=msk)
msk_aug = aug_mask['mask']  # Should be 256x256

# ---------- checks ----------
print('1.  img range        ', img_norm.min(), '-', img_norm.max())
print('2.  mask unique      ', np.unique(msk_aug))
print('3.  mask dtype       ', msk_aug.dtype)

# ---------- model ----------
# img_norm is already (1, H, W), just add batch dimension
x = torch.from_numpy(img_norm).unsqueeze(0).float().to(device)  # (1, 1, H, W)
with torch.no_grad():
    out = net(x)
print('4.  logit shape      ', out.shape)
print('5.  logit range      ', out.min().item(), '-', out.max().item())

# ---------- dice ----------
pred = out.argmax(1)  # [B, H, W]
# Resize predictions to match mask size if needed
if pred.shape[-2:] != (256, 256):
    pred = F.interpolate(pred.float().unsqueeze(1), size=(256, 256), mode='nearest').squeeze(1).long()

y = torch.from_numpy(msk_aug).long().unsqueeze(0).to(device)
dice = (2 * (pred == y).float().sum()) / (pred.numel() + y.numel())
print('6.  single-sample Dice', dice.item())