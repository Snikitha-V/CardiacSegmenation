# src/dataset.py
import os
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A


class ACDCPngDataset(Dataset):
    def __init__(self, img_dir, mask_dir, size=256, aug=True):
        self.img_f = sorted(glob.glob(os.path.join(img_dir, '*.png')))
        self.mask_f = sorted(glob.glob(os.path.join(mask_dir, '*.png')))
        assert len(self.img_f) == len(self.mask_f), 'Image/mask count mismatch'
        self.size = size
        self.aug = aug

    def __len__(self):
        return len(self.img_f)

    def __getitem__(self, idx):
        img = cv2.imread(self.img_f[idx], cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(self.mask_f[idx], cv2.IMREAD_GRAYSCALE)

        # Clamp mask to valid range [0, 3] before any processing
        msk = np.clip(msk, 0, 3).astype(np.uint8)

        # Image-only augmentation pipeline (never apply to mask)
        if self.aug:
            aug_pipeline = A.Compose([
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=15, p=0.8),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.GaussNoise(var_limit=(0.0, 0.05*255), p=0.5),
            ])
            img = aug_pipeline(image=img)['image']

        # Resize image and normalize
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        # Min-max normalization followed by standard normalization
        if img.max() > img.min():
            img = (img.astype(np.float32) - img.min()) / (img.max() - img.min())
        else:
            img = img.astype(np.float32)
        img = (img - 0.147) / (0.224 + 1e-5)
        
        # Resize mask only (no normalization, nearest neighbor to preserve class labels)
        msk = cv2.resize(msk, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        msk = np.clip(msk, 0, 3).astype(np.uint8)

        # Convert to tensors
        img_tensor = torch.from_numpy(img).unsqueeze(0).float()
        msk_tensor = torch.from_numpy(msk).long()
        return img_tensor, msk_tensor