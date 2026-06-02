# Evaluate EfficientNetV2-M on test set
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import jaccard_score

def dice_score(y_true, y_pred):
    intersection = np.sum(y_true * y_pred)
    return 2.0 * intersection / (np.sum(y_true) + np.sum(y_pred) + 1e-6)
from model_eff import EffAttUNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class ACDCTestDataset(Dataset):
    def __init__(self, img_dir, mask_dir, size=256):
        self.img_f = sorted(glob.glob(f'{img_dir}/*.png'))
        self.mask_f = sorted(glob.glob(f'{mask_dir}/*.png'))
        assert len(self.img_f) == len(self.mask_f)
        self.size = size

    def __len__(self): return len(self.img_f)

    def __getitem__(self, idx):
        img = cv2.imread(self.img_f[idx], cv2.IMREAD_GRAYSCALE).astype(np.float32)
        msk = cv2.imread(self.mask_f[idx], cv2.IMREAD_GRAYSCALE).astype(np.int64)
        
        # Handle empty/invalid images
        if img is None or msk is None or img.size == 0 or msk.size == 0:
            return None, None
        
        msk = np.clip(msk, 0, 3)
        
        img = cv2.resize(img, (self.size, self.size), cv2.INTER_LINEAR)
        msk = cv2.resize(msk, (self.size, self.size), cv2.INTER_NEAREST)
        
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        img = (img - 0.147) / 0.224
        
        img_tensor = torch.from_numpy(img).unsqueeze(0).float()
        msk_tensor = torch.from_numpy(msk).long()
        return img_tensor, msk_tensor

# Load model
net = EffAttUNet(n_classes=4).to(device)
net.load_state_dict(torch.load('best_effv2m.pt'))
net.eval()

# Load test data (from ACDC raw database)
import os
test_img_dir = 'data/png/test/img'
test_msk_dir = 'data/png/test/mask'
if not os.path.exists(test_img_dir):
    print(f"Test path not found: {test_img_dir}")
    print("Available paths:")
    for p in os.listdir('data/png/'):
        print(f"  data/png/{p}")
    exit(1)

test_ds = ACDCTestDataset(test_img_dir, test_msk_dir)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=False)

print(f'Test dataset: {len(test_ds)} samples')

# Evaluate
global_dice = 0
class_dice = {1: [], 2: [], 3: []}

with torch.no_grad():
    for batch in test_loader:
        if batch[0] is None:
            continue
        x, y = batch
        x, y = x.to(device), y.to(device)
        pred = net(x).argmax(dim=1)
        
        for cls in [1, 2, 3]:
            y_bin = (y == cls).float().cpu().numpy().flatten()
            pred_bin = (pred == cls).float().cpu().numpy().flatten()
            dice = dice_score(y_bin, pred_bin)
            class_dice[cls].append(dice)

# Report
print('\nEfficientNetV2-M Test Results:')
for cls, name in [(1, 'LV'), (2, 'MYO'), (3, 'RV')]:
    mean_dice = np.mean(class_dice[cls])
    std_dice = np.std(class_dice[cls])
    print(f'{name} Dice: {mean_dice:.4f} ± {std_dice:.4f}')

avg_dice = np.mean([np.mean(class_dice[c]) for c in [1,2,3]])
print(f'Global Dice: {avg_dice:.4f}')
print(f'\nComparison: AttUNet baseline = 0.6959, EffV2M = {avg_dice:.4f}')
