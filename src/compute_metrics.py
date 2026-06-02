import sys
from pathlib import Path

import numpy as np
import torch
from medpy.metric.binary import hd95
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parent))

from sota import ACDCPngDataset, EffAttUNet, device, dice_loss  # noqa: E402


def class_metrics(pred, gt, cls):
    p = (pred == cls).astype(np.uint8)
    g = (gt == cls).astype(np.uint8)
    if p.sum() == 0 and g.sum() == 0:
        return 1.0, 1.0, 0.0
    if p.sum() == 0 or g.sum() == 0:
        return 0.0, 0.0, 0.0
    intersection = (p * g).sum()
    dice = (2.0 * intersection) / (p.sum() + g.sum())
    iou = intersection / (p.sum() + g.sum() - intersection)
    distance = hd95(p, g)
    return dice, iou, distance


def main():
    val_ds = ACDCPngDataset('data/png/val/img', 'data/png/val/mask', aug=False)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=False)

    net = EffAttUNet(n_classes=4).to(device)
    net.load_state_dict(torch.load('best_effv2m.pt', map_location=device))
    net.eval()

    dice_sum = 0.0
    n = 0
    per_class = {1: {'dice': [], 'iou': [], 'hd95': []},
                 2: {'dice': [], 'iou': [], 'hd95': []},
                 3: {'dice': [], 'iou': [], 'hd95': []}}

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            logits = net(x)
            dice_sum += dice_loss(logits, y).item() * y.size(0)
            n += y.size(0)

            pred = torch.argmax(logits, dim=1).cpu().numpy()
            target = y.cpu().numpy()
            for b in range(pred.shape[0]):
                for cls in per_class:
                    d, i, h = class_metrics(pred[b], target[b], cls)
                    per_class[cls]['dice'].append(d)
                    per_class[cls]['iou'].append(i)
                    per_class[cls]['hd95'].append(h)

    global_dice = 1.0 - dice_sum / n
    print(f'Validation Dice (global): {global_dice:.5f}')

    for cls, name in zip([1, 2, 3], ['LV', 'MYO', 'RV']):
        dice_vals = np.array(per_class[cls]['dice'])
        iou_vals = np.array(per_class[cls]['iou'])
        hd_vals = np.array(per_class[cls]['hd95'])
        print(f'{name}: Dice={dice_vals.mean():.4f}±{dice_vals.std():.4f}  '
              f'IoU={iou_vals.mean():.4f}  HD95={hd_vals.mean():.2f}')

    class_dice_mean = np.mean([np.mean(per_class[c]['dice']) for c in per_class])
    print(f'Average Dice over classes: {class_dice_mean:.5f}')


if __name__ == '__main__':
    main()
