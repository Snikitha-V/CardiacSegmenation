import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parent))

from sota import ACDCPngDataset, dice_loss, device, EffAttUNet  # noqa: E402


def main():
    val_ds = ACDCPngDataset('data/png/val/img', 'data/png/val/mask', aug=False)
    val_loader = DataLoader(val_ds, batch_size=24, shuffle=False, num_workers=0, pin_memory=False)

    net = EffAttUNet(n_classes=4).to(device)
    net.load_state_dict(torch.load('best_effv2m.pt', map_location=device))
    net.eval()

    dice_sum = 0.0
    n = 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            dice_sum += dice_loss(net(x), y).item() * y.size(0)
            n += y.size(0)

    val_dice = 1.0 - dice_sum / n
    print(f'Validation Dice: {val_dice:.5f}')


if __name__ == '__main__':
    main()
