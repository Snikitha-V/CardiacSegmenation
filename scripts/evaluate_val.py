import torch, torch.nn.functional as F, os, cv2, numpy as np
from torch.utils.data import DataLoader
from model_eff import EffAttUNet
from dataset import ACDCPngDataset
from medpy.metric.binary import hd95
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def metrics(pred, gt, cls, vx=1.25):
    p = (pred == cls).astype(np.uint8)
    g = (gt == cls).astype(np.uint8)
    if p.sum() == 0 or g.sum() == 0:
        return 0., 0., 0.
    dice = (2 * (p * g).sum()) / (p.sum() + g.sum())
    iou  = (p * g).sum() / (p.sum() + g.sum() - (p * g).sum())
    try:
        hd   = hd95(p, g, voxelspacing=vx)
    except Exception:
        hd = 0.0
    return dice, iou, hd


def evaluate(net, loader, save_dir='preds_val'):
    os.makedirs(save_dir, exist_ok=True)
    dices, ious, hds = {1: [], 2: [], 3: []}, {1: [], 2: [], 3: []}, {1: [], 2: [], 3: []}
    for idx, (x, y) in enumerate(tqdm(loader)):
        x = x.to(device)
        with torch.no_grad():
            p = F.softmax(net(x), 1).argmax(1).cpu().numpy()
        y_np = y.numpy()
        for b in range(p.shape[0]):
            for cls in [1, 2, 3]:
                d, i, h = metrics(p[b], y_np[b], cls)
                dices[cls].append(d); ious[cls].append(i); hds[cls].append(h)
            overlay = np.zeros((*p[b].shape, 3), dtype=np.uint8)
            overlay[p[b] == 1] = [255, 0, 0]
            overlay[p[b] == 2] = [0, 255, 0]
            overlay[p[b] == 3] = [0, 0, 255]
            cv2.imwrite(os.path.join(save_dir, f'{idx:04d}_{b}.png'), overlay)
    for cls, name in zip([1, 2, 3], ['LV ', 'MYO', 'RV ']):
        print(f'{name}  Dice={np.mean(dices[cls]):.4f}±{np.std(dices[cls]):.3f}  '
              f'IoU={np.mean(ious[cls]):.4f}  HD95={np.mean(hds[cls]):.2f}')
    global_dice = np.mean([np.mean(dices[c]) for c in [1, 2, 3]])
    print('VAL Global Avg Dice =', global_dice)


if __name__ == '__main__':
    net = EffAttUNet(n_classes=4, base=64).to(device)
    net.load_state_dict(torch.load('best_attunet.pt', map_location=device))
    val_ds = ACDCPngDataset('data/png/val/img', 'data/png/val/mask', aug=False)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=False)
    evaluate(net, val_loader, save_dir='preds_val')