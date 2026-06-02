# src/03_eval_tta.py
import torch, torch.nn.functional as F, os, cv2, numpy as np
from torch.utils.data import DataLoader
from model import AttUNet
from dataset import ACDCPngDataset
from medpy.metric.binary import hd95
from tqdm import tqdm
import albumentations as A

device = torch.device('cuda')

def apply_tta(model, x):
    """flip + rotate 0,90,180,270 -> 8 preds averaged"""
    preds = []
    for flip in [False, True]:
        for k in [0, 1, 2, 3]:
            x_ = x
            if flip: x_ = torch.flip(x_, dims=[3])
            x_ = torch.rot90(x_, k, dims=[2, 3])
            with torch.no_grad():
                p = F.softmax(model(x_), 1)
            p = torch.rot90(p, -k, dims=[2, 3])
            if flip: p = torch.flip(p, dims=[3])
            preds.append(p)
    return torch.stack(preds).mean(0)

def metrics(pred, gt, cls, vx=1.25):
    p = (pred == cls).astype(np.uint8)
    g = (gt == cls).astype(np.uint8)
    if p.sum() == 0 or g.sum() == 0: return 0., 0., 0.
    dice = (2 * (p * g).sum()) / (p.sum() + g.sum())
    iou  = (p * g).sum() / (p.sum() + g.sum() - (p * g).sum())
    hd   = hd95(p, g, voxelspacing=vx)
    return dice, iou, hd

def evaluate(net, loader, save_dir='preds_tta'):
    os.makedirs(save_dir, exist_ok=True)
    dices, ious, hds = {1: [], 2: [], 3: []}, {1: [], 2: [], 3: []}, {1: [], 2: [], 3: []}
    for idx, (x, y) in enumerate(tqdm(loader)):
        x = x.to(device)
        pred = apply_tta(net, x).argmax(1).cpu().numpy()
        y_np = y.numpy()
        for b in range(pred.shape[0]):
            for cls in [1, 2, 3]:
                d, i, h = metrics(pred[b], y_np[b], cls)
                dices[cls].append(d); ious[cls].append(i); hds[cls].append(h)
            overlay = np.zeros((*pred[b].shape, 3), dtype=np.uint8)
            overlay[pred[b] == 1] = [255, 0, 0]
            overlay[pred[b] == 2] = [0, 255, 0]
            overlay[pred[b] == 3] = [0, 0, 255]
            cv2.imwrite(os.path.join(save_dir, f'{idx:04d}_{b}.png'), overlay)
    for cls, name in zip([1, 2, 3], ['LV ', 'MYO', 'RV ']):
        print(f'{name}  Dice={np.mean(dices[cls]):.4f}±{np.std(dices[cls]):.3f}  '
              f'IoU={np.mean(ious[cls]):.4f}  HD95={np.mean(hds[cls]):.2f}')
    global_dice = np.mean([np.mean(dices[c]) for c in [1, 2, 3]])
    print('TTA Global Avg Dice =', global_dice)


if __name__ == '__main__':
    net = AttUNet(in_ch=1, n_classes=4, base=64).to(device)   # 4 classes
    net.load_state_dict(torch.load('best_attunet.pt', map_location=device))
    test_ds = ACDCPngDataset('data/png/test/img', 'data/png/test/mask', aug=False)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=False)
    evaluate(net, test_loader, save_dir='preds_tta')