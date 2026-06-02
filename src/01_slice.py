import os, nibabel as nib, numpy as np, cv2, glob, traceback
from sklearn.model_selection import train_test_split

# ---------- USER SETTINGS ----------
RAW = r'C:\Users\student\Desktop\unet\data\raw\database'   # <-- change only here if needed
OUT = r'C:\Users\student\Desktop\unet\data\png'     # must match project tree
# ------------------------------------

for s in ['train', 'val', 'test']:
    for f in ['img', 'mask']:
        os.makedirs(os.path.join(OUT, s, f), exist_ok=True)

train_pats = sorted(glob.glob(os.path.join(RAW, 'training', 'patient*')))
if not train_pats:
    raise FileNotFoundError(f'No training patients found in {RAW}\\training')

train_pats, val_pats = train_test_split(train_pats, test_size=0.15, random_state=42)
test_pats  = sorted(glob.glob(os.path.join(RAW, 'testing', 'patient*')))

def save_slices(pat_list, split):
    idx = 0
    for pat in pat_list:
        name = os.path.basename(pat)
        info_file = os.path.join(pat, 'Info.cfg')
        if not os.path.isfile(info_file):
            print('[WARN] skipping – no Info.cfg:', pat)
            continue
        with open(info_file) as f:
            info = f.read()
        try:
            ed = int(info.split('ED:')[1].split()[0])
            es = int(info.split('ES:')[1].split()[0])
        except IndexError:
            print('[WARN] bad Info.cfg:', info_file)
            continue

        for fr in [ed, es]:
            img_path = os.path.join(pat, f'{name}_frame{fr:02d}.nii.gz')
            msk_path = os.path.join(pat, f'{name}_frame{fr:02d}_gt.nii.gz')
            if not os.path.isfile(img_path) or not os.path.isfile(msk_path):
                print('[WARN] missing img or mask –', img_path, msk_path)
                continue

            img = nib.load(img_path).get_fdata()
            msk = nib.load(msk_path).get_fdata().astype(np.uint8)

            saved_any = False
            for sl in range(img.shape[2]):
                msl = msk[:, :, sl]
                if msl.sum() < 1:          # << lowered threshold
                    continue
                im = img[:, :, sl]
                im = (im - im.min()) / (im.max() - im.min() + 1e-9) * 255
                out_img  = os.path.join(OUT, split, 'img',  f'{idx:04d}.png')
                out_mask = os.path.join(OUT, split, 'mask', f'{idx:04d}.png')
                cv2.imwrite(out_img,  im.astype(np.uint8))
                cv2.imwrite(out_mask, msl)
                idx += 1
                saved_any = True
            if not saved_any:
                print(f'[INFO] {name} frame{fr} – no slice saved (mask empty)')
    print(f'{split}: total slices saved = {idx}')

save_slices(train_pats, 'train')
save_slices(val_pats,   'val')
save_slices(test_pats,  'test')
print('=== slicing finished ===')
# add at the very bottom
import subprocess
subprocess.Popen(f'explorer "{OUT}"')