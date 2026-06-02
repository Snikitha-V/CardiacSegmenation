import os
import shutil
import csv
from PIL import Image
import numpy as np

ROOT = os.path.dirname(os.path.dirname(__file__))
IMG_DIR = os.path.join(ROOT, 'data', 'png', 'train_artifact', 'img')
MASK_DIR = os.path.join(ROOT, 'data', 'png', 'train_artifact', 'mask')
TO_FIX = os.path.join(ROOT, 'data', 'png', 'train_artifact', 'to_fix')
FIXED_IMG = os.path.join(ROOT, 'data', 'png', 'train_artifact', 'fixed', 'img')
FIXED_MASK = os.path.join(ROOT, 'data', 'png', 'train_artifact', 'fixed', 'mask')
REPORT_CSV = os.path.join(ROOT, 'scripts', 'artifact_report.csv')

os.makedirs(TO_FIX, exist_ok=True)
os.makedirs(FIXED_IMG, exist_ok=True)
os.makedirs(FIXED_MASK, exist_ok=True)

def find_mask(fname):
    # common patterns: same name, or base + '_mask.png'
    p = os.path.join(MASK_DIR, fname)
    if os.path.exists(p):
        return p
    base = os.path.splitext(fname)[0]
    alt = os.path.join(MASK_DIR, base + '_mask.png')
    if os.path.exists(alt):
        return alt
    return None

files = sorted([f for f in os.listdir(IMG_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
sample = files[:30]

rows = []
summary = {'checked':0,'corrupted':0,'missing_mask':0,'size_mismatch':0,'empty_mask':0,'converted':0,'resized_mask':0}

for fname in sample:
    summary['checked'] += 1
    img_path = os.path.join(IMG_DIR, fname)
    mask_path = find_mask(fname)
    rec = {'file': fname, 'img_path': img_path, 'mask_path': mask_path, 'issues': ''}
    issues = []
    try:
        img = Image.open(img_path)
        img.load()
    except Exception as e:
        issues.append('corrupted_img:'+str(e))
        summary['corrupted'] += 1
        # copy to to_fix
        shutil.copy2(img_path, TO_FIX)
        rec['issues'] = ';'.join(issues)
        rows.append(rec)
        continue

    w,h = img.size
    mode = img.mode
    img_arr = np.array(img)
    unique_vals = np.unique(img_arr)

    # simple heuristics
    if unique_vals.size < 3:
        issues.append(f'low_unique_vals({unique_vals.size})')

    if mode != 'RGB':
        # convert and save to fixed
        try:
            conv = img.convert('RGB')
            conv.save(os.path.join(FIXED_IMG, fname))
            issues.append('converted_to_RGB')
            summary['converted'] += 1
        except Exception as e:
            issues.append('convert_failed:'+str(e))

    if not mask_path or not os.path.exists(mask_path):
        issues.append('missing_mask')
        summary['missing_mask'] += 1
        # copy image to to_fix for manual annotation
        shutil.copy2(img_path, TO_FIX)
    else:
        try:
            mask = Image.open(mask_path)
            mask.load()
            mw,mh = mask.size
            mask_arr = np.array(mask)
            if (mw,mh) != (w,h):
                # try resize mask to image size (nearest)
                try:
                    resized = mask.resize((w,h), resample=Image.NEAREST)
                    resized.save(os.path.join(FIXED_MASK, os.path.basename(mask_path)))
                    issues.append(f'mask_resized_from_{mw}x{mh}')
                    summary['resized_mask'] += 1
                    summary['size_mismatch'] += 1
                except Exception as e:
                    issues.append('mask_resize_failed:'+str(e))
                    summary['size_mismatch'] += 1
                    shutil.copy2(img_path, TO_FIX)
            # check if mask is essentially empty
            if np.max(mask_arr) == 0:
                issues.append('empty_mask')
                summary['empty_mask'] += 1
                shutil.copy2(img_path, TO_FIX)
        except Exception as e:
            issues.append('corrupted_mask:'+str(e))
            shutil.copy2(img_path, TO_FIX)

    rec['issues'] = ';'.join(issues) if issues else 'ok'
    rows.append(rec)

# write CSV
with open(REPORT_CSV, 'w', newline='', encoding='utf-8') as f:
    wcsv = csv.DictWriter(f, fieldnames=['file','img_path','mask_path','issues'])
    wcsv.writeheader()
    for r in rows:
        wcsv.writerow(r)

# print summary
print('Inspected', summary['checked'], 'files (sample).')
print('Corrupted images:', summary['corrupted'])
print('Missing masks:', summary['missing_mask'])
print('Mask size mismatches:', summary['size_mismatch'])
print('Empty masks:', summary['empty_mask'])
print('Converted images to RGB (saved in fixed):', summary['converted'])
print('Resized masks (saved in fixed):', summary['resized_mask'])
print('Report saved to', REPORT_CSV)
print('Files copied to', TO_FIX, 'for manual review')

# exit code

