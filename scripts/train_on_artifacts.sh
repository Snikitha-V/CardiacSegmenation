@echo off
:: Helper batch to run conversion + training on Windows
C:/Users/student/Desktop/unet/venv/Scripts/python.exe scripts/convert_nii_to_png.py --input_dir data/generated_motion/train --output_png_dir data/png --split train_artifact
C:/Users/student/Desktop/unet/venv/Scripts/python.exe src/02_train.py --epochs 20 --batch_size 16 --train_dir data/png/train --extra_train_dir data/png/train_artifact --val_dir data/png/val
