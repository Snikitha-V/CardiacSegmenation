import tensorflow as tf
import torch
import timm
import numpy as np
import os

print('Converting TensorFlow EfficientNetV2-M to PyTorch...')

# TF checkpoint path (these are v1-style checkpoint files)
ckpt_path = 'weights/efficientnetv2-m-21k-ft1k/model'
output_pth = 'weights/efficientnetv2_m_pretrained.pth'

print(f'Loading TF checkpoint from: {ckpt_path}')

# Load TF v1 checkpoint
try:
    reader = tf.train.load_checkpoint(ckpt_path)
    shape_map = reader.get_variable_to_shape_map()
    print(f'✓ TF checkpoint loaded, {len(shape_map)} variables found')
    
    # Extract all variables from checkpoint
    state_tf = {}
    for var_name in shape_map.keys():
        tensor = reader.get_tensor(var_name)
        # Handle different dtypes and only keep float weights
        if tensor.dtype in [np.float32, np.float64]:
            state_tf[var_name] = torch.from_numpy(tensor.copy())
    
except Exception as e:
    print(f'Error loading TF checkpoint: {e}')
    exit(1)

# Create PyTorch model (same architecture)
print('Creating PyTorch model architecture...')
model_pt = timm.create_model('efficientnetv2_m', pretrained=False, features_only=True)
state_pt = model_pt.state_dict()

print(f'PyTorch model has {len(state_pt)} parameters')

# Map TF weights to PyTorch
print('Mapping TF weights to PyTorch format...')
mapped = {}
matched = 0

for pt_key in state_pt.keys():
    # Try exact match first
    if pt_key in state_tf:
        mapped[pt_key] = state_tf[pt_key]
        matched += 1
    else:
        # Try common TF naming conventions
        tf_key_variants = [
            pt_key.replace('.', '/'),
            'efficientnet_model/' + pt_key,
            'efficientnet_model/' + pt_key.replace('.', '/'),
        ]
        found = False
        for tf_key in tf_key_variants:
            if tf_key in state_tf:
                mapped[pt_key] = state_tf[tf_key]
                matched += 1
                found = True
                break

print(f'Mapped {matched}/{len(state_pt)} parameters')

# Save PyTorch state-dict
torch.save(mapped, output_pth)

file_size = os.path.getsize(output_pth) / (1024**2)
print(f'✓ Saved to {output_pth} ({file_size:.1f} MB)')
print('Ready to use with: model.load_state_dict(torch.load(output_pth))')