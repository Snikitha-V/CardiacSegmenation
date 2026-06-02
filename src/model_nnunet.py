# src/model_nnunet.py
# nnU-Net style architecture for medical image segmentation
# Based on the original nnU-Net paper: https://arxiv.org/abs/1809.10486
# Key features: Instance Normalization, LeakyReLU, Deep Supervision, Residual Connections

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Basic conv block: Conv -> InstanceNorm -> LeakyReLU"""
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class ResidualBlock(nn.Module):
    """nnU-Net style residual block with two conv layers"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = ConvBlock(in_ch, out_ch)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True)
        )
        self.lrelu = nn.LeakyReLU(0.01, inplace=True)
        
        # Skip connection with 1x1 conv if channels differ
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    
    def forward(self, x):
        identity = self.skip(x)
        out = self.conv1(x)
        out = self.conv2(out)
        return self.lrelu(out + identity)


class StackedResBlock(nn.Module):
    """Stack of residual blocks (nnU-Net uses 2 conv blocks per level)"""
    def __init__(self, in_ch, out_ch, n_blocks=2):
        super().__init__()
        blocks = [ResidualBlock(in_ch, out_ch)]
        for _ in range(n_blocks - 1):
            blocks.append(ResidualBlock(out_ch, out_ch))
        self.blocks = nn.Sequential(*blocks)
    
    def forward(self, x):
        return self.blocks(x)


class Encoder(nn.Module):
    """nnU-Net encoder with strided convolutions for downsampling"""
    def __init__(self, in_ch=1, base_filters=32, n_stages=5):
        super().__init__()
        self.n_stages = n_stages
        
        # Initial conv
        self.init_conv = ConvBlock(in_ch, base_filters)
        
        # Calculate filter sizes for each stage
        self.filter_sizes = [base_filters]
        f = base_filters
        for i in range(1, n_stages):
            f = min(f * 2, 320)  # Cap at 320 like nnU-Net
            self.filter_sizes.append(f)
        
        # Encoder stages
        self.stages = nn.ModuleList()
        self.downsample = nn.ModuleList()
        
        for i in range(n_stages):
            in_f = self.filter_sizes[i]
            out_f = self.filter_sizes[i]
            self.stages.append(StackedResBlock(in_f, out_f))
            
            if i < n_stages - 1:
                next_f = self.filter_sizes[i + 1]
                self.downsample.append(
                    nn.Conv2d(out_f, next_f, kernel_size=2, stride=2)
                )
    
    def forward(self, x):
        features = []
        x = self.init_conv(x)
        
        for i in range(self.n_stages):
            x = self.stages[i](x)
            features.append(x)
            if i < self.n_stages - 1:
                x = self.downsample[i](x)
        
        return features


class Decoder(nn.Module):
    """nnU-Net decoder with transposed convolutions for upsampling"""
    def __init__(self, n_classes=4, base_filters=32, n_stages=5):
        super().__init__()
        self.n_stages = n_stages
        
        # Calculate filter sizes for each stage (matching encoder)
        self.filters = [base_filters]
        f = base_filters
        for i in range(1, n_stages):
            f = min(f * 2, 320)
            self.filters.append(f)
        
        # Decoder stages (reverse order)
        self.upsample = nn.ModuleList()
        self.stages = nn.ModuleList()
        self.deep_supervision = nn.ModuleList()
        
        for i in range(n_stages - 1, 0, -1):
            in_f = self.filters[i]
            out_f = self.filters[i - 1]
            
            # Transposed conv for upsampling
            self.upsample.append(
                nn.ConvTranspose2d(in_f, out_f, kernel_size=2, stride=2)
            )
            
            # Decoder block (takes concatenated features)
            self.stages.append(StackedResBlock(out_f * 2, out_f))
            
            # Deep supervision output at each level
            self.deep_supervision.append(
                nn.Conv2d(out_f, n_classes, 1)
            )
        
        # Final segmentation head
        self.seg_head = nn.Conv2d(base_filters, n_classes, 1)
    
    def forward(self, features, return_deep_sup=False):
        # Start from bottleneck
        x = features[-1]
        deep_outputs = []
        
        for i, (up, stage) in enumerate(zip(self.upsample, self.stages)):
            # Upsample
            x = up(x)
            
            # Skip connection from encoder
            skip = features[self.n_stages - 2 - i]
            
            # Handle size mismatch
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            
            # Concatenate and process
            x = torch.cat([x, skip], dim=1)
            x = stage(x)
            
            # Deep supervision
            if return_deep_sup:
                deep_outputs.append(self.deep_supervision[i](x))
        
        # Final output
        out = self.seg_head(x)
        
        if return_deep_sup:
            return out, deep_outputs
        return out


class nnUNet(nn.Module):
    """
    nnU-Net style architecture for 2D medical image segmentation
    
    Key features:
    - Instance Normalization (better for small batches)
    - LeakyReLU activation
    - Residual connections
    - Deep supervision during training
    - Strided convolutions for downsampling
    - Transposed convolutions for upsampling
    """
    def __init__(self, in_ch=1, n_classes=4, base_filters=32, n_stages=5):
        super().__init__()
        self.encoder = Encoder(in_ch, base_filters, n_stages)
        self.decoder = Decoder(n_classes, base_filters, n_stages)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, a=0.01, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.InstanceNorm2d):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x, deep_supervision=False):
        features = self.encoder(x)
        return self.decoder(features, return_deep_sup=deep_supervision)


if __name__ == '__main__':
    # Test model
    model = nnUNet(in_ch=1, n_classes=4, base_filters=32, n_stages=5)
    x = torch.randn(2, 1, 256, 256)
    
    # Normal forward
    out = model(x)
    print(f'Input shape: {x.shape}')
    print(f'Output shape: {out.shape}')
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')
    
    # With deep supervision
    out, deep = model(x, deep_supervision=True)
    print(f'\nWith deep supervision:')
    print(f'Main output: {out.shape}')
    for i, d in enumerate(deep):
        print(f'Deep {i}: {d.shape}')
