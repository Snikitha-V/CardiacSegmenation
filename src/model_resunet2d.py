"""
2D Residual U-Net for Cardiac Segmentation
Based on 3D ResUNet architecture but for 2D slices
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock2D(nn.Module):
    """2D Residual block with Instance Normalization"""
    
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.in1 = nn.InstanceNorm2d(out_channels, affine=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.in2 = nn.InstanceNorm2d(out_channels, affine=True)
        
        self.relu = nn.LeakyReLU(0.01, inplace=True)
        
        # Skip connection
        self.skip = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm2d(out_channels, affine=True)
            )
    
    def forward(self, x):
        identity = self.skip(x)
        
        out = self.relu(self.in1(self.conv1(x)))
        out = self.in2(self.conv2(out))
        out = self.relu(out + identity)
        
        return out


class EncoderBlock2D(nn.Module):
    """2D Encoder block with residual connections and downsampling"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.res1 = ResidualBlock2D(in_channels, out_channels)
        self.res2 = ResidualBlock2D(out_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    
    def forward(self, x):
        x = self.res1(x)
        x = self.res2(x)
        pooled = self.pool(x)
        return x, pooled


class DecoderBlock2D(nn.Module):
    """2D Decoder block with upsampling and skip connections"""
    
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        
        self.upsample = nn.ConvTranspose2d(in_channels, in_channels // 2,
                                            kernel_size=2, stride=2)
        
        self.res1 = ResidualBlock2D(in_channels // 2 + skip_channels, out_channels)
        self.res2 = ResidualBlock2D(out_channels, out_channels)
    
    def forward(self, x, skip):
        x = self.upsample(x)
        
        # Handle size mismatch
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        
        x = torch.cat([x, skip], dim=1)
        x = self.res1(x)
        x = self.res2(x)
        
        return x


class ResUNet2D(nn.Module):
    """
    2D Residual U-Net for medical image segmentation
    
    Features:
    - 2D convolutions for slice-by-slice processing
    - Residual connections for better gradient flow
    - Instance normalization for medical imaging
    - LeakyReLU activation
    """
    
    def __init__(self, in_channels=1, num_classes=4, base_filters=32):
        super().__init__()
        
        # Initial convolution
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, base_filters, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(base_filters, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        
        # Encoder path
        self.encoder1 = EncoderBlock2D(base_filters, base_filters * 2)      # 64
        self.encoder2 = EncoderBlock2D(base_filters * 2, base_filters * 4)  # 128
        self.encoder3 = EncoderBlock2D(base_filters * 4, base_filters * 8)  # 256
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResidualBlock2D(base_filters * 8, base_filters * 16),  # 512
            ResidualBlock2D(base_filters * 16, base_filters * 16)
        )
        
        # Decoder path
        self.decoder3 = DecoderBlock2D(base_filters * 16, base_filters * 8, base_filters * 8)
        self.decoder2 = DecoderBlock2D(base_filters * 8, base_filters * 4, base_filters * 4)
        self.decoder1 = DecoderBlock2D(base_filters * 4, base_filters * 2, base_filters * 2)
        
        # Final layers
        self.final_upsample = nn.ConvTranspose2d(base_filters * 2, base_filters, kernel_size=2, stride=2)
        self.final_conv = nn.Sequential(
            ResidualBlock2D(base_filters + base_filters, base_filters),
            nn.Conv2d(base_filters, num_classes, kernel_size=1)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.InstanceNorm2d):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Store input size
        input_size = x.shape[2:]
        
        # Initial
        x0 = self.initial(x)
        
        # Encoder
        skip1, x1 = self.encoder1(x0)
        skip2, x2 = self.encoder2(x1)
        skip3, x3 = self.encoder3(x2)
        
        # Bottleneck
        x4 = self.bottleneck(x3)
        
        # Decoder
        x = self.decoder3(x4, skip3)
        x = self.decoder2(x, skip2)
        x = self.decoder1(x, skip1)
        
        # Final
        x = self.final_upsample(x)
        
        # Handle size mismatch with initial features
        if x.shape[2:] != x0.shape[2:]:
            x = F.interpolate(x, size=x0.shape[2:], mode='bilinear', align_corners=False)
        
        x = torch.cat([x, x0], dim=1)
        x = self.final_conv(x)
        
        # Resize to input size if needed
        if x.shape[2:] != input_size:
            x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)
        
        return x


if __name__ == "__main__":
    # Test the model
    print("Testing ResUNet2D...")
    model = ResUNet2D(in_channels=1, num_classes=4, base_filters=32)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Test forward pass
    x = torch.randn(2, 1, 256, 256)  # [B, C, H, W]
    with torch.no_grad():
        out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
