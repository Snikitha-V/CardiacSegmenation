"""
3D Residual U-Net for Volumetric Cardiac Segmentation
Processes full 3D volumes for spatial context across slices
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock3D(nn.Module):
    """3D Residual block with Instance Normalization"""
    
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.in1 = nn.InstanceNorm3d(out_channels, affine=True)
        
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.in2 = nn.InstanceNorm3d(out_channels, affine=True)
        
        self.relu = nn.LeakyReLU(0.01, inplace=True)
        
        # Skip connection
        self.skip = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_channels, affine=True)
            )
    
    def forward(self, x):
        identity = self.skip(x)
        
        out = self.relu(self.in1(self.conv1(x)))
        out = self.in2(self.conv2(out))
        out = self.relu(out + identity)
        
        return out


class EncoderBlock3D(nn.Module):
    """3D Encoder block with residual connections and downsampling"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.res1 = ResidualBlock3D(in_channels, out_channels)
        self.res2 = ResidualBlock3D(out_channels, out_channels)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
    
    def forward(self, x):
        x = self.res1(x)
        x = self.res2(x)
        pooled = self.pool(x)
        return x, pooled


class DecoderBlock3D(nn.Module):
    """3D Decoder block with upsampling and skip connections"""
    
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        
        self.upsample = nn.ConvTranspose3d(in_channels, in_channels // 2,
                                            kernel_size=2, stride=2)
        
        self.res1 = ResidualBlock3D(in_channels // 2 + skip_channels, out_channels)
        self.res2 = ResidualBlock3D(out_channels, out_channels)
    
    def forward(self, x, skip):
        x = self.upsample(x)
        
        # Handle size mismatch
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
        
        x = torch.cat([x, skip], dim=1)
        x = self.res1(x)
        x = self.res2(x)
        
        return x


class ResUNet3D(nn.Module):
    """
    3D Residual U-Net for volumetric medical image segmentation
    
    Features:
    - 3D convolutions for spatial context
    - Residual connections for better gradient flow
    - Instance normalization for medical imaging
    - LeakyReLU activation
    """
    
    def __init__(self, in_channels=1, num_classes=4, base_filters=32):
        super().__init__()
        
        # Initial convolution
        self.initial = nn.Sequential(
            nn.Conv3d(in_channels, base_filters, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(base_filters, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        
        # Encoder path
        self.encoder1 = EncoderBlock3D(base_filters, base_filters * 2)      # 64
        self.encoder2 = EncoderBlock3D(base_filters * 2, base_filters * 4)  # 128
        self.encoder3 = EncoderBlock3D(base_filters * 4, base_filters * 8)  # 256
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResidualBlock3D(base_filters * 8, base_filters * 16),  # 512
            ResidualBlock3D(base_filters * 16, base_filters * 16)
        )
        
        # Decoder path
        self.decoder3 = DecoderBlock3D(base_filters * 16, base_filters * 8, base_filters * 8)
        self.decoder2 = DecoderBlock3D(base_filters * 8, base_filters * 4, base_filters * 4)
        self.decoder1 = DecoderBlock3D(base_filters * 4, base_filters * 2, base_filters * 2)
        
        # Final layers
        self.final_upsample = nn.ConvTranspose3d(base_filters * 2, base_filters, kernel_size=2, stride=2)
        self.final_conv = nn.Sequential(
            ResidualBlock3D(base_filters + base_filters, base_filters),
            nn.Conv3d(base_filters, num_classes, kernel_size=1)
        )
        
        # Store initial features for skip
        self.skip_initial = None
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d) or isinstance(m, nn.ConvTranspose3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.InstanceNorm3d):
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
            x = F.interpolate(x, size=x0.shape[2:], mode='trilinear', align_corners=False)
        
        x = torch.cat([x, x0], dim=1)
        x = self.final_conv(x)
        
        # Resize to input size if needed
        if x.shape[2:] != input_size:
            x = F.interpolate(x, size=input_size, mode='trilinear', align_corners=False)
        
        return x


class ResUNet3DLite(nn.Module):
    """
    Lighter version of 3D Res U-Net for memory-constrained environments
    Uses fewer filters and shallower architecture
    """
    
    def __init__(self, in_channels=1, num_classes=4, base_filters=16):
        super().__init__()
        
        # Initial convolution
        self.initial = nn.Sequential(
            nn.Conv3d(in_channels, base_filters, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(base_filters, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        
        # Encoder (shallower)
        self.encoder1 = EncoderBlock3D(base_filters, base_filters * 2)      # 32
        self.encoder2 = EncoderBlock3D(base_filters * 2, base_filters * 4)  # 64
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResidualBlock3D(base_filters * 4, base_filters * 8),  # 128
            ResidualBlock3D(base_filters * 8, base_filters * 8)
        )
        
        # Decoder
        self.decoder2 = DecoderBlock3D(base_filters * 8, base_filters * 4, base_filters * 4)
        self.decoder1 = DecoderBlock3D(base_filters * 4, base_filters * 2, base_filters * 2)
        
        # Final
        self.final = nn.Sequential(
            nn.ConvTranspose3d(base_filters * 2, base_filters, kernel_size=2, stride=2),
            nn.InstanceNorm3d(base_filters, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(base_filters, num_classes, kernel_size=1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d) or isinstance(m, nn.ConvTranspose3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.InstanceNorm3d):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        input_size = x.shape[2:]
        
        x0 = self.initial(x)
        
        skip1, x1 = self.encoder1(x0)
        skip2, x2 = self.encoder2(x1)
        
        x3 = self.bottleneck(x2)
        
        x = self.decoder2(x3, skip2)
        x = self.decoder1(x, skip1)
        
        x = self.final(x)
        
        if x.shape[2:] != input_size:
            x = F.interpolate(x, size=input_size, mode='trilinear', align_corners=False)
        
        return x


if __name__ == "__main__":
    # Test the model
    print("Testing ResUNet3D...")
    model = ResUNet3D(in_channels=1, num_classes=4, base_filters=32)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Test forward pass
    x = torch.randn(1, 1, 16, 128, 128)  # [B, C, D, H, W]
    with torch.no_grad():
        out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    print("\nTesting ResUNet3DLite...")
    model_lite = ResUNet3DLite(in_channels=1, num_classes=4, base_filters=16)
    total_params_lite = sum(p.numel() for p in model_lite.parameters())
    print(f"Lite parameters: {total_params_lite:,}")
    
    with torch.no_grad():
        out_lite = model_lite(x)
    print(f"Lite output shape: {out_lite.shape}")
