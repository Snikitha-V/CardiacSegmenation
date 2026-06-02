"""
EfficientNet + Attention U-Net Combined Model
Combines pretrained EfficientNetV2-M encoder with Attention U-Net decoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class AttentionBlock(nn.Module):
    """Attention Gate for skip connections"""
    
    def __init__(self, g_channels, x_channels, inter_channels):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(g_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(x_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        # g: gating signal from decoder (lower resolution)
        # x: skip connection from encoder (higher resolution)
        
        # Resize g to match x if needed
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        
        return x * psi


class DecoderBlock(nn.Module):
    """Decoder block with attention and residual connection"""
    
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        
        self.attention = AttentionBlock(
            g_channels=in_channels,
            x_channels=skip_channels,
            inter_channels=skip_channels // 2
        )
        
        self.upsample = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        
        self.conv1 = nn.Conv2d(in_channels // 2 + skip_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.relu = nn.ReLU(inplace=True)
        
        # Residual connection
        self.residual = nn.Conv2d(in_channels // 2 + skip_channels, out_channels, kernel_size=1, bias=False)
    
    def forward(self, x, skip):
        # Apply attention to skip connection
        skip = self.attention(x, skip)
        
        # Upsample
        x = self.upsample(x)
        
        # Resize if needed
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        
        # Concatenate
        x = torch.cat([x, skip], dim=1)
        
        # Convolutions with residual
        residual = self.residual(x)
        
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = self.relu(x + residual)
        
        return x


class EfficientAttentionUNet(nn.Module):
    """
    EfficientNetV2-M encoder with Attention U-Net decoder
    Combines the power of pretrained features with attention mechanisms
    """
    
    def __init__(self, num_classes=4, pretrained=True, in_channels=3):
        super().__init__()
        
        # Stem to convert input to 3 channels if needed
        if in_channels != 3:
            self.stem = nn.Conv2d(in_channels, 3, 1, bias=False)
        else:
            self.stem = nn.Identity()
        
        # Load EfficientNetV2-M (pretrained or from scratch)
        self.encoder = timm.create_model(
            'tf_efficientnetv2_m',
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4)  # Multi-scale features
        )
        
        if pretrained:
            print('Loaded tf_efficientnetv2_m with pretrained weights')
        else:
            print('Loaded tf_efficientnetv2_m with RANDOM initialization (no pretrained weights)')
        
        # Get feature channel sizes
        # EfficientNetV2-M: [48, 80, 176, 512] at indices [1, 2, 3, 4]
        encoder_channels = [48, 80, 176, 512]
        
        # Decoder with attention
        self.decoder4 = DecoderBlock(512, 176, 256)
        self.decoder3 = DecoderBlock(256, 80, 128)
        self.decoder2 = DecoderBlock(128, 48, 64)
        
        # Final upsampling and classification
        self.final_upsample = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        self.classifier = nn.Conv2d(32, num_classes, kernel_size=1)
        
        # Initialize decoder weights
        self._init_decoder_weights()
    
    def _init_decoder_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                if not hasattr(m, '_initialized'):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    m._initialized = True
            elif isinstance(m, nn.BatchNorm2d):
                if not hasattr(m, '_initialized'):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
                    m._initialized = True
    
    def forward(self, x):
        # Store input size
        input_size = x.shape[2:]
        
        # Convert to 3 channels if needed
        x = self.stem(x)
        
        # Encoder
        features = self.encoder(x)
        e1, e2, e3, e4 = features  # 48, 80, 176, 512 channels
        
        # Decoder with attention
        d4 = self.decoder4(e4, e3)
        d3 = self.decoder3(d4, e2)
        d2 = self.decoder2(d3, e1)
        
        # Final upsampling
        out = self.final_upsample(d2)
        
        # Resize to match input
        if out.shape[2:] != input_size:
            out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=False)
        
        # Classification
        out = self.classifier(out)
        
        return out


if __name__ == "__main__":
    # Test the model
    model = EfficientAttentionUNet(num_classes=4, pretrained=True)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
