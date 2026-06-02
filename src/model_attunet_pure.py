# src/model_attunet_pure.py
# Pure Attention U-Net (NO EfficientNet encoder)
# Standard U-Net architecture with attention gates

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Double convolution block"""
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers.extend([
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ])
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.conv(x)


class AttentionGate(nn.Module):
    """Attention gate for skip connections"""
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        # g: gating signal from decoder
        # x: skip connection from encoder
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class DownBlock(nn.Module):
    """Encoder block: conv + maxpool"""
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch, dropout)
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x):
        c = self.conv(x)
        p = self.pool(c)
        return c, p


class UpBlock(nn.Module):
    """Decoder block with attention gate"""
    def __init__(self, in_ch, skip_ch, out_ch, dropout=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.attention = AttentionGate(F_g=in_ch // 2, F_l=skip_ch, F_int=skip_ch // 2)
        self.conv = ConvBlock(in_ch // 2 + skip_ch, out_ch, dropout)
    
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        skip = self.attention(g=x, x=skip)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class AttentionUNet(nn.Module):
    """Pure Attention U-Net (no pretrained encoder)"""
    def __init__(self, in_channels=1, n_classes=4, base=64, dropout=0.1):
        super().__init__()
        
        # Encoder
        self.enc1 = DownBlock(in_channels, base, dropout)        # 64
        self.enc2 = DownBlock(base, base * 2, dropout)           # 128
        self.enc3 = DownBlock(base * 2, base * 4, dropout)       # 256
        self.enc4 = DownBlock(base * 4, base * 8, dropout)       # 512
        
        # Bottleneck
        self.bottleneck = ConvBlock(base * 8, base * 16, dropout)  # 1024
        
        # Decoder with attention
        self.dec4 = UpBlock(base * 16, base * 8, base * 8, dropout)
        self.dec3 = UpBlock(base * 8, base * 4, base * 4, dropout)
        self.dec2 = UpBlock(base * 4, base * 2, base * 2, dropout)
        self.dec1 = UpBlock(base * 2, base, base, dropout)
        
        # Output
        self.head = nn.Conv2d(base, n_classes, 1)
    
    def forward(self, x):
        # Encoder
        s1, p1 = self.enc1(x)   # 64
        s2, p2 = self.enc2(p1)  # 128
        s3, p3 = self.enc3(p2)  # 256
        s4, p4 = self.enc4(p3)  # 512
        
        # Bottleneck
        b = self.bottleneck(p4)  # 1024
        
        # Decoder
        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        
        # Output
        logits = self.head(d1)
        
        if logits.shape[2:] != x.shape[2:]:
            logits = F.interpolate(logits, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        return logits


if __name__ == '__main__':
    # Quick test
    model = AttentionUNet(in_channels=1, n_classes=4, base=64)
    x = torch.randn(1, 1, 256, 256)
    y = model(x)
    print(f'Input: {x.shape} -> Output: {y.shape}')
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total params: {total_params:,}')
    print(f'Trainable params: {trainable_params:,}')
