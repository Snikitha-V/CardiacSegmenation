# src/model_csfga_day1.py
# Day 1: CSFGA with Residual + Shut-off path
# Change: return x_skip + 0.01 * out (identity at init so LV can't drop)

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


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


class FrequencyEdgeEnhancer(nn.Module):
    """FFT-based edge enhancement for low-contrast structures."""
    def __init__(self, channels, kernel_size=5):
        super().__init__()
        self.channels = channels
        self.filter_scales = nn.Parameter(torch.ones(3, 1, 1, 1) * 0.3)
        self.filter_strengths = nn.Parameter(torch.ones(3, 1, 1, 1))
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
    
    def _create_radial_mask(self, h, w, scale, device):
        y = torch.arange(h, device=device, dtype=torch.float32).view(-1, 1) - h / 2
        x = torch.arange(w, device=device, dtype=torch.float32).view(1, -1) - w / 2
        r = torch.sqrt(x**2 + y**2)
        r_max = torch.sqrt(torch.tensor(h**2 + w**2, dtype=torch.float32, device=device) / 4)
        r_norm = r / (r_max + 1e-8)
        high_pass = torch.tanh(scale * (r_norm - 0.3))
        high_pass = (high_pass + 1) / 2
        return high_pass
    
    def forward(self, x):
        B, C, H, W = x.shape
        device = x.device
        x_fft = torch.fft.rfft2(x)
        x_mag = torch.abs(x_fft)
        x_phase = torch.angle(x_fft)
        fft_h, fft_w = x_fft.shape[-2], x_fft.shape[-1]
        edge_enhanced = torch.zeros_like(x_mag)
        
        for i in range(3):
            mask = self._create_radial_mask(fft_h, fft_w, self.filter_scales[i], device)
            mask = mask.view(1, 1, fft_h, fft_w)
            filtered = x_mag * mask * self.filter_strengths[i]
            edge_enhanced = edge_enhanced + filtered / 3.0
        
        x_mag_enhanced = x_mag + edge_enhanced * 0.5
        x_fft_enhanced = x_mag_enhanced * torch.exp(1j * x_phase)
        edge_map = torch.fft.irfft2(x_fft_enhanced, s=(H, W))
        combined = torch.cat([x, edge_map], dim=1)
        refined = self.refine(combined)
        return refined


class CrossStructureGate(nn.Module):
    """Cross-structure gating: Use LV features to gate RV/MYO."""
    def __init__(self, lv_channels, target_channels):
        super().__init__()
        self.lv_proj = nn.Sequential(
            nn.Conv2d(lv_channels, target_channels, 1, bias=False),
            nn.BatchNorm2d(target_channels)
        )
        self.gate = nn.Sequential(
            nn.Conv2d(target_channels, target_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(target_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(target_channels, 1, 1, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, lv_features, target_features):
        if lv_features.shape[2:] != target_features.shape[2:]:
            lv_features = F.interpolate(lv_features, size=target_features.shape[2:],
                                       mode='bilinear', align_corners=False)
        lv_proj = self.lv_proj(lv_features)
        gate = self.gate(lv_proj)
        gated = target_features * gate
        return gated


class CSFGABlockDay1(nn.Module):
    """
    DAY 1 MODIFICATION: Residual + Shut-off path
    
    Key change: return x_skip + init_scale * out
    
    This makes the module act as IDENTITY at initialization,
    preventing LV from dropping while allowing RV/MYO to improve.
    """
    def __init__(self, lv_channels, target_channels, name="RV", init_scale=0.01):
        super().__init__()
        self.name = name
        self.init_scale = init_scale  # Start small, let network learn to increase
        
        # FFT-based edge enhancement (high_pass equivalent)
        self.freq_enhancer = FrequencyEdgeEnhancer(target_channels)
        
        # Cross-structure gating from LV (freq_gate equivalent)
        self.cross_gate = CrossStructureGate(lv_channels, target_channels)
        
        # Final refinement to generate attention
        self.refine = nn.Sequential(
            nn.Conv2d(target_channels, target_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(target_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(target_channels, target_channels, 1, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, lv_skip, target_skip):
        """
        DAY 1: Residual + shut-off path
        
        Old: refined_skip = target_skip * attention
        New: return target_skip + init_scale * (attention_enhanced - target_skip)
             which simplifies to: target_skip + init_scale * out
        """
        # Step 1: FFT-based edge enhancement (high_pass)
        edge_enhanced = self.freq_enhancer(target_skip)
        
        # Step 2: Cross-structure gating (freq_gate)
        gated = self.cross_gate(lv_skip, edge_enhanced)
        
        # Step 3: Final attention refinement
        attention = self.refine(gated)
        
        # The "out" is what the CSFGA module produces
        out = target_skip * attention
        
        # DAY 1 KEY CHANGE: Residual + init-scaled
        # At init, this returns ~target_skip (identity)
        # As training progresses, the network can learn to use CSFGA
        return target_skip + self.init_scale * (out - target_skip)


class AttentionGate(nn.Module):
    """Standard attention gate for skip connections"""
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
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch, dropout)
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x):
        c = self.conv(x)
        p = self.pool(c)
        return c, p


class UpBlock(nn.Module):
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


class CSFGAUNetDay1(nn.Module):
    """
    DAY 1: CSFGA U-Net with Residual + Shut-off path
    
    Modification: CSFGA blocks now use residual connection with init_scale
    Goal: Make module ~identity at init so LV can't drop
    
    If loss explodes with init_scale=0.01, lower to 0.001
    """
    def __init__(self, in_channels=1, n_classes=4, base=64, dropout=0.1, init_scale=0.01):
        super().__init__()
        self.init_scale = init_scale
        
        # Encoder
        self.enc1 = DownBlock(in_channels, base, dropout)
        self.enc2 = DownBlock(base, base * 2, dropout)
        self.enc3 = DownBlock(base * 2, base * 4, dropout)
        self.enc4 = DownBlock(base * 4, base * 8, dropout)
        
        # Bottleneck
        self.bottleneck = ConvBlock(base * 8, base * 16, dropout)
        
        # DAY 1: CSFGA blocks with residual + init_scale
        self.csfga_rv = CSFGABlockDay1(base * 8, base * 8, name="RV", init_scale=init_scale)
        self.csfga_myo = CSFGABlockDay1(base * 8, base * 8, name="MYO", init_scale=init_scale)
        
        # Decoder
        self.dec4 = UpBlock(base * 16, base * 8, base * 8, dropout)
        self.dec3 = UpBlock(base * 8, base * 4, base * 4, dropout)
        self.dec2 = UpBlock(base * 4, base * 2, base * 2, dropout)
        self.dec1 = UpBlock(base * 2, base, base, dropout)
        
        # Output
        self.head = nn.Conv2d(base, n_classes, 1)
    
    def forward(self, x):
        # Encoder
        s1, p1 = self.enc1(x)
        s2, p2 = self.enc2(p1)
        s3, p3 = self.enc3(p2)
        s4, p4 = self.enc4(p3)
        
        # Bottleneck
        b = self.bottleneck(p4)
        
        # DAY 1: Apply CSFGA with residual + shut-off
        s4_enhanced_rv = self.csfga_rv(s4, s4)
        s4_enhanced_myo = self.csfga_myo(s4, s4)
        
        # Blend enhanced features
        s4 = 0.5 * s4 + 0.25 * s4_enhanced_rv + 0.25 * s4_enhanced_myo
        
        # Decoder
        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        
        logits = self.head(d1)
        
        if logits.shape[2:] != x.shape[2:]:
            logits = F.interpolate(logits, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        return logits


if __name__ == '__main__':
    print("=" * 60)
    print("DAY 1: CSFGA U-Net with Residual + Shut-off Path")
    print("=" * 60)
    
    model = CSFGAUNetDay1(in_channels=1, n_classes=4, base=64, init_scale=0.01)
    x = torch.randn(2, 1, 256, 256)
    y = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Init scale: {model.init_scale}")
    
    params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {params:,}")
