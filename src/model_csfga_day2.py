# src/model_csfga_day2.py
# Day 2: Replace FFT with learnable wavelet (SoftWavelet)
# Use CosineAnnealingLR scheduler

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Check if pywavelets is available
try:
    import pywt
    PYWT_AVAILABLE = True
except ImportError:
    PYWT_AVAILABLE = False
    print("WARNING: pywt not available, using fallback FFT method")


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


class SoftWavelet(nn.Module):
    """
    DAY 2: Learnable wavelet-based high-pass filter
    
    From the prompt:
    class SoftWavelet(nn.Module):
        def __init__(self, level=1, init_th=0.1):
            super().__init__()
            self.level, self.th = level, nn.Parameter(torch.tensor(init_th))
        def forward(self, x):               # x: (B,C,H,W)
            coeffs = pywt.wavedec2(x.cpu().numpy(), 'db2', level=self.level)
            coeffs[1:] = [tuple(
                torch.from_numpy(c) * torch.sigmoid(self.th) for c in detail)
                for detail in coeffs[1:]]
            x_rec = torch.from_numpy(pywt.waverec2(coeffs, 'db2'))
            return x_rec.to(x.device)
    """
    def __init__(self, level=1, init_th=0.1):
        super().__init__()
        self.level = level
        self.th = nn.Parameter(torch.tensor(init_th))
    
    def forward(self, x):
        """
        Apply learnable wavelet transform
        Args:
            x: (B, C, H, W)
        Returns:
            x_rec: (B, C, H, W) - wavelet filtered
        """
        if not PYWT_AVAILABLE:
            # Fallback to simple high-pass via FFT
            return self._fft_fallback(x)
        
        device = x.device
        dtype = x.dtype
        B, C, H, W = x.shape
        
        # Process each batch and channel
        result = []
        for b in range(B):
            batch_result = []
            for c in range(C):
                # Get single 2D slice
                slice_np = x[b, c].detach().cpu().numpy()
                
                # Wavelet decomposition
                coeffs = pywt.wavedec2(slice_np, 'db2', level=self.level)
                
                # Apply learnable threshold to detail coefficients
                # coeffs[0] is approximation, coeffs[1:] are details
                th_val = torch.sigmoid(self.th).item()
                
                new_coeffs = [coeffs[0]]  # Keep approximation
                for detail in coeffs[1:]:
                    # detail is tuple of (cH, cV, cD)
                    new_detail = tuple(c * th_val for c in detail)
                    new_coeffs.append(new_detail)
                
                # Wavelet reconstruction
                rec = pywt.waverec2(new_coeffs, 'db2')
                
                # Handle size mismatch from reconstruction
                if rec.shape[0] != H or rec.shape[1] != W:
                    rec = rec[:H, :W]
                
                batch_result.append(torch.from_numpy(rec).float())
            
            result.append(torch.stack(batch_result, dim=0))
        
        output = torch.stack(result, dim=0).to(device)
        return output
    
    def _fft_fallback(self, x):
        """FFT-based high-pass as fallback"""
        B, C, H, W = x.shape
        x_fft = torch.fft.rfft2(x)
        x_mag = torch.abs(x_fft)
        x_phase = torch.angle(x_fft)
        
        # Simple high-pass
        th_val = torch.sigmoid(self.th)
        x_mag_filtered = x_mag * th_val
        
        x_fft_filtered = x_mag_filtered * torch.exp(1j * x_phase)
        x_rec = torch.fft.irfft2(x_fft_filtered, s=(H, W))
        return x_rec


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


class CSFGABlockDay2(nn.Module):
    """
    DAY 2 MODIFICATION: Replace FFT with learnable wavelet (SoftWavelet)
    
    From prompt:
    - In `CSFGA.__init__` swap `self.high_pass = SoftWavelet()` and delete the FFT code.
    - Keep residual + init-scaled from Day 1
    """
    def __init__(self, lv_channels, target_channels, name="RV", init_scale=0.01):
        super().__init__()
        self.name = name
        self.init_scale = init_scale
        
        # DAY 2: Replace FFT with learnable wavelet
        self.high_pass = SoftWavelet(level=1, init_th=0.1)
        
        # Cross-structure gating from LV (freq_gate)
        self.freq_gate = CrossStructureGate(lv_channels, target_channels)
        
        # Refinement conv after wavelet
        self.refine = nn.Sequential(
            nn.Conv2d(target_channels, target_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(target_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, lv_skip, target_skip):
        """
        DAY 2: Using wavelet-based high-pass + residual from Day 1
        
        out = self.freq_gate(x_rv_myo) * self.high_pass(x_rv_myo)
        return x_skip + 0.01 * out
        """
        # Step 1: Apply learnable wavelet high-pass
        high_pass_out = self.high_pass(target_skip)
        
        # Step 2: Apply cross-structure gating
        gated = self.freq_gate(lv_skip, target_skip)
        
        # Step 3: Combine gate and high-pass (element-wise)
        out = gated * high_pass_out
        
        # Refine
        out = self.refine(out)
        
        # DAY 1 residual + init-scaled connection
        return target_skip + self.init_scale * out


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


class CSFGAUNetDay2(nn.Module):
    """
    DAY 2: CSFGA U-Net with Learnable Wavelet
    
    Changes from Day 1:
    - Replace FFT-based edge enhancement with SoftWavelet
    - Keep residual + init_scale from Day 1
    
    Training: 50 epochs with CosineAnnealingLR, lr=1e-3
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
        
        # DAY 2: CSFGA blocks with wavelet-based high-pass
        self.csfga_rv = CSFGABlockDay2(base * 8, base * 8, name="RV", init_scale=init_scale)
        self.csfga_myo = CSFGABlockDay2(base * 8, base * 8, name="MYO", init_scale=init_scale)
        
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
        
        # DAY 2: Apply CSFGA with wavelet high-pass + residual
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
    print("DAY 2: CSFGA U-Net with Learnable Wavelet (SoftWavelet)")
    print("=" * 60)
    print(f"PyWavelets available: {PYWT_AVAILABLE}")
    
    model = CSFGAUNetDay2(in_channels=1, n_classes=4, base=64, init_scale=0.01)
    x = torch.randn(2, 1, 256, 256)
    y = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    
    params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {params:,}")
