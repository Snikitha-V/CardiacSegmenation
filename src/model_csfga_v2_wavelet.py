# src/model_csfga_v2_wavelet.py
# Day 1-2: CSFGA with Learnable Wavelet (replaces FFT)
# Changes: SoftWavelet module instead of FFT high-pass filter

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pywt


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
    Learnable wavelet-based edge enhancement.
    Replaces FFT with DWT for better edge localization.
    """
    def __init__(self, channels, level=1, init_th=0.1, wavelet='db2'):
        super().__init__()
        self.level = level
        self.wavelet = wavelet
        self.channels = channels
        
        # Learnable threshold for detail coefficients (soft thresholding)
        self.th = nn.Parameter(torch.tensor(init_th))
        
        # Learnable scale for edge enhancement
        self.edge_scale = nn.Parameter(torch.tensor(0.5))
        
        # Refinement conv
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        Apply wavelet-based edge enhancement.
        Uses soft thresholding on detail coefficients.
        """
        B, C, H, W = x.shape
        device = x.device
        dtype = x.dtype
        
        # Process each sample and channel
        edge_maps = []
        
        for b in range(B):
            channels_edge = []
            for c in range(C):
                # Get single channel
                img = x[b, c].detach().cpu().numpy()
                
                # DWT decomposition
                coeffs = pywt.wavedec2(img, self.wavelet, level=self.level)
                
                # Soft threshold on detail coefficients
                th_val = torch.sigmoid(self.th).item()
                
                # Zero out approximation (low frequency) to get edges
                coeffs_edge = [np.zeros_like(coeffs[0])]  # Zero approximation
                
                # Keep detail coefficients (edges)
                for detail in coeffs[1:]:
                    # detail is tuple of (cH, cV, cD)
                    coeffs_edge.append(tuple(
                        np.sign(c) * np.maximum(np.abs(c) - th_val * np.std(c), 0)
                        for c in detail
                    ))
                
                # Reconstruct edge map
                edge = pywt.waverec2(coeffs_edge, self.wavelet)
                
                # Handle size mismatch
                if edge.shape[0] != H or edge.shape[1] != W:
                    edge = edge[:H, :W]
                
                channels_edge.append(edge)
            
            edge_maps.append(np.stack(channels_edge, axis=0))
        
        # Convert back to tensor
        edge_tensor = torch.from_numpy(np.stack(edge_maps, axis=0)).to(device=device, dtype=dtype)
        
        # Scale edge map
        edge_scaled = edge_tensor * self.edge_scale
        
        # Combine original + edge enhanced
        combined = torch.cat([x, x + edge_scaled], dim=1)
        refined = self.refine(combined)
        
        return refined


class SoftWaveletFast(nn.Module):
    """
    Fast approximation of wavelet edge enhancement using learnable conv filters.
    More GPU-friendly than actual DWT.
    """
    def __init__(self, channels, init_scale=0.5):
        super().__init__()
        self.channels = channels
        
        # Learnable Laplacian-like edge detector (approximates wavelet high-pass)
        self.edge_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        
        # Initialize with Laplacian kernel
        laplacian = torch.tensor([
            [0, -1, 0],
            [-1, 4, -1],
            [0, -1, 0]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        laplacian = laplacian.repeat(channels, 1, 1, 1)
        self.edge_conv.weight.data = laplacian
        
        # Learnable threshold and scale
        self.th = nn.Parameter(torch.tensor(0.1))
        self.scale = nn.Parameter(torch.tensor(init_scale))
        
        # Refinement
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Compute edges using learnable filter
        edges = self.edge_conv(x)
        
        # Soft threshold
        th_val = torch.sigmoid(self.th) * 0.5
        edges = torch.sign(edges) * F.relu(torch.abs(edges) - th_val)
        
        # Scale and combine
        edge_enhanced = x + self.scale * edges
        
        # Refinement
        combined = torch.cat([x, edge_enhanced], dim=1)
        return self.refine(combined)


class CrossStructureGate(nn.Module):
    """Cross-structure gating using LV features."""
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
        return target_features * gate


class CSFGABlockWavelet(nn.Module):
    """
    CSFGA Block with Learnable Wavelet (Day 2 modification)
    Replaces FFT with wavelet-based edge enhancement
    """
    def __init__(self, lv_channels, target_channels, name="RV", init_scale=0.01, use_fast=True):
        super().__init__()
        self.name = name
        self.init_scale = init_scale
        
        # Wavelet-based edge enhancement (fast version for GPU)
        if use_fast:
            self.edge_enhancer = SoftWaveletFast(target_channels, init_scale=0.5)
        else:
            self.edge_enhancer = SoftWavelet(target_channels, level=1, init_th=0.1)
        
        # Cross-structure gating
        self.cross_gate = CrossStructureGate(lv_channels, target_channels)
        
        # Final refinement
        self.refine = nn.Sequential(
            nn.Conv2d(target_channels, target_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(target_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(target_channels, target_channels, 1, bias=False),
            nn.Sigmoid()
        )
        
        # Learnable residual scale
        self.scale = nn.Parameter(torch.tensor(init_scale))
    
    def forward(self, lv_skip, target_skip):
        # Wavelet edge enhancement
        edge_enhanced = self.edge_enhancer(target_skip)
        
        # Cross-structure gating
        gated = self.cross_gate(lv_skip, edge_enhanced)
        
        # Attention refinement
        attention = self.refine(gated)
        
        # Residual connection
        enhancement = target_skip * attention
        out = target_skip + self.scale * (enhancement - target_skip)
        
        return out


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1, bias=False), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1, bias=False), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g, x):
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        g1, x1 = self.W_g(g), self.W_x(x)
        psi = self.relu(g1 + x1)
        return x * self.psi(psi)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch, dropout)
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x):
        c = self.conv(x)
        return c, self.pool(c)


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
        return self.conv(torch.cat([x, skip], dim=1))


class CSFGAUNetV2Wavelet(nn.Module):
    """
    CSFGA U-Net V2: With Learnable Wavelet Edge Enhancement
    Day 1-2 modification: replaces FFT with wavelet transforms
    """
    def __init__(self, in_channels=1, n_classes=4, base=64, dropout=0.1, 
                 use_csfga=True, init_scale=0.01, use_fast_wavelet=True):
        super().__init__()
        self.use_csfga = use_csfga
        
        # Encoder
        self.enc1 = DownBlock(in_channels, base, dropout)
        self.enc2 = DownBlock(base, base * 2, dropout)
        self.enc3 = DownBlock(base * 2, base * 4, dropout)
        self.enc4 = DownBlock(base * 4, base * 8, dropout)
        
        # Bottleneck
        self.bottleneck = ConvBlock(base * 8, base * 16, dropout)
        
        # CSFGA blocks with Wavelet
        if use_csfga:
            self.csfga_rv = CSFGABlockWavelet(base * 8, base * 8, name="RV", 
                                              init_scale=init_scale, use_fast=use_fast_wavelet)
            self.csfga_myo = CSFGABlockWavelet(base * 8, base * 8, name="MYO", 
                                                init_scale=init_scale, use_fast=use_fast_wavelet)
        
        # Decoder
        self.dec4 = UpBlock(base * 16, base * 8, base * 8, dropout)
        self.dec3 = UpBlock(base * 8, base * 4, base * 4, dropout)
        self.dec2 = UpBlock(base * 4, base * 2, base * 2, dropout)
        self.dec1 = UpBlock(base * 2, base, base, dropout)
        
        # Output
        self.head = nn.Conv2d(base, n_classes, 1)
    
    def forward(self, x):
        s1, p1 = self.enc1(x)
        s2, p2 = self.enc2(p1)
        s3, p3 = self.enc3(p2)
        s4, p4 = self.enc4(p3)
        
        b = self.bottleneck(p4)
        
        if self.use_csfga:
            s4_rv = self.csfga_rv(s4, s4)
            s4_myo = self.csfga_myo(s4, s4)
            s4 = 0.5 * s4 + 0.25 * s4_rv + 0.25 * s4_myo
        
        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        
        logits = self.head(d1)
        if logits.shape[2:] != x.shape[2:]:
            logits = F.interpolate(logits, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        return logits


if __name__ == "__main__":
    model = CSFGAUNetV2Wavelet(in_channels=1, n_classes=4, base=64)
    x = torch.randn(2, 1, 256, 256)
    out = model(x)
    print(f"Input: {x.shape}, Output: {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
