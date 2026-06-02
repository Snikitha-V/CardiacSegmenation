# src/model_eff_csfga.py
# Hybrid EfficientNet + CSFGA Model
# Combines EfficientNet-V2-M encoder with Cross-Structure Frequency-Guided Attention

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import os


class EffEncoder(nn.Module):
    """EfficientNet-V2-M encoder -> features [24, 48, 80, 176, 512]"""
    def __init__(self, pretrained=True):
        super().__init__()
        self.stem = nn.Conv2d(1, 3, 1, bias=False)
        
        try:
            self.net = timm.create_model('tf_efficientnetv2_m', pretrained=pretrained, features_only=True)
            if pretrained:
                print('Loaded tf_efficientnetv2_m with pretrained weights')
            else:
                print('Loaded tf_efficientnetv2_m with RANDOM initialization (no pretrained weights)')
        except:
            weight_path = os.path.join(os.path.dirname(__file__), '..', 'weights', 'efficientnetv2_m.pth')
            self.net = timm.create_model('tf_efficientnetv2_m', pretrained=False, features_only=True)
            if os.path.isfile(weight_path):
                state = torch.load(weight_path, map_location='cpu')
                self.net.load_state_dict(state, strict=False)
                print('Loaded local weights from', weight_path)
            else:
                print('No local weights – training with random initialization')

        self.chans = [24, 48, 80, 176, 512]

    def forward(self, x):
        x = self.stem(x)
        feats = self.net(x)
        return feats


class FrequencyEdgeEnhancer(nn.Module):
    """
    FFT-based edge enhancement for low-contrast structures.
    Learns a radial high-pass filter in frequency domain.
    """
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
    """Cross-structure gating using LV features as reference"""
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


class CSFGABlock(nn.Module):
    """
    Cross-Structure Frequency-Guided Attention Block.
    Combines FFT-based edge enhancement with cross-structure gating.
    """
    def __init__(self, lv_channels, target_channels, residual_scale=0.01):
        super().__init__()
        self.residual_scale = residual_scale
        
        self.freq_enhancer = FrequencyEdgeEnhancer(target_channels)
        self.cross_gate = CrossStructureGate(lv_channels, target_channels)
        
        self.refine = nn.Sequential(
            nn.Conv2d(target_channels, target_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(target_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(target_channels, target_channels, 1, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, lv_skip, target_skip):
        # Store original for residual
        identity = target_skip
        
        # FFT-based edge enhancement
        edge_enhanced = self.freq_enhancer(target_skip)
        
        # Cross-structure gating
        gated = self.cross_gate(lv_skip, edge_enhanced)
        
        # Final attention refinement
        attention = self.refine(gated)
        
        # Apply attention to original skip
        refined_skip = target_skip * attention
        
        # Residual connection with init-scaling (Day 1 improvement)
        output = identity + self.residual_scale * refined_skip
        
        return output


class AttentionGate(nn.Module):
    """Standard attention gate"""
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.Wg = nn.Sequential(nn.Conv2d(F_g, F_int, 1), nn.BatchNorm2d(F_int))
        self.Wx = nn.Sequential(nn.Conv2d(F_l, F_int, 1), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        wg = self.Wg(g)
        wx = self.Wx(x)
        psi_in = torch.relu(wg + wx)
        return x * self.psi(psi_in)


class UpBlock(nn.Module):
    """Decoder block with attention gate"""
    def __init__(self, in_ch, skip_ch, out_ch, drop=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.att = AttentionGate(F_g=in_ch // 2, F_l=skip_ch, F_int=in_ch // 4)
        
        layers = [
            nn.Conv2d(in_ch // 2 + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        ]
        if drop > 0:
            layers.append(nn.Dropout2d(drop))
        layers.extend([
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        skip = self.att(g=x, x=skip)
        return self.conv(torch.cat([x, skip], dim=1))


class EffCSFGAUNet(nn.Module):
    """
    EfficientNet + CSFGA Hybrid U-Net
    
    Combines the powerful EfficientNet-V2-M encoder with CSFGA blocks
    for improved RV and MYO segmentation.
    
    Architecture:
    - EfficientNet-V2-M encoder (pretrained or scratch)
    - CSFGA blocks at skip connections (uses LV as reference)
    - Attention-gated decoder
    """
    def __init__(self, n_classes=4, base=64, dropout=0.1, pretrained=True, use_csfga=True):
        super().__init__()
        self.use_csfga = use_csfga
        
        # EfficientNet encoder
        self.encoder = EffEncoder(pretrained=pretrained)
        ch = self.encoder.chans  # [24, 48, 80, 176, 512]
        
        # Channel reduction to base scale
        self.c1 = nn.Conv2d(ch[0], base, 1)          # 24 -> 64
        self.c2 = nn.Conv2d(ch[1], base * 2, 1)      # 48 -> 128
        self.c3 = nn.Conv2d(ch[2], base * 4, 1)      # 80 -> 256
        self.c4 = nn.Conv2d(ch[3], base * 8, 1)      # 176 -> 512
        self.c5 = nn.Conv2d(ch[4], base * 16, 1)     # 512 -> 1024
        
        # CSFGA blocks for skip connections
        # Use deepest skip (s4) as LV reference for enhancing shallower skips
        if use_csfga:
            # CSFGA blocks: LV channel -> target channel
            self.csfga_s3 = CSFGABlock(base * 8, base * 4, residual_scale=0.01)   # s4 guides s3
            self.csfga_s2 = CSFGABlock(base * 4, base * 2, residual_scale=0.01)   # s3 guides s2
            self.csfga_s1 = CSFGABlock(base * 2, base, residual_scale=0.01)       # s2 guides s1
        
        # Decoder with attention gates
        self.u5 = UpBlock(base * 16, base * 8, base * 8, drop=dropout)
        self.u4 = UpBlock(base * 8, base * 4, base * 4, drop=dropout)
        self.u3 = UpBlock(base * 4, base * 2, base * 2, drop=dropout)
        self.u2 = UpBlock(base * 2, base, base, drop=dropout)
        self.u1 = UpBlock(base, base, base, drop=dropout)
        
        # Final classification head
        self.head = nn.Conv2d(base, n_classes, 1)

    def forward(self, x):
        input_size = x.shape[2:]
        
        # Encoder
        feats = self.encoder(x)
        s1 = self.c1(feats[0])    # 64
        s2 = self.c2(feats[1])    # 128
        s3 = self.c3(feats[2])    # 256
        s4 = self.c4(feats[3])    # 512
        b  = self.c5(feats[4])    # 1024 (bottleneck)
        
        # Apply CSFGA blocks to skip connections
        if self.use_csfga:
            # Use deeper features to guide shallower ones
            s3 = self.csfga_s3(s4, s3)  # s4 (LV ref) guides s3
            s2 = self.csfga_s2(s3, s2)  # s3 guides s2
            s1 = self.csfga_s1(s2, s1)  # s2 guides s1
        
        # Decoder
        d5 = self.u5(b, s4)
        d4 = self.u4(d5, s3)
        d3 = self.u3(d4, s2)
        d2 = self.u2(d3, s1)
        d1 = self.u1(d2, s1)
        
        # Output
        logits = self.head(d1)
        if logits.shape[2:] != input_size:
            logits = F.interpolate(logits, size=input_size, mode='bilinear', align_corners=False)
        
        return logits


if __name__ == "__main__":
    # Test the model
    print("Testing EffCSFGAUNet...")
    
    # Test pretrained version
    print("\n1. Pretrained version:")
    model_pretrained = EffCSFGAUNet(n_classes=4, pretrained=True, use_csfga=True)
    total_params = sum(p.numel() for p in model_pretrained.parameters())
    print(f"   Total parameters: {total_params:,}")
    
    # Test scratch version
    print("\n2. Scratch version:")
    model_scratch = EffCSFGAUNet(n_classes=4, pretrained=False, use_csfga=True)
    total_params = sum(p.numel() for p in model_scratch.parameters())
    print(f"   Total parameters: {total_params:,}")
    
    # Test forward pass
    x = torch.randn(2, 1, 256, 256)
    with torch.no_grad():
        out = model_scratch(x)
    print(f"\n   Input shape: {x.shape}")
    print(f"   Output shape: {out.shape}")
