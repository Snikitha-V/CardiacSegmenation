"""
EfficientNet-V2-M FROZEN Encoder + CSFGA Attention Decoder
- Encoder: ImageNet pretrained, ALL weights frozen (not updated during training)
- Decoder: Attention-gated U-Net decoder + CSFGA blocks (trainable)
- CSFGA: Cross-Structure Frequency-Guided Attention for RV/MYO improvement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import timm


# =====================================================================
# Frozen EfficientNet-V2-M Encoder
# =====================================================================
class FrozenEffEncoder(nn.Module):
    """EfficientNet-V2-M with ALL backbone parameters frozen."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 3, 1, bias=False)  # 1ch MRI -> 3ch RGB

        try:
            self.net = timm.create_model(
                'tf_efficientnetv2_m', pretrained=True, features_only=True
            )
            print('[FrozenEncoder] Loaded tf_efficientnetv2_m with ImageNet weights')
        except Exception:
            weight_path = os.path.join(
                os.path.dirname(__file__), '..', 'weights', 'efficientnetv2_m.pth'
            )
            self.net = timm.create_model(
                'tf_efficientnetv2_m', pretrained=False, features_only=True
            )
            if os.path.isfile(weight_path):
                state = torch.load(weight_path, map_location='cpu')
                self.net.load_state_dict(state, strict=False)
                print(f'[FrozenEncoder] Loaded local weights from {weight_path}')
            else:
                raise RuntimeError('Frozen encoder needs pretrained weights!')

        # Freeze ALL backbone parameters
        for p in self.net.parameters():
            p.requires_grad = False
        self.net.eval()
        print('[FrozenEncoder] All backbone parameters FROZEN')

        self.chans = [24, 48, 80, 176, 512]

    def train(self, mode=True):
        """Keep backbone in eval mode so BN uses running stats."""
        super().train(mode)
        self.net.eval()
        return self

    def forward(self, x):
        x = self.stem(x)
        return self.net(x)


# =====================================================================
# CSFGA Components
# =====================================================================
class FrequencyEdgeEnhancer(nn.Module):
    """FFT-based learnable high-pass filter for edge enhancement."""

    def __init__(self, channels):
        super().__init__()
        self.filter_scales = nn.Parameter(torch.ones(3, 1, 1, 1) * 0.3)
        self.filter_strengths = nn.Parameter(torch.ones(3, 1, 1, 1))
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def _radial_mask(self, h, w, scale, device):
        y = torch.arange(h, device=device, dtype=torch.float32).view(-1, 1) - h / 2
        x = torch.arange(w, device=device, dtype=torch.float32).view(1, -1) - w / 2
        r = torch.sqrt(x ** 2 + y ** 2)
        r_max = torch.sqrt(torch.tensor(h ** 2 + w ** 2, dtype=torch.float32, device=device) / 4)
        r_norm = r / (r_max + 1e-8)
        hp = (torch.tanh(scale * (r_norm - 0.3)) + 1) / 2
        return hp

    def forward(self, x):
        B, C, H, W = x.shape
        x_fft = torch.fft.rfft2(x)
        x_mag = torch.abs(x_fft)
        x_phase = torch.angle(x_fft)
        fft_h, fft_w = x_fft.shape[-2], x_fft.shape[-1]

        edge = torch.zeros_like(x_mag)
        for i in range(3):
            mask = self._radial_mask(fft_h, fft_w, self.filter_scales[i], x.device)
            edge = edge + x_mag * mask.view(1, 1, fft_h, fft_w) * self.filter_strengths[i] / 3.0

        x_fft_e = (x_mag + edge * 0.5) * torch.exp(1j * x_phase)
        edge_map = torch.fft.irfft2(x_fft_e, s=(H, W))
        return self.refine(torch.cat([x, edge_map], dim=1))


class CrossStructureGate(nn.Module):
    """Use LV (reference) features to gate target (RV / MYO) features."""

    def __init__(self, lv_ch, tgt_ch):
        super().__init__()
        self.lv_proj = nn.Sequential(
            nn.Conv2d(lv_ch, tgt_ch, 1, bias=False), nn.BatchNorm2d(tgt_ch)
        )
        self.gate = nn.Sequential(
            nn.Conv2d(tgt_ch, tgt_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(tgt_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(tgt_ch, 1, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, lv, tgt):
        if lv.shape[2:] != tgt.shape[2:]:
            lv = F.interpolate(lv, size=tgt.shape[2:], mode='bilinear', align_corners=False)
        return tgt * self.gate(self.lv_proj(lv))


class CSFGABlock(nn.Module):
    """CSFGA = FreqEdge + CrossGate + Residual."""

    def __init__(self, lv_ch, tgt_ch, residual_scale=0.01):
        super().__init__()
        self.rs = residual_scale
        self.freq = FrequencyEdgeEnhancer(tgt_ch)
        self.cross = CrossStructureGate(lv_ch, tgt_ch)
        self.attn = nn.Sequential(
            nn.Conv2d(tgt_ch, tgt_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(tgt_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(tgt_ch, tgt_ch, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, lv_skip, tgt_skip):
        identity = tgt_skip
        edge = self.freq(tgt_skip)
        gated = self.cross(lv_skip, edge)
        att = self.attn(gated)
        return identity + self.rs * (tgt_skip * att)


# =====================================================================
# Decoder
# =====================================================================
class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.Wg = nn.Sequential(nn.Conv2d(F_g, F_int, 1), nn.BatchNorm2d(F_int))
        self.Wx = nn.Sequential(nn.Conv2d(F_l, F_int, 1), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        return x * self.psi(torch.relu(self.Wg(g) + self.Wx(x)))


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, drop=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.att = AttentionGate(in_ch // 2, skip_ch, in_ch // 4)
        layers = [
            nn.Conv2d(in_ch // 2 + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        ]
        if drop > 0:
            layers.append(nn.Dropout2d(drop))
        layers += [
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        skip = self.att(g=x, x=skip)
        return self.conv(torch.cat([x, skip], dim=1))


# =====================================================================
# Full Model
# =====================================================================
class EffFrozenCSFGAUNet(nn.Module):
    """
    EfficientNet-V2-M  (FROZEN ImageNet encoder)
    +  CSFGA blocks on skip connections
    +  Attention-gated U-Net decoder

    Only decoder, channel-reduction 1×1 convs, CSFGA blocks and head
    are trainable.
    """

    def __init__(self, n_classes=4, base=64, dropout=0.1):
        super().__init__()
        self.encoder = FrozenEffEncoder()
        ch = self.encoder.chans  # [24, 48, 80, 176, 512]

        # 1×1 channel reduction (trainable)
        self.c1 = nn.Conv2d(ch[0], base, 1)
        self.c2 = nn.Conv2d(ch[1], base * 2, 1)
        self.c3 = nn.Conv2d(ch[2], base * 4, 1)
        self.c4 = nn.Conv2d(ch[3], base * 8, 1)
        self.c5 = nn.Conv2d(ch[4], base * 16, 1)

        # CSFGA blocks (trainable) — deeper guides shallower
        self.csfga_s3 = CSFGABlock(base * 8, base * 4, residual_scale=0.01)
        self.csfga_s2 = CSFGABlock(base * 4, base * 2, residual_scale=0.01)
        self.csfga_s1 = CSFGABlock(base * 2, base, residual_scale=0.01)

        # Decoder (trainable)
        self.u5 = DecoderBlock(base * 16, base * 8, base * 8, drop=dropout)
        self.u4 = DecoderBlock(base * 8, base * 4, base * 4, drop=dropout)
        self.u3 = DecoderBlock(base * 4, base * 2, base * 2, drop=dropout)
        self.u2 = DecoderBlock(base * 2, base, base, drop=dropout)
        self.u1 = DecoderBlock(base, base, base, drop=dropout)
        self.head = nn.Conv2d(base, n_classes, 1)

    def forward(self, x):
        sz = x.shape[2:]

        feats = self.encoder(x)
        s1 = self.c1(feats[0])
        s2 = self.c2(feats[1])
        s3 = self.c3(feats[2])
        s4 = self.c4(feats[3])
        b = self.c5(feats[4])

        # CSFGA: deeper → shallower cross-guidance
        s3 = self.csfga_s3(s4, s3)
        s2 = self.csfga_s2(s3, s2)
        s1 = self.csfga_s1(s2, s1)

        d5 = self.u5(b, s4)
        d4 = self.u4(d5, s3)
        d3 = self.u3(d4, s2)
        d2 = self.u2(d3, s1)
        d1 = self.u1(d2, s1)
        logits = self.head(d1)

        if logits.shape[2:] != sz:
            logits = F.interpolate(logits, size=sz, mode='bilinear', align_corners=False)
        return logits


if __name__ == '__main__':
    model = EffFrozenCSFGAUNet(n_classes=4)
    x = torch.randn(1, 1, 256, 256)
    y = model(x)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Input {x.shape} -> Output {y.shape}')
    print(f'Total    : {total:,}')
    print(f'Trainable: {trainable:,}')
    print(f'Frozen   : {total - trainable:,}')
