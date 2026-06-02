"""
EfficientNet-V2-M with FROZEN pretrained encoder.
Only the decoder (and 1x1 channel-reduction convs) are trained.
The encoder backbone retains its ImageNet weights unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import timm


class FrozenEffEncoder(nn.Module):
    """EfficientNet-V2-M encoder with ALL parameters frozen."""

    def __init__(self):
        super().__init__()
        # 1-channel cardiac MRI → 3-channel for EfficientNet
        self.stem = nn.Conv2d(1, 3, 1, bias=False)

        try:
            self.net = timm.create_model(
                'tf_efficientnetv2_m', pretrained=True, features_only=True
            )
            print('[FrozenEncoder] Loaded tf_efficientnetv2_m with ImageNet pretrained weights')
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
                raise RuntimeError(
                    'Cannot create a frozen encoder without pretrained weights!'
                )

        # -------- freeze everything in the backbone --------
        for param in self.net.parameters():
            param.requires_grad = False
        self.net.eval()  # keep BN in eval mode
        print('[FrozenEncoder] All backbone parameters FROZEN')

        self.chans = [24, 48, 80, 176, 512]

    def train(self, mode=True):
        """Override so backbone always stays in eval (BN uses running stats)."""
        super().train(mode)
        self.net.eval()
        return self

    def forward(self, x):
        x = self.stem(x)
        feats = self.net(x)
        return feats


# ---------- Attention Gate ----------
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


# ---------- Decoder block ----------
class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, drop=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.att = AttentionGate(F_g=in_ch // 2, F_l=skip_ch, F_int=in_ch // 4)
        layers = [
            nn.Conv2d(in_ch // 2 + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if drop > 0:
            layers.append(nn.Dropout2d(drop))
        layers += [
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        skip = self.att(g=x, x=skip)
        return self.conv(torch.cat([x, skip], dim=1))


# ---------- Full model ----------
class EffFrozenUNet(nn.Module):
    """
    EfficientNet-V2-M (frozen ImageNet encoder) + Attention U-Net decoder.
    Only the stem, 1×1 channel-reduction convs, decoder blocks, and
    classification head are trainable.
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

        # Decoder (trainable)
        self.u5 = DecoderBlock(base * 16, base * 8, base * 8, drop=dropout)
        self.u4 = DecoderBlock(base * 8, base * 4, base * 4, drop=dropout)
        self.u3 = DecoderBlock(base * 4, base * 2, base * 2, drop=dropout)
        self.u2 = DecoderBlock(base * 2, base, base, drop=dropout)
        self.u1 = DecoderBlock(base, base, base, drop=dropout)
        self.head = nn.Conv2d(base, n_classes, 1)

    def forward(self, x):
        feats = self.encoder(x)
        s1 = self.c1(feats[0])
        s2 = self.c2(feats[1])
        s3 = self.c3(feats[2])
        s4 = self.c4(feats[3])
        b = self.c5(feats[4])

        d5 = self.u5(b, s4)
        d4 = self.u4(d5, s3)
        d3 = self.u3(d4, s2)
        d2 = self.u2(d3, s1)
        d1 = self.u1(d2, s1)
        logits = self.head(d1)

        if logits.shape[2:] != x.shape[2:]:
            logits = F.interpolate(
                logits, size=x.shape[2:], mode='bilinear', align_corners=False
            )
        return logits


if __name__ == '__main__':
    model = EffFrozenUNet(n_classes=4)
    x = torch.randn(1, 1, 256, 256)
    y = model(x)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    print(f'Input: {x.shape}  ->  Output: {y.shape}')
    print(f'Total params : {total:,}')
    print(f'Trainable    : {trainable:,}')
    print(f'Frozen       : {frozen:,}')
