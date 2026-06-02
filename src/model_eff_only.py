# src/model_eff_only.py
# EfficientNet-V2-M encoder with simple decoder (NO attention gates)
# For comparison with EfficientNet + Attention U-Net

import torch
import torch.nn as nn
import os
import timm


class EffEncoder(nn.Module):
    """EfficientNet-V2-M encoder -> features [24, 48, 80, 176, 512]"""
    def __init__(self, pretrained=True, in_channels=3):
        super().__init__()
        self.in_channels = in_channels
        # Stem to convert input to 3 channels if needed
        if in_channels != 3:
            self.stem = nn.Conv2d(in_channels, 3, 1, bias=False)
        else:
            self.stem = nn.Identity()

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


# ---------- Simple Decoder Block (NO attention) ----------
class UpBlock(nn.Module):
    """Simple upsampling + skip concat + conv block (no attention gate)"""
    def __init__(self, in_ch, skip_ch, out_ch, drop=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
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
        # Ensure spatial sizes match before concat
        if x.shape[2:] != skip.shape[2:]:
            x = nn.functional.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


# ---------- Full EfficientNet-Only U-Net (no attention) ----------
class EffUNet(nn.Module):
    """EfficientNet encoder + simple U-Net decoder WITHOUT attention gates"""
    def __init__(self, n_classes=4, base=64, dropout=0.1, pretrained=True, in_channels=3):
        super().__init__()
        self.encoder = EffEncoder(pretrained=pretrained, in_channels=in_channels)
        ch = self.encoder.chans  # [24, 48, 80, 176, 512]

        # Channel reduction layers
        self.c1 = nn.Conv2d(ch[0], base, 1)
        self.c2 = nn.Conv2d(ch[1], base * 2, 1)
        self.c3 = nn.Conv2d(ch[2], base * 4, 1)
        self.c4 = nn.Conv2d(ch[3], base * 8, 1)
        self.c5 = nn.Conv2d(ch[4], base * 16, 1)

        # Simple decoder (no attention)
        self.u5 = UpBlock(base * 16, base * 8, base * 8, drop=dropout)
        self.u4 = UpBlock(base * 8, base * 4, base * 4, drop=dropout)
        self.u3 = UpBlock(base * 4, base * 2, base * 2, drop=dropout)
        self.u2 = UpBlock(base * 2, base, base, drop=dropout)
        self.u1 = UpBlock(base, base, base, drop=dropout)
        self.head = nn.Conv2d(base, n_classes, 1)

    def forward(self, x):
        feats = self.encoder(x)
        s1 = self.c1(feats[0])  # 64
        s2 = self.c2(feats[1])  # 128
        s3 = self.c3(feats[2])  # 256
        s4 = self.c4(feats[3])  # 512
        b  = self.c5(feats[4])  # 1024

        d5 = self.u5(b, s4)
        d4 = self.u4(d5, s3)
        d3 = self.u3(d4, s2)
        d2 = self.u2(d3, s1)
        d1 = self.u1(d2, s1)
        logits = self.head(d1)
        
        if logits.shape[2:] != x.shape[2:]:
            logits = nn.functional.interpolate(logits, size=x.shape[2:], mode='bilinear', align_corners=False)
        return logits


if __name__ == '__main__':
    # Quick test
    model = EffUNet(n_classes=4)
    x = torch.randn(1, 1, 256, 256)
    y = model(x)
    print(f'Input: {x.shape} -> Output: {y.shape}')
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total params: {total_params:,}')
    print(f'Trainable params: {trainable_params:,}')
