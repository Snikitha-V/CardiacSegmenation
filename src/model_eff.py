# src/model_eff.py
import torch
import torch.nn as nn
import os
import timm


class EffEncoder(nn.Module):
    """EfficientNet-V2-M encoder -> features [24, 48, 80, 176, 512]"""
    def __init__(self, pretrained=True):
        super().__init__()
        # 1-channel input → 3-channel RGB for EfficientNet-V2-M
        self.stem = nn.Conv2d(1, 3, 1, bias=False)   # 1ch → 3ch RGB

        # Try to use tf_efficientnetv2_m with online pretrained weights
        try:
            self.net = timm.create_model('tf_efficientnetv2_m', pretrained=pretrained, features_only=True)
            if pretrained:
                print('Loaded tf_efficientnetv2_m with pretrained weights')
            else:
                print('Loaded tf_efficientnetv2_m with RANDOM initialization (no pretrained weights)')
        except:
            # Fallback: load from local weights if download fails
            weight_path = os.path.join(os.path.dirname(__file__), '..', 'weights', 'efficientnetv2_m.pth')
            self.net = timm.create_model('tf_efficientnetv2_m', pretrained=False, features_only=True)
            if os.path.isfile(weight_path):
                state = torch.load(weight_path, map_location='cpu')
                self.net.load_state_dict(state, strict=False)
                print('Loaded local weights from', weight_path)
            else:
                print('No local weights – training with random initialization')

        self.chans = [24, 48, 80, 176, 512]   # after each down-sample

    def forward(self, x):
        x = self.stem(x)          # 1ch → RGB
        feats = self.net(x)       # [C1-C5]
        return feats


# ---------- Attention Gate ----------
class Gate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.Wg = nn.Sequential(nn.Conv2d(F_g, F_int, 1), nn.BatchNorm2d(F_int))
        self.Wx = nn.Sequential(nn.Conv2d(F_l, F_int, 1), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        # Ensure spatial sizes match before attention
        if g.shape[2:] != x.shape[2:]:
            g = nn.functional.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        wg = self.Wg(g)
        wx = self.Wx(x)
        psi_in = torch.relu(wg + wx)
        return x * self.psi(psi_in)


# ---------- Decoder ----------
class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, drop=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.att = Gate(F_g=in_ch // 2, F_l=skip_ch, F_int=in_ch // 4)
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
        # Ensure spatial sizes match before attention/concat
        if x.shape[2:] != skip.shape[2:]:
            x = nn.functional.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        skip = self.att(g=x, x=skip)
        return self.conv(torch.cat([x, skip], dim=1))


# ---------- Full model ----------
class EffAttUNet(nn.Module):
    def __init__(self, n_classes=4, base=64, dropout=0.1, pretrained=True):
        super().__init__()
        self.encoder = EffEncoder(pretrained=pretrained)   # RGB → features
        ch = self.encoder.chans                      # [24,48,80,176,512]

        # reduce channels to 'base' scale
        self.c1 = nn.Conv2d(ch[0], base, 1)
        self.c2 = nn.Conv2d(ch[1], base * 2, 1)
        self.c3 = nn.Conv2d(ch[2], base * 4, 1)
        self.c4 = nn.Conv2d(ch[3], base * 8, 1)
        self.c5 = nn.Conv2d(ch[4], base * 16, 1)

        # decoder: 5 levels (u5,u4,u3,u2,u1) to match 5 encoder skips
        self.u5 = Up(base * 16, base * 8, base * 8, drop=dropout)
        self.u4 = Up(base * 8, base * 4, base * 4, drop=dropout)
        self.u3 = Up(base * 4, base * 2, base * 2, drop=dropout)
        self.u2 = Up(base * 2, base, base, drop=dropout)
        self.u1 = Up(base, base, base, drop=dropout)            # ✅ USE s1, NOT d1
        self.head = nn.Conv2d(base, n_classes, 1)

    def forward(self, x):
        # x: (B, 1, H, W) → encoder.stem → (B, 3, H, W) → tf_efficientnetv2_m → features
        feats = self.encoder(x)   # [C1-C5]
        s1 = self.c1(feats[0])    # 64
        s2 = self.c2(feats[1])    # 128
        s3 = self.c3(feats[2])    # 256
        s4 = self.c4(feats[3])    # 512
        b  = self.c5(feats[4])    # 1024

        d5 = self.u5(b, s4)
        d4 = self.u4(d5, s3)
        d3 = self.u3(d4, s2)
        d2 = self.u2(d3, s1)
        d1 = self.u1(d2, s1)      # ✅ correct skip
        logits = self.head(d1)
        if logits.shape[2:] != x.shape[2:]:
            logits = nn.functional.interpolate(logits, size=x.shape[2:], mode='bilinear', align_corners=False)
        return logits