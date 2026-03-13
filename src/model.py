"""
model.py - multi-task model for hand gesture detection, segmentation, classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CBAM(nn.Module):
    """Convolutional Block Attention Module - channel + spatial attention"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        r = max(channels // reduction, 8)
        # shared MLP for both pooled features
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, r, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(r, channels, 1, bias=False)
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        
    def forward(self, x):
        # channel attention: avg pool + max pool through shared MLP
        ca = torch.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))
        x = x * ca
        # spatial attention: where to focus
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True), 
                                                    x.max(1, keepdim=True)[0]], dim=1)))
        return x * sa


class ConvBlock(nn.Module):
    """Conv-BN-ReLU block"""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)


class ResBlock(nn.Module):
    """Residual block with CBAM attention"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvBlock(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.cbam = CBAM(channels)
        
    def forward(self, x):
        out = self.conv1(x)
        out = self.cbam(self.conv2(out))
        # shortcut connection for gradient flow
        return F.relu(out + x)


class DownBlock(nn.Module):
    """Encoder block: downsample + 2 residual blocks"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.down = ConvBlock(in_ch, out_ch, stride=2)
        self.res1 = ResBlock(out_ch)
        self.res2 = ResBlock(out_ch)
        
    def forward(self, x):
        return self.res2(self.res1(self.down(x)))


class UpBlock(nn.Module):
    """Decoder block: upsample + concat skip + conv"""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = nn.Sequential(ConvBlock(in_ch // 2 + skip_ch, out_ch), ConvBlock(out_ch, out_ch))
        
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, skip.shape[2:], mode='bilinear', align_corners=False)
        # skip connection brings back spatial detail from encoder
        return self.conv(torch.cat([x, skip], dim=1))


class HandGestureMultiTaskNet(nn.Module):
    """Multi-task network for hand gesture recognition"""
    def __init__(self, in_channels=4, num_classes=10, base_ch=64):
        super().__init__()
        c = base_ch
        
        # depth-aware fusion with sigmoid gating
        self.rgb_conv = ConvBlock(3, c // 2)
        self.depth_conv = ConvBlock(1, c // 4)
        self.depth_gate = nn.Sequential(nn.Conv2d(c // 4, c // 4, 1), nn.Sigmoid())
        self.fusion = ConvBlock(c // 2 + c // 4, c)
        
        # rgb-only mode
        self.rgb_only_conv = ConvBlock(3, c)
        self.in_channels = in_channels
        
        # encoder - features get more abstract at each level
        self.stem = nn.Sequential(ConvBlock(c, c, stride=2), ConvBlock(c, c), CBAM(c))
        self.enc1 = DownBlock(c, c * 2)
        self.enc2 = DownBlock(c * 2, c * 4)
        self.enc3 = DownBlock(c * 4, c * 8)
        self.enc4 = DownBlock(c * 8, c * 16)
        
        
        # detection head - multi-scale features from enc2, enc3, enc4
        # using multiple scales helps detect hands at different sizes
        self.det_lat2 = nn.Conv2d(c * 4, 128, 1)
        self.det_lat3 = nn.Conv2d(c * 8, 128, 1)
        self.det_lat4 = nn.Conv2d(c * 16, 128, 1)
        self.det_smooth = nn.Conv2d(128, 128, 3, padding=1)
        self.det_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 4), nn.Sigmoid()
        )
        
        # segmentation decoder with skip connections
        # enc4 feeds directly into decoder, enc3/2/1/stem provide skip connections
        self.up4 = UpBlock(c * 16, c * 8, c * 8)
        self.up3 = UpBlock(c * 8, c * 4, c * 4)
        self.up2 = UpBlock(c * 4, c * 2, c * 2)
        self.up1 = UpBlock(c * 2, c, c)
        self.seg_out = nn.Sequential(
            nn.ConvTranspose2d(c, c // 2, 2, stride=2),
            ConvBlock(c // 2, c // 2),
            nn.Conv2d(c // 2, 1, 1)
        )
        
        # classification head - same multi-scale approach as detection
        self.cls_proj2 = nn.Sequential(nn.Conv2d(c * 4, 128, 1), nn.BatchNorm2d(128), nn.ReLU())
        self.cls_proj3 = nn.Sequential(nn.Conv2d(c * 8, 128, 1), nn.BatchNorm2d(128), nn.ReLU())
        self.cls_proj4 = nn.Sequential(nn.Conv2d(c * 16, 128, 1), nn.BatchNorm2d(128), nn.ReLU())
        self.cls_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(128 * 3, 384), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(384, num_classes)
        )
        
    def forward(self, x):
        if self.in_channels == 4:
            rgb, depth = x[:, :3], x[:, 3:4]
            rgb_f = self.rgb_conv(rgb)
            depth_f = self.depth_conv(depth)
            # gate controls how much depth contributes per spatial location
            depth_f = depth_f * self.depth_gate(depth_f)
            x = self.fusion(torch.cat([rgb_f, depth_f], dim=1))
        else:
            x = self.rgb_only_conv(x)
        
        f0 = self.stem(x)
        f1 = self.enc1(f0)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        f4 = self.enc4(f3)
        
        # detection: pool each scale then concat
        p2 = self.det_smooth(self.det_lat2(f2))
        p3 = self.det_smooth(self.det_lat3(f3))
        p4 = self.det_smooth(self.det_lat4(f4))
        det2 = F.adaptive_avg_pool2d(p2, 1).flatten(1)
        det3 = F.adaptive_avg_pool2d(p3, 1).flatten(1)
        det4 = F.adaptive_avg_pool2d(p4, 1).flatten(1)
        bbox = self.det_head(torch.cat([det2, det3, det4], dim=1))
        
        # segmentation: decoder with skip connections from encoder
        seg4 = self.up4(f4, f3)
        seg3 = self.up3(seg4, f2)
        seg2 = self.up2(seg3, f1)
        seg1 = self.up1(seg2, f0)
        mask_logits = self.seg_out(seg1)
        
        # classification: pool each scale then concat
        c2 = self.cls_pool(self.cls_proj2(f2)).flatten(1)
        c3 = self.cls_pool(self.cls_proj3(f3)).flatten(1)
        c4 = self.cls_pool(self.cls_proj4(f4)).flatten(1)
        class_logits = self.classifier(torch.cat([c2, c3, c4], dim=1))
        
        return {'bbox': bbox, 'mask_logits': mask_logits, 'class_logits': class_logits}


class BaselineNet(nn.Module):
    """Baseline model without architectural improvements"""
    def __init__(self, in_channels=4, num_classes=10, base_ch=64):
        super().__init__()
        c = base_ch
        
        # plain encoder - no attention, no residual connections
        self.encoder = nn.Sequential(
            ConvBlock(in_channels, c, stride=2),
            ConvBlock(c, c),
            ConvBlock(c, c * 2, stride=2),
            ConvBlock(c * 2, c * 2),
            ConvBlock(c * 2, c * 4, stride=2),
            ConvBlock(c * 4, c * 4),
            ConvBlock(c * 4, c * 8, stride=2),
            ConvBlock(c * 8, c * 8),
            ConvBlock(c * 8, c * 16, stride=2),
            ConvBlock(c * 16, c * 16),
        )
        
        # detection head
        self.det_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(c * 16, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 4), nn.Sigmoid()
        )
        
        # decoder - no skip connections
        self.seg_decoder = nn.Sequential(
            nn.ConvTranspose2d(c * 16, c * 8, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(c * 2, c, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(c, 1, 2, stride=2),
        )
        
        # classification head
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(c * 16, 384), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(384, num_classes)
        )
        
    def forward(self, x):
        feat = self.encoder(x)
        bbox = self.det_head(feat)
        mask_logits = F.interpolate(self.seg_decoder(feat), x.shape[2:], mode='bilinear', align_corners=False)
        class_logits = self.cls_head(feat)
        return {'bbox': bbox, 'mask_logits': mask_logits, 'class_logits': class_logits}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)