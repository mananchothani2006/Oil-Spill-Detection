import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from decoder_models import DeepLabV3Plus, DeepLabV3
from encoder_models import (
    resnet18, resnet34, resnet50, resnet101,
    efficientnet_v2_s, efficientnet_v2_m, efficientnet_v2_l,
)

# =====================================================================
# SIR'S REQUEST: The Depthwise Separable Convolution Block
# =====================================================================
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DepthwiseSeparableConv, self).__init__()
        
        # 1. Depthwise Convolution: 3x3 kernel, groups=in_channels (This is the magic part)
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, padding=1, 
            groups=in_channels, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        
        # 2. Pointwise Convolution: 1x1 kernel to mix the channels
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.relu1(x)
        
        x = self.pointwise(x)
        x = self.bn2(x)
        x = self.relu2(x)
        return x
# =====================================================================


class ResNet18DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        self.encoder = resnet18(pretrained=pretrained)
        self.segmenter = DeepLabV3Plus(in_channels=512, encoder_channels=64, num_classes=num_classes)
    def forward(self, x):
        input_shape = x.shape[2:]
        encoded_features = self.encoder(x)
        x = self.segmenter(encoded_features, self.encoder.dict_encoder_features["block_1"])
        x = F.interpolate(x, size=input_shape, mode="bilinear", align_corners=False)
        return x

class ResNet34DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        self.encoder = resnet34(pretrained=pretrained)
        self.segmenter = DeepLabV3Plus(in_channels=512, encoder_channels=64, num_classes=num_classes)
    def forward(self, x):
        input_shape = x.shape[2:]
        encoded_features = self.encoder(x)
        x = self.segmenter(encoded_features, self.encoder.dict_encoder_features["block_1"])
        x = F.interpolate(x, size=input_shape, mode="bilinear", align_corners=False)
        return x

class ResNet50DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        self.encoder = resnet50(pretrained=pretrained)
        self.segmenter = DeepLabV3Plus(in_channels=2048, encoder_channels=64, num_classes=num_classes)
    def forward(self, x):
        input_shape = x.shape[2:]
        encoded_features = self.encoder(x)
        x = self.segmenter(encoded_features, self.encoder.dict_encoder_features["block_1"])
        x = F.interpolate(x, size=input_shape, mode="bilinear", align_corners=False)
        return x

class ResNet101DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        self.encoder = resnet101(pretrained=pretrained)
        self.segmenter = DeepLabV3Plus(in_channels=2048, encoder_channels=64, num_classes=num_classes)
    def forward(self, x):
        input_shape = x.shape[2:]
        encoded_features = self.encoder(x)
        x = self.segmenter(encoded_features, self.encoder.dict_encoder_features["block_1"])
        x = F.interpolate(x, size=input_shape, mode="bilinear", align_corners=False)
        return x


# --- THE UPGRADED ARCHITECTURE WITH SIR'S MODULE ---

class EfficientNetSDeepLabV3Plus(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        self.encoder = efficientnet_v2_s(pretrained=pretrained)
        
        # We output a feature map of 256 channels from DeepLabV3Plus instead of the final classes
        self.segmenter = DeepLabV3Plus(
            in_channels=self.encoder.num_channels_final_block,
            encoder_channels=self.encoder.num_channels_block_1, 
            num_classes=256, # Output rich features, not logits!
        )
        
        # Sir's Depthwise Separable Convolution block to refine the features
        self.refinement_stage = DepthwiseSeparableConv(in_channels=256, out_channels=256)
        
        # Final Pointwise layer to crush it down to your 5 classes (Sea, Oil, Ship, etc)
        self.final_classifier = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, x):
        input_shape = x.shape[2:]
        encoded_features = self.encoder(x)
        
        # 1. DeepLabV3+ Context (256 channels)
        features = self.segmenter(encoded_features, self.encoder.dict_encoder_features["block_1"])
        
        # 2. Sir's Custom Refinement Stage
        refined_features = self.refinement_stage(features)
        
        # 3. Final Classification
        logits = self.final_classifier(refined_features)
        
        # 4. Upsample back to 512x512
        output = F.interpolate(logits, size=input_shape, mode="bilinear", align_corners=False)
        return output