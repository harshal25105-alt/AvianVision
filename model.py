import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from torchvision.models import efficientnet_b7, EfficientNet_B7_Weights


# ==========================================
# CHANNEL ATTENTION MODULE
# ==========================================

class ChannelAttention(nn.Module):

    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden_channels = max(channels // reduction, 1)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.shared_mlp = nn.Sequential(
            nn.Conv2d(
                channels, hidden_channels,
                kernel_size=1, bias=False
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                hidden_channels, channels,
                kernel_size=1, bias=False
            )
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))

        attention = self.sigmoid(avg_out + max_out)

        return x * attention


# ==========================================
# SPATIAL ATTENTION MODULE
# ==========================================

class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):
        super().__init__()

        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg_out = torch.mean(x, dim=1, keepdim=True)

        max_out, _ = torch.max(
            x, dim=1, keepdim=True
        )

        combined = torch.cat(
            [avg_out, max_out], dim=1
        )

        attention = self.sigmoid(self.conv(combined))

        return x * attention


# ==========================================
# COMPLETE CBAM MODULE
# ==========================================

class CBAM(nn.Module):

    def __init__(self, channels, reduction=16):
        super().__init__()

        self.channel_attention = ChannelAttention(
            channels, reduction
        )

        self.spatial_attention = SpatialAttention(
            kernel_size=7
        )

    def forward(self, x):

        x = self.channel_attention(x)
        x = self.spatial_attention(x)

        return x


# ==========================================
# EFFICIENTNET-B7 + CBAM MODEL
# ==========================================

class EfficientNetB7CBAM(nn.Module):

    def __init__(
        self,
        num_classes=200,
        pretrained=False,
        gradient_checkpointing=True
    ):

        super().__init__()

        # EfficientNet-B7 backbone
        weights = (
            EfficientNet_B7_Weights.DEFAULT
            if pretrained else None
        )

        self.backbone = efficientnet_b7(
            weights=weights
        )

        self.gradient_checkpointing = (
            gradient_checkpointing
        )

        # EfficientNet-B7 feature dimension
        feature_channels = self.backbone.classifier[1].in_features

        # Remove original ImageNet classifier
        self.backbone.classifier = nn.Identity()

        # CBAM attention
        self.cbam = CBAM(
            channels=feature_channels,
            reduction=16
        )

        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Classification head
        self.dropout = nn.Dropout(p=0.3)

        self.classifier = nn.Linear(
            feature_channels,
            num_classes
        )

    def forward(self, x):

        # EfficientNet feature extraction
        for block in self.backbone.features:

            if (
                self.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                x = checkpoint(
                    block,
                    x,
                    use_reentrant=False
                )
            else:
                x = block(x)

        # Apply CBAM
        x = self.cbam(x)

        # Global Average Pooling
        x = self.global_pool(x)

        x = torch.flatten(x, 1)

        # Classification   
        x = self.dropout(x)

        x = self.classifier(x)

        return x


# ==========================================
# MODEL TEST
# ==========================================

if __name__ == "__main__":

    import gc

    print("=" * 50)
    print("EFFICIENTNET-B7 + CBAM MODEL TEST")
    print("=" * 50)

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "Free GPU Memory:",
            round(torch.cuda.mem_get_info()[0] / 1024**3, 2),
            "GB"
        )

    model = EfficientNetB7CBAM(
        num_classes=200,
        pretrained=False,
        gradient_checkpointing=True
    ).to(device)

    model.eval()

    test_input = torch.randn(
        1, 3, 224, 224,
        device=device
    )

    with torch.inference_mode():

        if device.type == "cuda":
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                output = model(test_input)
        else:
            output = model(test_input)

    if device.type == "cuda":
        torch.cuda.synchronize()

    print("Model: EfficientNet-B7 + CBAM")
    print("Input Shape:", test_input.shape)
    print("Output Shape:", output.shape)
    print("Number of Classes:", 200)

    print(
        "Total Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    if device.type == "cuda":
        print(
            "Peak GPU Memory:",
            round(
                torch.cuda.max_memory_allocated() / 1024**3,
                2
            ),
            "GB"
        )

    print("GPU Forward Pass Successful")
    print("=" * 50)