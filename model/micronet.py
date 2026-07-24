import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    # Conv2d → BatchNorm → ReLU

    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel,
                      stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class MicroNet(nn.Module):

    def __init__(self, num_classes=3, dropout=0.4):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(3, 16),
            nn.MaxPool2d(2, 2),          # 96 → 48

            ConvBlock(16, 32),
            nn.MaxPool2d(2, 2),          # 48 → 24

            ConvBlock(32, 64),
            nn.MaxPool2d(2, 2),          # 24 → 12

            ConvBlock(64, 64),
        )

        # 12×12×64 → 64
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight,
                                        mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))

    try:
        from torchinfo import summary
        HAS_TORCHINFO = True
    except ImportError:
        HAS_TORCHINFO = False

    model = MicroNet(num_classes=3)
    model.eval()

    # Dummy forward pass
    dummy = torch.randn(1, 3, 96, 96)
    with torch.no_grad():
        out = model(dummy)

    print("MicroNet Architecture")
    print(model)

    print("\nForward pass check")
    print(f"  Input  shape : {dummy.shape}")
    print(f"  Output shape : {out.shape}")
    print(f"  Output logits: {out}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel()
                           for p in model.parameters() if p.requires_grad)
    model_size_kb = total_params * 4 / 1024   # float32 = 4 bytes

    print("\nModel stats")
    print(f"  Total params     : {total_params:,}")
    print(f"  Trainable params : {trainable_params:,}")
    print(f"  Model size       : {model_size_kb:.1f} KB  "
          f"({model_size_kb/1024:.2f} MB)")

    if HAS_TORCHINFO:
        print("\nLayer-by-layer summary")
        summary(model, input_size=(1, 3, 96, 96),
                col_names=["input_size", "output_size", "num_params"],
                verbose=1)
