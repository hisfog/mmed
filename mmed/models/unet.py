"""NestedUNet (UNet++) baseline -- the reference method's architecture.

Reproduced so the ViT comparison is against the actual published baseline
rather than a convenient reimplementation: ~9M parameters at base 32, dense
nested skip connections, five levels. Everything else in the training setup
(loss, metrics, splits) is shared with the ViT path, so any difference between
the two configs is attributable to the backbone.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VGGBlock(nn.Module):
    def __init__(self, cin: int, mid: int, cout: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class NestedUNet(nn.Module):
    """UNet++ with five levels and dense nested skips.

    Parameters are close to the reference's 9.16M at ``base_channels=32``
    (the paper reports 9.16M for 21 output channels). Output is raw logits.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 21,
        base_channels: int = 32,
        deep_supervision: bool = False,
    ) -> None:
        super().__init__()
        nb = [base_channels * (2 ** i) for i in range(5)]  # 32,64,128,256,512
        self.deep_supervision = deep_supervision
        self.pool = nn.MaxPool2d(2, 2)

        self.conv0_0 = VGGBlock(in_channels, nb[0], nb[0])
        self.conv1_0 = VGGBlock(nb[0], nb[1], nb[1])
        self.conv2_0 = VGGBlock(nb[1], nb[2], nb[2])
        self.conv3_0 = VGGBlock(nb[2], nb[3], nb[3])
        self.conv4_0 = VGGBlock(nb[3], nb[4], nb[4])

        self.conv0_1 = VGGBlock(nb[0] + nb[1], nb[0], nb[0])
        self.conv1_1 = VGGBlock(nb[1] + nb[2], nb[1], nb[1])
        self.conv2_1 = VGGBlock(nb[2] + nb[3], nb[2], nb[2])
        self.conv3_1 = VGGBlock(nb[3] + nb[4], nb[3], nb[3])

        self.conv0_2 = VGGBlock(nb[0] * 2 + nb[1], nb[0], nb[0])
        self.conv1_2 = VGGBlock(nb[1] * 2 + nb[2], nb[1], nb[1])
        self.conv2_2 = VGGBlock(nb[2] * 2 + nb[3], nb[2], nb[2])

        self.conv0_3 = VGGBlock(nb[0] * 3 + nb[1], nb[0], nb[0])
        self.conv1_3 = VGGBlock(nb[1] * 3 + nb[2], nb[1], nb[1])

        self.conv0_4 = VGGBlock(nb[0] * 4 + nb[1], nb[0], nb[0])

        self.final = nn.Conv2d(nb[0], num_classes, 1)
        if deep_supervision:
            self.ds = nn.ModuleList(
                [nn.Conv2d(nb[0], num_classes, 1) for _ in range(3)]
            )

    @staticmethod
    def _up(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x0_1 = self.conv0_1(torch.cat([x0_0, self._up(x1_0, x0_0)], 1))

        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self._up(x2_0, x1_0)], 1))
        x0_2 = self.conv0_2(
            torch.cat([x0_0, x0_1, self._up(x1_1, x0_0)], 1)
        )

        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self._up(x3_0, x2_0)], 1))
        x1_2 = self.conv1_2(
            torch.cat([x1_0, x1_1, self._up(x2_1, x1_0)], 1)
        )
        x0_3 = self.conv0_3(
            torch.cat([x0_0, x0_1, x0_2, self._up(x1_2, x0_0)], 1)
        )

        x4_0 = self.conv4_0(self.pool(x3_0))
        x3_1 = self.conv3_1(torch.cat([x3_0, self._up(x4_0, x3_0)], 1))
        x2_2 = self.conv2_2(
            torch.cat([x2_0, x2_1, self._up(x3_1, x2_0)], 1)
        )
        x1_3 = self.conv1_3(
            torch.cat([x1_0, x1_1, x1_2, self._up(x2_2, x1_0)], 1)
        )
        x0_4 = self.conv0_4(
            torch.cat([x0_0, x0_1, x0_2, x0_3, self._up(x1_3, x0_0)], 1)
        )

        out = self.final(x0_4)
        if self.deep_supervision and self.training:
            # Averaged over the three intermediate heads; matches the paper's
            # deep-supervision variant, off by default.
            outs = [
                self._up(self.ds[i](t), x0_4)
                for i, t in enumerate((x0_1, x0_2, x0_3))
            ]
            return (out + sum(outs)) / (len(outs) + 1)
        return out
