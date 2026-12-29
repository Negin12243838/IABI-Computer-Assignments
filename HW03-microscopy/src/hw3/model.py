from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Module):
    """Two 3-by-3 convolutions, each followed by ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # padding=1 with a 3x3 kernel keeps height and width unchanged, so the
        # skip connections line up exactly with the upsampled decoder features.
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


class CAREUNet(nn.Module):
    """2D CARE-style U-Net with one image input and one image output.

    Shape of the network with base_channels=c and depth=d (example d=3):

        input (1ch)
          encoder 0 : ConvBlock(1  -> c)      --skip0--------------------+
          pool                                                           |
          encoder 1 : ConvBlock(c  -> 2c)     --skip1------------+       |
          pool                                                   |       |
          encoder 2 : ConvBlock(2c -> 4c)     --skip2-------+    |       |
          pool                                              |    |       |
          bottleneck: ConvBlock(4c -> 8c)                   |    |       |
          up 2 : ConvTranspose(8c -> 4c) + concat skip2 -> ConvBlock(8c -> 4c)
          up 1 : ConvTranspose(4c -> 2c) + concat skip1 -> ConvBlock(4c -> 2c)
          up 0 : ConvTranspose(2c -> c ) + concat skip0 -> ConvBlock(2c -> c )
        1x1 convolution (c -> 1)  -> output (1ch)

    Skip connections copy fine spatial detail from the encoder straight to the
    decoder, so the network can restore sharp nuclear edges while the deep
    path supplies context about the surrounding tissue.
    """

    def __init__(self, base_channels: int = 32, depth: int = 3):
        super().__init__()
        self.base_channels = int(base_channels)
        self.depth = int(depth)
        if self.depth < 1:
            raise ValueError("depth must be at least 1")

        # channels[i] = number of feature maps at resolution level i.
        # Doubling with each level is the classic U-Net design.
        channels = [self.base_channels * 2 ** i for i in range(self.depth + 1)]

        # Encoder: level 0 reads the 1-channel image, deeper levels read the
        # previous level's features after pooling.
        encoder_in = [1] + channels[:-2]  # encoder i: in = 1 (i=0) or channels[i-1]
        self.encoders = nn.ModuleList(
            ConvBlock(encoder_in[i], channels[i]) for i in range(self.depth)
        )
        self.pool = nn.MaxPool2d(kernel_size=2)  # halves height and width

        self.bottleneck = ConvBlock(channels[self.depth - 1], channels[self.depth])

        # Decoder: a transposed convolution doubles the resolution, then the
        # matching skip connection is concatenated (so channels double again).
        self.upsample = nn.ModuleList(
            nn.ConvTranspose2d(channels[i + 1], channels[i], kernel_size=2, stride=2)
            for i in range(self.depth)
        )
        self.decoder = nn.ModuleList(
            ConvBlock(2 * channels[i], channels[i]) for i in range(self.depth)
        )

        # 1x1 convolution mixes the feature channels into one output image.
        self.head = nn.Conv2d(channels[0], 1, kernel_size=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Run the U-Net and preserve the original spatial shape.

        Pooling halves the size at each level, so the height and width must be
        divisible by 2**depth. We reflect-pad the input up to that multiple and
        crop the output back to the original size at the end.
        """
        height, width = image.shape[-2:]
        factor = 2 ** self.depth
        pad_bottom = (factor - height % factor) % factor
        pad_right = (factor - width % factor) % factor
        x = F.pad(image, (0, pad_right, 0, pad_bottom), mode="reflect")

        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)      # keep the full-resolution features for later
            x = self.pool(x)

        x = self.bottleneck(x)

        for level in reversed(range(self.depth)):
            x = self.upsample[level](x)
            x = torch.cat([x, skips[level]], dim=1)  # skip connection
            x = self.decoder[level](x)

        x = self.head(x)
        return x[..., :height, :width]  # undo the padding


@torch.inference_mode()
def predict_tiled(
    model: nn.Module,
    image: np.ndarray,
    device: torch.device,
    tile_size: int = 512,
    halo: int = 64,
) -> np.ndarray:
    """Predict a 2D image using non-overlapping core tiles with context.

    Why tiles with a halo: a U-Net looks at a neighbourhood around every pixel.
    If we cut an image into tiles and predict each one alone, pixels at a tile
    border would see a zero-padded or reflected edge that the full image does
    not have, which causes seams. We therefore predict each core tile using an
    extra `halo` pixels on every side that exists in the image, and keep only
    the core part of the output. Result: memory stays bounded, and the seams
    are covered by real context.
    """
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D image, got shape {image.shape}")
    if tile_size < 1 or halo < 0:
        raise ValueError("tile_size must be >= 1 and halo must be >= 0")

    was_training = model.training
    model.eval()
    height, width = image.shape
    output = np.empty((height, width), dtype=np.float32)

    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            # core tile = the region we keep from this prediction
            bottom = min(top + tile_size, height)
            right = min(left + tile_size, width)

            # extended tile = core plus halo, clipped to the image borders
            ext_top = max(top - halo, 0)
            ext_left = max(left - halo, 0)
            ext_bottom = min(bottom + halo, height)
            ext_right = min(right + halo, width)

            patch = np.ascontiguousarray(image[ext_top:ext_bottom, ext_left:ext_right], dtype=np.float32)
            tensor = torch.from_numpy(patch)[None, None].to(device)  # shape (1,1,h,w)
            prediction = model(tensor)[0, 0].float().cpu().numpy()

            # position of the core inside the extended prediction
            row0 = top - ext_top
            col0 = left - ext_left
            output[top:bottom, left:right] = prediction[
                row0:row0 + (bottom - top), col0:col0 + (right - left)
            ]

    if was_training:
        model.train()
    return output
