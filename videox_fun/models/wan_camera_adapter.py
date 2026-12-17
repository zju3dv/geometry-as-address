"""Camera adapter: per-frame Plücker rays -> DiT token features, added to the patch embedding."""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Basic residual block with two convolutions and skip connection."""
    def __init__(self, dim):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)

    def forward(self, x):
        residual = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out += residual
        return out


class SimpleAdapter(nn.Module):
    """Adapter module that processes camera information through spatial downsampling and feature extraction."""
    def __init__(self, in_dim, out_dim, kernel_size, stride, downscale_factor=16, num_residual_blocks=1):
        super(SimpleAdapter, self).__init__()
        
        # Pixel Unshuffle: reduce spatial dimensions by the configured factor.
        self.pixel_unshuffle = nn.PixelUnshuffle(downscale_factor=downscale_factor)
        
        # Strided convolution down to the DiT token grid (kernel = stride = patch size).
        self.conv = nn.Conv2d(in_dim * downscale_factor * downscale_factor, out_dim, kernel_size=kernel_size, stride=stride, padding=0)
        
        # Residual blocks for feature extraction
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(out_dim) for _ in range(num_residual_blocks)]
        )

    def zero_init_weights(self):
        """Zero-initialize adapter output at startup, but keep residual blocks learnable."""

        # Zero-init only the input projection, so that the adapter starts as a no-op.
        nn.init.zeros_(self.conv.weight)
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)

        # The residual blocks keep a regular initialization; all-zero blocks would not train.
        for module in self.residual_blocks.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        """Encode camera conditions frame by frame.

        Args:
            x: [B, C, F, H, W] camera condition. GEAR is frame-level, so the raw
                per-frame channels are passed in, without packing four neighboring
                frames into the channel axis.

        Returns:
            [B, out_dim, F, H', W'] features on the DiT token grid.
        """
        bs, c, f, h, w = x.size()
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(bs * f, c, h, w)
        
        # Apply pixel unshuffle and convolution
        x_unshuffled = self.pixel_unshuffle(x)  # [B*F, C*r*r, H/r, W/r]
        x_conv = self.conv(x_unshuffled)        # [B*F, out_dim, H', W']
        
        # Feature extraction with residual blocks
        out = self.residual_blocks(x_conv)
        
        # Reshape to restore original batch-frame structure
        out = out.view(bs, f, out.size(1), out.size(2), out.size(3))
        
        # Permute to (batch, channels, frames, height, width)
        out = out.permute(0, 2, 1, 3, 4)

        return out
