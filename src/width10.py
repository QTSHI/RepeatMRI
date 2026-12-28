class NarrowUNet(nn.Module):
    """Same residual U-Net, reducing only the three widths to 9/19/38."""

    def __init__(self):
        super().__init__()

        def block(cin, c):
            return nn.Sequential(
                nn.Conv2d(cin, c, 3, padding=1),
                nn.LeakyReLU(0.1),
                nn.Conv2d(c, c, 3, padding=1),
                nn.LeakyReLU(0.1),
            )

        self.enc1 = block(4, 9)
        self.enc2 = block(9, 19)
        self.core = block(19, 38)
        self.up2 = nn.Sequential(nn.Conv2d(38, 76, 1), nn.PixelShuffle(2))
        self.dec2 = block(38, 19)
        self.up1 = nn.Sequential(nn.Conv2d(19, 36, 1), nn.PixelShuffle(2))
        self.dec1 = block(18, 9)
        self.out = nn.Conv2d(9, 4, 3, padding=1)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.out.weight)

    forward = ResidualUNet.forward


def build10(kind):
    if kind == "Narrow":
        return NarrowUNet().cuda().to(memory_format=torch.channels_last)
    return network(kind)
