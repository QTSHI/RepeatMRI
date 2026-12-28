"""Matched paired full-slice U-Net. A spatial rearrangement precedes the encoder."""


class ResidualUNet(nn.Module):
    def __init__(self):
        super().__init__()

        def block(cin, c):
            return nn.Sequential(
                nn.Conv2d(cin, c, 3, padding=1),
                nn.LeakyReLU(0.1),
                nn.Conv2d(c, c, 3, padding=1),
                nn.LeakyReLU(0.1),
            )

        self.enc1 = block(4, 32)
        self.enc2 = block(32, 64)
        self.core = block(64, 128)
        self.up2 = nn.Sequential(nn.Conv2d(128, 256, 1), nn.PixelShuffle(2))
        self.dec2 = block(128, 64)
        self.up1 = nn.Sequential(nn.Conv2d(64, 128, 1), nn.PixelShuffle(2))
        self.dec1 = block(64, 32)
        self.out = nn.Conv2d(32, 4, 3, padding=1)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        a = self.enc1(F.pixel_unshuffle(x, 2).contiguous(memory_format=torch.channels_last))
        b = self.enc2(F.avg_pool2d(a, 2))
        c = self.core(F.avg_pool2d(b, 2))
        d = self.dec2(torch.cat([b, self.up2(c)], 1))
        y = self.dec1(torch.cat([a, self.up1(d)], 1))
        return x + F.pixel_shuffle(self.out(y), 2)
