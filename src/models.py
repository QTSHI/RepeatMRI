class MDTA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h = c // 16
        self.ln = _ChannelNorm(c)
        self.fn = _ChannelNorm(c)
        self.qkv = nn.Sequential(
            nn.Conv2d(c, 3 * c, 1), nn.Conv2d(3 * c, 3 * c, 3, padding=1, groups=3 * c)
        )
        self.tau = nn.Parameter(torch.ones(self.h, 1, 1))
        self.out = nn.Conv2d(c, c, 1)
        self.ff = nn.Sequential(
            nn.Conv2d(c, 4 * c, 1), nn.Conv2d(4 * c, 4 * c, 3, padding=1, groups=4 * c)
        )
        self.project = nn.Conv2d(2 * c, c, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.ln(x)).reshape(b, 3, self.h, c // self.h, h * w).unbind(1)
        a = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-1, -2)
        x = x + self.out(((a * self.tau).softmax(-1) @ v).reshape_as(x))
        a, b = self.ff(self.fn(x)).chunk(2, 1)
        return x + self.project(F.gelu(a) * b)


class Compact(nn.Module):
    def __init__(self, kind):
        super().__init__()
        block = {"NAF": _NAFBlock, "MDTA": MDTA}[kind]
        self.net = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(4, 32, 3, padding=1),
            block(32),
            block(32),
            block(32),
            nn.Conv2d(32, 4, 3, padding=1),
            nn.PixelShuffle(2),
        )
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, x):
        return x + self.net(x)


def network(kind):
    return (
        (ResidualUNet() if kind == "UNet" else Compact(kind))
        .cuda()
        .to(memory_format=torch.channels_last)
    )
