"""Pair squared loss and a working four-coil observation likelihood on acquired repeats."""

from time import monotonic

assert (root / "checkloss10.done").exists()


def dataset(ids):
    signals = torch.empty((36 * len(ids), 3, 256, 256), device="cuda")
    sds = torch.empty((len(signals), 1, 1, 1), device="cuda", dtype=torch.float64)
    for i, p in enumerate(ids):
        for q, seq in enumerate(("T1", "T2")):
            j = 36 * i + 18 * q
            y = torch.from_numpy(np.load(root / "observed" / f"{p}{seq}.npy")).cuda()
            x = get_stack4(p, seq)[1]
            v = torch.cat([y[:, :, :16], y[:, :, -16:]], 2)
            sd = (torch.cat([v[:, :, :, :16], v[:, :, :, -16:]], 3).double().square().mean() / 8).sqrt()
            signals[j : j + 18, 0] = x
            signals[j : j + 18, 1:] = y.transpose(0, 1)
            sds[j : j + 18] = sd
            emit(
                "Pair",
                index=j // 18,
                split="train" if ids is trainids else "validation",
                sd=float(sd),
                target_sha=hashlib.sha256(y.cpu().numpy()).hexdigest(),
            )
    return signals, sds


def scaled_nll(pred, y, sd):
    # y has two observed channels. The reference-only offset never affects gradients.
    return (2 * sd.square() * nce(pred.double(), y.double(), sd)).mean()


tr, noise = dataset(trainids)
va, valid_noise = dataset(validids)
loc = torch.arange(64, device="cuda")
start = monotonic()
for init, sample in [(101, 151), (211, 251), (307, 353)]:
    for kind in ("UNet", "NAF", "MDTA", "Narrow"):
        for arm in "EL":
            name = f"{arm}_{kind}_{init}_{sample}"
            target = root / (name + ".pt")
            torch.manual_seed(init)
            m = build10(kind)
            state = hashlib.sha256()
            for v in m.parameters():
                state.update(v.detach().cpu().contiguous().numpy())
            emit("Start", name=name, init_sha=state.hexdigest())
            opt = torch.optim.AdamW(m.parameters(), lr=0.0006, weight_decay=0.0001, fused=True)
            g = torch.Generator(device="cuda").manual_seed(sample + 400)
            schedule = hashlib.sha256()
            for epoch in range(12):
                losses = []
                indices = []
                for j, idx in enumerate(torch.randperm(len(tr), device="cuda", generator=g).split(24)):
                    y, x = torch.randint(0, 193, (2, 24, 1, 1), generator=g, device="cuda")
                    indices.extend([idx, x.flatten(), y.flatten()])
                    a = tr[idx[:, None, None], :, y + loc[:, None], x + loc].permute(0, 3, 1, 2)
                    opt.param_groups[0]["lr"] = 0.00003 + 0.000285 * (
                        1 + math.cos(math.pi * (192 * epoch + j + 1) / 2304)
                    )
                    opt.zero_grad(set_to_none=True)
                    pred = F.relu(m(a[:, :1]))
                    refs = a[:, 1:]
                    loss = (
                        F.mse_loss(pred, refs.mean(1, keepdim=True))
                        if arm == "E"
                        else scaled_nll(pred, refs, noise[idx])
                    )
                    loss.backward()
                    opt.step()
                    losses.append(loss.detach())
                schedule.update(torch.stack(indices).cpu().numpy().tobytes())
                val = None
                if epoch in (0, 5, 8, 11):
                    with torch.no_grad():
                        allval = []
                        for b, sd in zip(va.split(12), valid_noise.split(12)):
                            pred = F.relu(m(b[:, :1]))
                            allval.append(
                                torch.stack(
                                    [
                                        F.mse_loss(pred, b[:, 1:].mean(1, keepdim=True)) * 1e6,
                                        scaled_nll(pred, b[:, 1:], sd) * 1e6,
                                        (pred == 0).float().mean(),
                                    ]
                                )
                            )
                        val = torch.stack(allval).mean(0).tolist()
                emit(
                    "Epoch",
                    name=name,
                    epoch=epoch + 1,
                    loss=float(torch.stack(losses).mean() * 1e6),
                    val=val,
                    seconds=round(monotonic() - start, 2),
                    peak=torch.cuda.max_memory_allocated() // 1048576,
                )
            torch.save(m.state_dict(), target)
            emit(
                "Final",
                name=name,
                params=sum(p.numel() for p in m.parameters()),
                schedule=schedule.hexdigest(),
                sha=hashlib.sha256(target.read_bytes()).hexdigest(),
            )
