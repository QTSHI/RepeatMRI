"""Matched training. The data change, but not the crop RNG, epoch schedule or networks."""

import math


def dataset(ids):
    width = 4 if controlled else 3
    d = torch.empty((36 * len(ids), width, 256, 256), device="cuda")
    for i, p in enumerate(ids):
        for q, s in enumerate(("T1", "T2")):
            j = i * 36 + q * 18
            if controlled:
                arr = np.load(root / "control" / f"{p}{s}.npy")
                d[j : j + 18] = torch.from_numpy(arr)
            else:
                a, x, b = get_stack4(p, s)
                power = (a.square() + b.square()) * 0.5
                ed = torch.cat([power[:, :16], power[:, -16:]], dim=1)
                noise = torch.cat([ed[:, :, :16], ed[:, :, -16:]], dim=2).mean()
                d[j : j + 18] = torch.stack([x, (a + b) / 2, (power - noise).clamp_min(0).sqrt()], 1)
                emit(
                    "Acquired",
                    index=j // 18,
                    split="train" if ids is trainids else "validation",
                    sd=float((noise / 8).sqrt()),
                )
    return d


flag = "validation.prepared" if controlled else "validation.ready"
while not (root / flag).exists():
    if (root / "setup.err").exists() or (controlled and (root / "prepare8.err").exists()):
        raise RuntimeError("Inspect data stage")
    time.sleep(3)
start = time.time()
tr = dataset(trainids)
va = dataset(validids)
loc = torch.arange(64, device="cuda")
for init, sample in pairs8:
    for kind in architectures:
        for col, arm in enumerate("SC" if controlled else "RP", 1):
            name = f"{prefix}{arm}_{kind}_{init}_{sample}"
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
                    loss = F.mse_loss(m(a[:, :1]), a[:, col : col + 1])
                    loss.backward()
                    opt.step()
                    losses.append(loss.detach())
                schedule.update(torch.stack(indices).cpu().numpy().tobytes())
                val = None
                if epoch in (0, 5, 8, 11):
                    with torch.no_grad():
                        allval = []
                        for b in va.split(12):
                            pred = m(b[:, :1])
                            allval.append(
                                torch.stack(
                                    [F.mse_loss(pred, b[:, c : c + 1]) for c in range(1, b.shape[1])]
                                )
                            )
                        val = (torch.stack(allval).mean(0) * 1e6).tolist()
                emit(
                    "Epoch",
                    name=name,
                    epoch=epoch + 1,
                    loss=float(torch.stack(losses).mean() * 1e6),
                    val=val,
                    seconds=round(time.time() - start, 2),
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
