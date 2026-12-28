tejobs = stage("test", testids)
trjobs = stage("train", trainids)
vajobs = stage("validation", validids)


def prep4():
    work = Path("./stacks")
    work.mkdir(exist_ok=True)
    for group, ids, jobs in [
        ("test", testids, tejobs),
        ("train", trainids, trjobs),
        ("validation", validids, vajobs),
    ]:
        for f in jobs:
            f.result()
        for pid in ids:
            for seq in ["T1", "T2"]:
                raw = torch.stack(
                    [read_acq(p).abs().square().sum(1).sqrt() for p in data[group][pid][seq]]
                )
                scale = raw[1].flatten().kthvalue(round(raw[1].numel() * 0.999)).values
                z = (raw / scale).clamp(0, 1)
                torch.save(z.cpu(), work / (pid + seq + ".pt"))
        print("STACK_READY", group, len(ids), time.monotonic() - start)
        Path("./" + group + ".ready").touch()


prep4()
