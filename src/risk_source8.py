"""An additional disjoint stratum of the same M4Raw release. Acquisition 2 only, never used to fit or tune."""

import io, csv, h5py
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError
import urllib.request as url
from scipy.fft import fftshift, ifftshift, ifft2
from threadpoolctl import threadpool_limits

threadpool_limits(1)
base = "https://huggingface.co/datasets/mylyu/M4Raw_brain/resolve/v1.6.0/"


def fetch(p):
    for delay in [15, 45, 90, None]:
        try:
            with url.urlopen(base + p, timeout=90) as f:
                return f.read()
        except URLError as e:
            print("request", p, str(e)[:64], flush=True)
            if delay is None:
                raise
            time.sleep(delay)


out = root / "risk"
out.mkdir(exist_ok=True)
inventory = fetch("metadata/file_inventory.tsv")
assert (
    hashlib.sha256(inventory).hexdigest()
    == "e72246ba3bd34761663038280127096732368b54d331439418d56d06a8f16c8b"
)
hashes = {
    row["relative_path"]: row["sha256"]
    for row in csv.DictReader(io.StringIO(inventory.decode()), delimiter="\t")
}
subjects = {}
for seq in ["T1", "T2"]:
    raw = fetch("metadata/" + seq + "_manifest.tsv")
    emit("Index", seq=seq, sha=hashlib.sha256(raw).hexdigest())
    for line in csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"):
        if line["participant_split"] in ("motion_intra_scan", "motion_inter_scan"):
            record = subjects.setdefault(line["scan_id"], dict(group=line["participant_split"]))
            assert record["group"] == line["participant_split"]
            record[seq] = line["h5_rep02"]
ids = sorted(subjects)
assert len(ids) == 25 and not set(ids).intersection(trainids + validids + testids)
assert sum(subjects[pid]["group"] == "motion_intra_scan" for pid in ids) == 17
ix = np.array([6, 9, 12])
edge = np.minimum(np.arange(256), np.arange(255, -1, -1)) < 16
corners = edge[:, None] & edge[None, :]
files = [subjects[pid][seq] for pid in ids for seq in ("T1", "T2")]


def acquire(path):
    data = fetch(path)
    assert hashlib.sha256(data).hexdigest() == hashes[path]
    with h5py.File(io.BytesIO(data), "r") as f:
        a = f["kspace"][:]
    assert a.shape == (18, 4, 256, 256) and a.dtype == np.complex64
    return a


with ThreadPoolExecutor(3) as pool:
    for k, a in enumerate(pool.map(acquire, files)):
        pid = ids[k // 2]
        seq = ["T1", "T2"][k % 2]
        z = fftshift(ifft2(ifftshift(a, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))
        mag = np.linalg.norm(z, axis=1)
        j = round(mag.size * 0.999) - 1
        gain = np.partition(mag.ravel(), j)[j]
        coils = z[ix] / gain
        t = torch.as_tensor(a, device="cuda")
        gpu = torch.fft.fftshift(
            torch.fft.ifft2(torch.fft.ifftshift(t, dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
        )
        stack = gpu.abs().square().sum(1).sqrt()
        ref = (stack / stack.flatten().kthvalue(j + 1).values).clamp(0, 1)[ix].cpu()
        diff = float(abs(ref.numpy() - np.clip(mag[ix] / gain, 0, 1)).max())
        assert diff < 0.0001
        roi = masks(ref)[0].numpy()
        roi[:, :12] = roi[:, -12:] = roi[:, :, :12] = roi[:, :, -12:] = False
        eta = float(np.sqrt(np.mean(abs(coils[:, :, corners]) ** 2) / 2))
        latent = gaussian_filter(coils, (0, 0, 1, 1))
        truth = np.linalg.norm(latent, axis=1)
        assert eta > 0 and roi.sum() > 0
        np.savez(
            out / f"{k // 2:02}_{seq}.npz",
            clean=truth,
            signal=latent,
            mask=roi,
            w=np.full(roi.sum(), 1.0 / roi.sum()),
            sigma=eta,
        )
        emit(
            "Holdout",
            k=k,
            group=subjects[pid]["group"],
            seq=seq,
            source=hashes[files[k]],
            n=int(roi.sum()),
            sd=eta,
            gain=float(gain),
            diff=diff,
            overlap=int(roi[:, corners].sum()),
        )
