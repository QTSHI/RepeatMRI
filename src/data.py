import urllib.request as url
import numpy as np, csv, json, io, resource, h5py, cv2, scipy, sys, shutil, platform
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError
from scipy.ndimage import gaussian_filter

torch.set_num_threads(2)
cv2.setNumThreads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(20261213)
start = time.monotonic()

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


data = {}
for seq in ["T1", "T2"]:
    b = fetch("metadata/" + seq + "_manifest.tsv")
    emit("Index", seq=seq, sha=hashlib.sha256(b).hexdigest())
    for row in csv.DictReader(io.StringIO(b.decode()), delimiter="\t"):
        data.setdefault(row["participant_split"], {}).setdefault(row["scan_id"], {})[seq] = [
            row["h5_rep%02d" % i] for i in range(1, 1 + int(row["available_repetitions"]))
        ]
trainids = sorted(data["train"])
validids = sorted(data["validation"])
testids = sorted(data["test"])
emit("Split", training=trainids, validation=validids, test=testids)
assert len(testids) == 25 and len(validids) == 30 and len(set(trainids + validids + testids)) == 183
emit(
    "System",
    gpu=torch.cuda.get_device_name(),
    python=platform.python_version(),
    torch=torch.__version__,
    cuda=torch.version.cuda,
    numpy=np.__version__,
    scipy=scipy.__version__,
    cv=cv2.__version__,
    h5py=h5py.__version__,
    disk=shutil.disk_usage(".").free,
)
root = Path("./repeats")
root.mkdir(exist_ok=True)


def cache_file(p):
    dest = root / Path(p).name
    if not dest.exists():
        b = fetch(p)
        with h5py.File(io.BytesIO(b), "r") as f:
            assert f["kspace"].shape == (18, 4, 256, 256) and f["kspace"].dtype == np.complex64
        dest.write_bytes(b)
        print("H5", p, len(b), hashlib.sha256(b).hexdigest(), flush=True)
    return dest


def read_acq(p):
    with h5py.File(cache_file(p), "r") as f:
        k = torch.as_tensor(f["kspace"][:], device="cuda")
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
    )


pool = ThreadPoolExecutor(7)


def stage(label, ids):
    names = [p for pid in ids for paths in data[label][pid].values() for p in paths]
    jobs = [pool.submit(cache_file, p) for p in names]
    print("STAGING", label, len(names), flush=True)
    return jobs
