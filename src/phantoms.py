"""Prepare digital slabs and subpixel shifts before measurement."""


@torch.inference_mode()
def bridge(proxy):
    import gzip
    import hashlib
    import json
    import time
    import numpy as np
    import requests
    import torch
    from scipy.ndimage import distance_transform_edt

    # Preselected plane centers and SHA256 of raw_short bytes, prior to this study.
    sources = (
        ("04", [136, 163, 190], "717b5577026139a4ff584e0f19068899674ae6861d7100e3031d3866062c4bc2"),
        ("05", [131, 159, 187], "d63abc7f50d7e0111db62e0c33ce3fc7221b143355a6d8f2507d52953e4fe046"),
        ("06", [134, 160, 186], "4b4713d78ab7ec1e6ec8cb09e66129ad5f26a5ea95197b7f38d53b2b99700d4c"),
        ("18", [133, 160, 188], "8b4d6949786f6466b9fd77a61a74c169a39507e4974d9cb0b4a6870e068d6bc5"),
        ("20", [129, 158, 186], "0a9abb8c557bd01507c9061d0d0f4d394964f74cec6c270041843d99f31eb164"),
        ("38", [130, 158, 185], "bd772fc59d4f2b3edb9aa2fc8a5f6cc70b39f1c24f8ecd61d650362d34d90859"),
        ("41", [131, 159, 187], "e747a1c6ea3589aa836a4a31420ceb0d55570fc4bc5310e112c3030ec5ff822a"),
        ("42", [130, 157, 184], "3e5ee905602ec7cb3242ead202c1f26b50c51fcf77b4d5f82cd37b2e9265fb7f"),
        ("43", [127, 156, 186], "44a5c25ad700b2eedb129a52039da488780583531e47c3ec7fdb6ef04d7b8361"),
        ("44", [129, 158, 187], "18dabe3dd587180b2a05509423228ef90092951c57f0f10665aa492d6034fe34"),
        ("45", [127, 154, 182], "0b91c321501270f6b4c2dc865b7f158625282bb5c174d7aa714f381c8b1204f0"),
        ("46", [131, 158, 186], "742056896dcaeebe2e95caa87e5941485a0984f9c18e8ebbdb42d35b9ff20748"),
        ("47", [133, 160, 187], "528700df75ec8c6b1f480559fce06f08a20f9308e55a3a90261540188e898cf3"),
        ("48", [132, 160, 188], "1be639feb08139e07de121912aaba9479ad4bd770e25eaceea2ef8036d7d6842"),
        ("49", [127, 155, 183], "c9a24e0c070e937b63378a5797fc1c117e35ae318bcefc06222d675a001553b9"),
        ("50", [133, 160, 186], "e5f3d5f87b7ec644fc4c0298ae42c8317ff0ccd985cc29109c7abf04c4c1f9b0"),
        ("51", [132, 158, 185], "936a5eb12b56ab30a2b9f89d29dfce2d0ef6d1f049da061be847fd0a455b7dcc"),
        ("52", [132, 160, 187], "66293449ea6e37624f6461dd163b334def35afdd5a68ba242e40a06f924a9241"),
        ("53", [129, 158, 186], "0060cc4016b8f4e500e87de01d4a0c7b34bc50bed629937da068137c253468ba"),
        ("54", [129, 157, 185], "2591f2f3c9d2e8529b93131318a350c4080cd2d44a55fec73365c3925c6d0dd8"),
    )
    levels = np.array([0, 0.16, 0.50, 0.70, 0.72, 0.46, 0.55, 0.05, 0.28, 0.39, 0.21, 0.64], np.float32)
    yy, xx = np.indices((256, 256))
    u, v = (xx - 127.5) / 128, (yy - 127.5) / 128
    angles = np.arange(4)[:, None, None] * np.pi / 2
    along = u * np.cos(angles) + v * np.sin(angles)
    across = v * np.cos(angles) - u * np.sin(angles)
    coils = np.exp(along + 1j * (angles + np.pi * across))
    coils = (coils / np.linalg.norm(coils, axis=0)).astype(np.complex64)
    from scipy.ndimage import shift

    def log(tag, **kw):
        print(tag, json.dumps(kw, separators=(",", ":"), allow_nan=False), flush=True)

    def pool(a):
        return a.reshape(3, 10, 256, 2, 256, 2).mean((1, 3, 5), dtype=np.float32)

    def rss(signal, noise):
        return np.sqrt(np.sum(np.abs(signal[:, None] * coils + noise) ** 2, axis=-3))

    def ratio(a, x, b):
        mask = x > 0.1
        return float(np.sqrt(2 * np.mean(x[mask] ** 2) / np.mean((a - b)[mask] ** 2)))

    def noise_draw(seed, n):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n, 3, 4, 256, 256, 2), dtype=np.float32).view(np.complex64)[..., 0]

    start = time.monotonic()
    with requests.Session() as session:
        session.mount("https://", requests.adapters.HTTPAdapter(max_retries=2))
        for i, (sid, z, sha) in enumerate(sources):
            address = (
                f"https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1?do_download_alias=subject{sid}_crisp"
                "&format_value=raw_short&zip_value=gnuzip&download_for_real=%5BStart+download%21%5D"
            )
            response = session.get(address, timeout=90)
            response.raise_for_status()
            raw = gzip.decompress(response.content)
            assert hashlib.sha256(raw).hexdigest() == sha, sid
            volume = np.frombuffer(raw, "<u2").reshape(362, 434, 362)
            labels = volume[np.array(z)[:, None] + np.arange(-5, 5)] >> 4
            del volume, raw
            labels = np.pad(labels.astype(np.uint8), ((0, 0), (0, 0), (39, 39), (75, 75)))
            mask = pool((labels == 2) | (labels == 3)) >= 0.8
            regions = np.stack([pool(labels == j) >= 0.8 for j in [1, 2, 3]])
            np.save("./tissues" + sid + ".npy", regions)
            log("TissueMask", sid=sid, sha=hashlib.sha256(regions).hexdigest())
            nfg = mask.sum((-1, -2))
            # Shift before pooling, so half-pixel motion is exactly one native voxel.
            signal = levels[labels]
            clean = pool(signal)
            later = [clean, pool(np.roll(signal, 1, -1)), pool(np.roll(signal, (1, 1), (-1, -2)))]
            # A separate set of pilot draws chooses a per-anatomy repeatability match.
            pilot = noise_draw(2026121400 + int(sid), 3)
            signal0 = clean[:, None] * coils
            base = (abs(signal0) ** 2).sum(-3)
            linear = 2 * (signal0.conj() * pilot).real.sum(-3)
            quadratic = (abs(pilot) ** 2).sum(-3)
            del pilot, signal0, signal, labels
            low, high = 0.001, 0.2
            for _ in range(16):
                mid = (low + high) / 2
                score = ratio(*np.sqrt(base + mid * (linear + mid * quadratic)))
                if score > proxy:
                    low = mid
                else:
                    high = mid
            # Equal weight for each slab, irrespective of tissue area.
            w = np.repeat(1.0 / (3 * nfg), nfg)
            np.savez(
                "./digital" + sid + ".npz",
                clean=clean,
                later=later,
                coils=coils,
                mask=mask,
                sigma=mid,
                w=w,
            )
            log("Digital", sid=sid, sha=sha, sigma=mid)


bridge(7.911532163619995)
