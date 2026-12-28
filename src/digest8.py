import hashlib
from pathlib import Path

root = Path(".")
files = sorted((root / "repeats").glob("*.h5"))
assert len(files) == 1248
h = hashlib.sha256()
for p in files:
    with p.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    h.update((p.name + " " + sha + "\n").encode())
(root / "digest.txt").write_text(str(len(files)) + " " + h.hexdigest())
print("Inputs", len(files), h.hexdigest())
assert h.hexdigest() == "37f6c624b244f24186d2005f9f0fb6b95847b9e196687003388bfc1e84058a58"
