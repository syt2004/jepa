"""Download and verify the four official LeWM dataset archives on D:."""
import hashlib
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent
BASE = "https://hf-mirror.com"
TASKS = ("tworooms", "pusht", "reacher", "cube")


def metadata(task):
    repo = f"quentinll/lewm-{task}"
    url = f"{BASE}/api/datasets/{repo}/tree/main"
    raw = subprocess.check_output(["curl.exe", "-fsSL", "--retry", "4",
                                   "--connect-timeout", "15", "--max-time", "90", url])
    items = [i for i in json.loads(raw) if i["path"].endswith(".zst")]
    if len(items) != 1:
        raise RuntimeError(f"Unexpected archive listing for {repo}")
    item = items[0]
    filename = item["path"]
    if Path(filename).name != filename:
        raise ValueError(filename)
    return dict(task=task, name=filename, size=item["size"], sha256=item["lfs"]["oid"],
                url=f"{BASE}/datasets/{repo}/resolve/main/{quote(filename)}")


def valid(path, info):
    if not path.exists() or path.stat().st_size != info["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == info["sha256"]


def download(info):
    path = ROOT / info["task"] / info["name"]
    path.parent.mkdir(exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    if path.exists():
        if valid(path, info):
            return
        raise ValueError(f"Existing file failed verification: {path}")
    for attempt in range(12):
        if part.exists() and part.stat().st_size >= info["size"]:
            break
        res = subprocess.run(["curl.exe", "-fsSL", "--connect-timeout", "25",
                              "--speed-limit", "4096", "--speed-time", "90", "-C", "-",
                              "-o", str(part), info["url"] + f"?download=true&t={int(time.time())}"])
        if res.returncode == 0 and part.stat().st_size == info["size"]:
            break
        time.sleep(min(30, 2 ** attempt))
    if not valid(part, info):
        raise RuntimeError(f"Incomplete or corrupt archive: {part}")
    part.rename(path)
    print("Verified", path.name, info["size"], info["sha256"], flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(metadata, TASKS))
        (ROOT / "manifest.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
        needed = 0
        for info in files:
            target = ROOT / info["task"] / info["name"]
            partial = target.with_suffix(target.suffix + ".part")
            existing = target if target.exists() else partial
            needed += max(0, info["size"] - (existing.stat().st_size if existing.exists() else 0))
        if needed > shutil.disk_usage(ROOT).free:
            raise OSError("Insufficient disk space")
        print("Download bytes remaining", needed, flush=True)
        list(pool.map(download, files))
