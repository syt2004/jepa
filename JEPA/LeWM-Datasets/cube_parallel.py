"""Resume Cube's contiguous prefix with concurrent HTTP range requests."""
import hashlib
import json
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

root = Path(__file__).resolve().parent
info = next(i for i in json.loads((root / "manifest.json").read_text()) if i["task"] == "cube")
target = root / "cube" / info["name"]
prefix = target.with_suffix(target.suffix + ".part")
pieces = target.parent / "segments"
chunk = 256 * 1024**2
workers = 24
request_size = 16 * 1024**2


def fetch(bounds):
    start, end = bounds
    piece = pieces / f"{start}.part"
    failures = 0
    while failures < 30:
        offset = start + (piece.stat().st_size if piece.exists() else 0)
        if offset == end:
            return
        if offset > end:
            raise ValueError(f"Oversized segment {start}")
        first = offset
        limit = min(end, offset + request_size)
        try:
            headers = {"Range": f"bytes={offset}-{limit-1}", "Accept-Encoding": "identity"}
            url = info["url"] + "?download=true&r=" + uuid.uuid4().hex
            with requests.get(url, headers=headers, stream=True, timeout=(20, 65)) as resp:
                expected = f"bytes {offset}-{limit-1}/{info['size']}"
                if resp.status_code != 206 or resp.headers.get("Content-Range") != expected:
                    raise ValueError(f"Invalid range response {resp.status_code}")
                with piece.open("ab") as out:
                    for block in resp.iter_content(256 * 1024):
                        if offset + len(block) > limit:
                            raise ValueError("Range overflow")
                        out.write(block)
                        offset += len(block)
            if offset != limit:
                raise ValueError("Short range response")
            failures = 0
            continue
        except (requests.RequestException, ValueError) as err:
            print(f"Retry segment {start} ({type(err).__name__})", flush=True)
        failures = 0 if offset > first else failures + 1
        time.sleep(min(30, 2**failures))
    raise RuntimeError(f"Retries exhausted for {start}")


def run():
    if target.exists():
        return
    pieces.mkdir(exist_ok=True)
    marker = pieces / "prefix.txt"
    if not marker.exists():
        marker.write_text(str(prefix.stat().st_size))
    base = int(marker.read_text())
    spans = [(s, min(s+chunk, info["size"])) for s in range(base, info["size"], chunk)]
    print(f"Prefix {base} bytes; {len(spans)} segments; {workers} workers", flush=True)
    pending = [span for span in spans if span[1] > prefix.stat().st_size]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(fetch, pending):
            pass
    # Merge only in order. After interruption the prefix length identifies the next byte.
    with prefix.open("ab") as out:
        for start, end in pending:
            piece = pieces / f"{start}.part"
            if out.tell() < end:
                with piece.open("rb") as src:
                    src.seek(out.tell() - start)
                    shutil.copyfileobj(src, out, 4 * 1024**2)
                out.flush()
                if out.tell() != end:
                    raise IOError("Incorrect merged length")
                piece.unlink()
    with prefix.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != info["sha256"] or prefix.stat().st_size != info["size"]:
        raise ValueError("Final Cube checksum mismatch")
    prefix.rename(target)
    with (root / "download.log").open("a", encoding="utf-8") as log:
        print("Verified", target.name, info["size"], digest, file=log)
    print("Verified", digest, flush=True)


if __name__ == "__main__":
    run()
