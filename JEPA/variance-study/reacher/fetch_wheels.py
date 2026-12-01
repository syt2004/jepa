"""Fetch PyPI wheels in independently verified ranged transfers on a slow connection."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

root = Path(__file__).resolve().parent/"wheels"
root.mkdir(exist_ok=True)
tags = set(sys_tags())
def fetch(url, headers=None):
    for j in range(5):
        try:
            with urlopen(Request(url, headers=headers or {}), timeout=55) as f:
                return f.read()
        except OSError:
            if j==4: raise
            time.sleep(1+j)

def wheel(pkg):
    j = json.loads(fetch("https://pypi.org/pypi/"+pkg+"/json"))
    opts = [v for v in j["urls"] if v["filename"].endswith(".whl") and parse_wheel_filename(v["filename"])[3] & tags]
    v = opts[0]
    chunks = (v["size"] + 1048575)//1048576
    path = root/v["filename"]
    if path.exists(): return
    def chunk(i):
        lo, hi = i*1048576, min((i+1)*1048576,v["size"])-1
        b = fetch(v["url"], {"Range":f"bytes={lo}-{hi}"})
        assert len(b) == hi-lo+1,(len(b),hi-lo+1)
        return b
    with cf.ThreadPoolExecutor(max_workers=12) as exe:
        buf = b"".join(exe.map(chunk,range(chunks)))
    assert hashlib.sha256(buf).hexdigest()==v["digests"]["sha256"]
    path.write_bytes(buf)
    print(path.name, flush=True)

if __name__=="__main__":
    import sys
    with cf.ThreadPoolExecutor(max_workers=4) as exe:
        list(exe.map(wheel,sys.argv[1:]))
