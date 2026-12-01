"""Fetch selected public joint LeWM verification weights, checksum before saving."""
import hashlib
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

HERE=Path(__file__).resolve().parent
SIZE=36091315


def fetch(seed):
    assert seed in (3072,3073,3074)
    expected=next(x.split()[0] for x in (HERE/"sadl-hashes.txt").read_text().splitlines()
                  if x.endswith(f"./lewm/four_task/seed{seed}/reacher/weights_epoch_1.pt"))
    for name in (f"sadl-{seed}.tmp",f"sadl-{seed}.verified"):
        path=HERE/name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==expected:
            return
    url=f"https://hf-mirror.com/DavidSunok/SADL/resolve/main/checkpoints/lewm/four_task/seed{seed}/cube/weights_epoch_1.pt"
    def block(start):
        end=min(SIZE,start+1_048_576)-1
        for i in range(5):
            try:
                with requests.get(url,params={"download":"true","r":uuid.uuid4().hex},
                        headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},timeout=(12,22)) as res:
                    res.raise_for_status()
                    if res.status_code==206 and res.headers.get("Content-Range")==f"bytes {start}-{end}/{SIZE}" and len(res.content)==end-start+1:
                        return res.content
                    raise ValueError((res.status_code,res.headers.get("Content-Range")))
            except (requests.RequestException,ValueError):
                if i==4:
                    raise
    with ThreadPoolExecutor(max_workers=6) as pool:
        data=b"".join(pool.map(block,range(0,SIZE,1_048_576)))
    assert hashlib.sha256(data).hexdigest()==expected
    (HERE/f"sadl-{seed}.verified").write_bytes(data)
    print(seed,"verified",flush=True)


if __name__=="__main__":
    for code in sys.argv[1:]:
        fetch(int(code))
