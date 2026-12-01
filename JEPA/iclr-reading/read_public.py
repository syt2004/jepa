from pathlib import Path
import json
import requests
import time

root = Path(__file__).parent
papers = [row for row in json.loads((root.parent / "iclr-corpus.json").read_text(encoding="utf-8-sig"))["papers"] if not (root / (row["forum"] + ".txt")).exists()]
url = "https://datasets-server.huggingface.co/filter"
for start in range(0, len(papers), 6):
    ids = [row["forum"] for row in papers[start:start+6]]
    where = " OR ".join(f'''("paper_id" = '{i}')''' for i in ids)
    params = dict(dataset="woog/open-text-detector-papers", config="clean", split="train", where=where, length=6)
    for attempt in range(5):
        r = requests.get(url, params=params, timeout=90)
        if r.ok:
            break
        time.sleep(3 + attempt*3)
    if not r.ok:
        print(r.status_code, r.text[:300], flush=True)
        continue
    for item in r.json()["rows"]:
        row = item["row"]
        print(row.keys(), row["paper_id"], flush=True)
        body = max((v for v in row.values() if isinstance(v,str)), key=len)
        if row["paper_id"] in ids and len(body)>10000:
            (root / (row["paper_id"] + ".txt")).write_text(body, encoding="utf-8")
