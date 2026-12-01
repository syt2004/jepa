import concurrent.futures
import json
from pathlib import Path
from time import sleep
import requests

root = Path(__file__).parent
base = "https://opentextdetector.com/backend/v1"
papers = json.loads((root.parent / "iclr-corpus.json").read_text(encoding="utf-8-sig"))["papers"]

def retrieve(row):
    forum = row["forum"]
    dest = root / (forum + ".pdf")
    if dest.exists():
        return
    for i in range(3):
        try:
            resp = requests.get(base+"/browse", params={"collection":"iclr/2027","q":forum}, timeout=30)
            resp.raise_for_status()
            item = next(x for x in resp.json()["items"] if x["filename"] == forum+".pdf" and x["collection"] == "iclr/2027")
            pdf = requests.get(base+"/pdf-reader/"+item["id"]+"/file", timeout=100)
            pdf.raise_for_status()
            if not pdf.content.startswith(b"%PDF") or len(pdf.content) != item["bytes"]:
                raise ValueError("incomplete file")
            dest.write_bytes(pdf.content)
            print(row["rank"],forum,len(pdf.content),flush=True)
            return
        except Exception as error:
            print(row["rank"],str(error)[:100],flush=True)
            sleep(i+1)

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(retrieve, reversed(papers)))
