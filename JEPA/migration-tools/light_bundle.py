"""Lightweight migration filters and reinstall manifests for local Windows runtimes."""
import base64
import csv
import hashlib
import importlib.metadata
from pathlib import Path


envs = {
    "le-wm/.venv": "le-wm/.venv/Lib/site-packages",
    "variance-study/.analysis-env": "variance-study/.analysis-env/Lib/site-packages",
}
vendors = ["variance-study/" + p for p in
           ("native/.deps", "pusht/deps", "pusht/source", "reacher/swm", "reacher/simdeps", "reacher/legacy", "reacher/wrapperdeps")]
vendors.append("witness-study/runtime/og")
skip = set(envs) | set(vendors) | {"variance-study/reacher/wheels"}


def keep(name):
    parts = Path(name).parts
    if "__pycache__" in parts or ".git" in parts or name.endswith((".whl", ".pyc", ".part", ".zst")):
        return False
    if name.startswith("JEPA/"):
        rel = name[5:]
        if rel.startswith("LeWM-Datasets/"):
            return rel.split("/",1)[1] in {"README.md","restore.py","manifest.json","download.py","cube_parallel.py"}
        if any(rel==p or rel.startswith(p+"/") for p in skip):
            return False
        if rel.startswith("iclr-reading/") and rel.endswith((".pdf",".txt")):
            return False
        if rel in {"le-wm/local-pusht/weights.pt","variance-study/reacher/weights.pt",
                   "le-wm/local-pusht/demo.mp4","le-wm/local-pusht/demo.parquet","training-study/logged-forks-raw-pusht.npz"}:
            return False
    return "/lewm-study-cache/" not in name


def record_dependencies(root, stage):
    target = stage/"Migration/reinstall"
    target.mkdir(parents=True)
    for key,location in {**envs, **{p:p for p in vendors}}.items():
        folder=root/location
        distributions=list(importlib.metadata.distributions(path=[str(folder)]))
        assert distributions, location
        pins=sorted({f"{d.metadata['Name']}=={d.version}" for d in distributions})
        (target/(key.replace("/","_")+".txt")).write_text("\n".join(pins)+"\n",encoding="utf8")
        if key not in vendors:
            continue
        # Preserve local source edits that reinstalling the upstream wheel would discard.
        records={}
        for record in folder.glob("*.dist-info/RECORD"):
            with record.open(encoding="utf8",newline="") as stream:
                for path,digest,_ in csv.reader(stream):
                    records[path]=digest
        for p in folder.rglob("*.py"):
            rel=p.relative_to(folder).as_posix()
            actual="sha256="+base64.urlsafe_b64encode(hashlib.sha256(p.read_bytes()).digest()).decode().rstrip("=")
            if records.get(rel)!=actual:
                out=target/"local-edits"/key/rel
                out.parent.mkdir(parents=True,exist_ok=True)
                out.write_bytes(p.read_bytes())
