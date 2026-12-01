"""Restore selected archives from the pinned migration manifest (Python 3.11+, Windows)."""
import argparse
import json
import shutil
from download import ROOT, download


def main():
    records = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    catalog = {record["task"]: record for record in records}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", help="cube, pusht, reacher, tworooms; default: all")
    parser.add_argument("--mirror", action="store_true", help="Use the mirror recorded in manifest.json")
    parser.add_argument("--list", action="store_true", help="Show file sizes and URLs without downloading")
    args = parser.parse_args()
    tasks = list(dict.fromkeys(args.tasks or catalog))
    if set(tasks) - catalog.keys():
        parser.error("Unknown task. Choose from: " + ", ".join(catalog))
    for task in tasks:
        info = dict(catalog[task])
        if not args.mirror:
            info["url"] = f"https://huggingface.co/datasets/quentinll/lewm-{task}/resolve/main/{info['name']}"
        print(task, info["size"], info["url"], flush=True)
        if args.list:
            continue
        path = ROOT / task / info["name"]
        part = path.with_suffix(path.suffix + ".part")
        if not path.exists() and shutil.disk_usage(ROOT).free < info["size"] - (part.stat().st_size if part.exists() else 0):
            raise OSError(f"Insufficient disk space for {task}")
        download(info)


if __name__ == "__main__":
    main()
