"""Merge this project's Codex records into a compatible desktop installation."""
import argparse
import json
import os
import shutil
import sqlite3
from pathlib import Path


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Apply after closing Codex")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    source = project.parent / "Migration" / "CodexHome"
    target = Path(os.environ.get("CODEX_HOME", Path.home()/".codex"))
    assert source.is_dir() and target.is_dir(), "Unpack the entire ZIP and initialize Codex first"
    if not args.install:
        print("Preview only. Close Codex, then run again with --install.")
    for p in source.rglob("*"):
        if not p.is_file() or p.parent == source:
            continue
        out = target / p.relative_to(source)
        if not out.exists() and args.install:
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p,out)
    for schema in ("state_5.sqlite","thread_history_1.sqlite","goals_1.sqlite"):
        path = target/schema
        if not path.exists():
            print("Destination schema unavailable:",schema)
            continue
        with sqlite3.connect((source/schema).as_uri()+"?mode=ro",uri=True) as src, sqlite3.connect(path.as_uri()+"?mode="+("rw" if args.install else "ro"),uri=True) as dst:
            tables = [t for t, in src.execute("select name from sqlite_master where type='table' order by rowid")]
            for t in tables:
                cols=[r[1] for r in src.execute(f'pragma table_info("{t}")')]
                target_cols={r[1] for r in dst.execute(f'pragma table_info("{t}")')}
                if not set(cols)<=target_cols:
                    raise RuntimeError(f"Incompatible Codex schema: {schema}/{t}. Read the portable transcripts instead.")
                for values in src.execute(f'select * from "{t}"'):
                    row=dict(zip(cols,values))
                    if t=="threads":
                        p=Path(row["rollout_path"])
                        anchor=next(k for k,v in enumerate(p.parts) if v in ("sessions","archived_sessions"))
                        row.update(cwd=str(project),rollout_path=str(target.joinpath(*p.parts[anchor:])))
                    if args.install:
                        names=",".join('"'+k+'"' for k in cols)
                        dst.execute(f'insert into "{t}" ({names}) values ({",".join("?" for _ in cols)}) on conflict do nothing',list(row.values()))
        print("Checked",schema)
    index=target/"session_index.jsonl"
    if args.install and (source/index.name).exists():
        ids={json.loads(l)["id"] for l in index.read_text(encoding="utf8").splitlines() if l.strip()} if index.exists() else set()
        with index.open("a",encoding="utf8") as out:
            for l in (source/index.name).read_text(encoding="utf8").splitlines():
                if json.loads(l)["id"] not in ids:
                    out.write(l+"\n")


if __name__=="__main__":
    run()
