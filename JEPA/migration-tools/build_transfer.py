"""Create a local ZIP64 transfer bundle for this Windows workspace."""
import collections
import json
import os
import re
import shutil
import sqlite3
import tempfile
import winreg
import zipfile
from pathlib import Path
from light_bundle import keep, record_dependencies

root=Path(__file__).resolve().parents[1]
home=Path.home()/".codex"
key=winreg.OpenKey(winreg.HKEY_CURRENT_USER,r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders")
desktop=Path(os.path.expandvars(winreg.QueryValueEx(key,"Desktop")[0]))
final=desktop/"JEPA-LeWM-迁移包-20261127.zip"
partial=final.with_suffix(".zip.partial")

def read_db(name):
    return sqlite3.connect((home/name).as_uri()+"?mode=ro",uri=True)

def walk(folder):
    def fail(error):raise error
    for path,dirs,files in os.walk(folder,onerror=fail):
        for f in files:yield Path(path)/f

def build():
    if partial.exists():raise FileExistsError(str(partial))
    stats=collections.Counter()
    with tempfile.TemporaryDirectory(prefix="lewm-transfer-") as scratch:
        stage=Path(scratch)
        codex=stage/"Migration/CodexHome"
        codex.mkdir(parents=True)
        state=read_db("state_5.sqlite")
        threads={i:(Path(p.removeprefix("\\\\?\\")),title) for i,p,title,cwd in state.execute("select id,rollout_path,title,cwd from threads")
                 if os.path.normcase(cwd.removeprefix("\\\\?\\"))==os.path.normcase(str(root))}
        assert threads
        ids=list(threads)
        where=" in ("+",".join("?" for _ in ids)+")"
        dbs={"state_5.sqlite":{"threads":"id","thread_dynamic_tools":"thread_id","thread_spawn_edges":"child_thread_id",
                    "thread_attachments":"thread_id","thread_read_receipts":"thread_id","session_model_ids":"session_id"},
             "thread_history_1.sqlite":{k:"thread_id" for k in ("thread_turns","thread_items","thread_realtime_items","thread_history_projection_state")},
             "goals_1.sqlite":{"thread_goals":"thread_id","thread_goal_continuation_deferrals":"thread_id"}}
        for db,tables in dbs.items():
            with read_db(db) as src,sqlite3.connect(codex/db) as dst:
                src.execute("begin")
                for table,col in tables.items():
                    sql=src.execute("select sql from sqlite_master where name=?",(table,)).fetchone()[0]
                    dst.execute(sql)
                    for row in src.execute(f"select * from {table} where {col}"+where,ids):
                        dst.execute(f"insert into {table} values ("+",".join("?" for _ in row)+")",row)
            dst.close()
            src.close()
        state.close()
        lines=(home/"session_index.jsonl").read_text(encoding="utf8").splitlines()
        (codex/"session_index.jsonl").write_text("".join(l+"\n" for l in lines if l and json.loads(l)["id"] in threads),encoding="utf8")
        chats=stage/"JEPA/迁移聊天记录"
        chats.mkdir(parents=True)
        attach=set()
        logs=[(i,path,title,i) for i,(path,title) in threads.items()]
        for folder in ("sessions","archived_sessions"):
            for p in (home/folder).rglob("*.jsonl"):
                with p.open("rb") as f:
                    i=json.loads(f.readline()).get("payload",{}).get("id")
                if i in threads and p!=threads[i][0]:
                    logs.append((i,p,threads[i][1],p.stem))
        for i,original,title,label in logs:
            dest=codex/original.relative_to(home)
            dest.parent.mkdir(parents=True,exist_ok=True)
            limit=original.stat().st_size
            with original.open("rb") as src,dest.open("wb") as dst,(chats/(label+".md")).open("w",encoding="utf8") as out:
                out.write("# "+(title.strip() or i)+"\n\n")
                while src.tell()<limit:
                    line=src.readline(limit-src.tell())
                    if not line.endswith(b"\n"):break
                    dst.write(line)
                    attach.update(re.findall(rb'attachments[\\/]+([0-9a-f-]{36})',line))
                    if b'"response_item"' not in line:continue
                    event=json.loads(line)
                    msg=event["payload"]
                    if event["type"]=="response_item" and msg.get("type")=="message" and msg.get("role") in ("user","assistant"):
                        body="\n".join(a["text"] for a in msg.get("content",[]) if isinstance(a,dict) and isinstance(a.get("text"),str))
                        if body.strip():out.write("## "+msg["role"]+"\n\n"+body+"\n\n")
        record_dependencies(root,stage)
        note="""# 换机后从这里继续

已证实的问题发生在规划中。LeWM 有时会把失败动作排在真实成功动作之前。拟议方法在训练阶段比较日志已达目标的动作与模型自行搜索出的候选，使用单边排序损失；方法收益尚未通过从头训练证实。不要把五步监督或动作截停写成已证实的根因。

先读 training-study/execution-verdict.md、execution-summary.json 和迁移聊天记录/01a1fd49-a647-7491-b5f6-3962112723df.md。后者为主对话，其余文件为同一项目的其他会话。必须保留全部数据集，包括分片与 .part；调试新增空间上限 15 GB，及时清理无用输出。

## Windows 恢复

1. 完整解压后保留 JEPA 和 Migration 相邻。新电脑打开 JEPA 即可阅读研究进度和聊天。数据集下载命令与校验见 LeWM-Datasets/README.md。
2. 安装 Windows x64 Python 3.11。运行研究代码前，按 migration-tools/轻量包恢复.md 下载权重和重建环境。包内保留本地训练产生的权重与实验结果。
3. 若要恢复历史聊天侧栏，请先初始化相同或兼容版本的 Codex，完全退出应用并备份新电脑的 .codex。在 JEPA 目录运行 py -3.11 migration-tools/restore_history.py 预检，再加 --install 导入本项目记录；已有同 ID 的本地记录优先。重新打开 Codex。也可直接阅读项目内的 Markdown 聊天和原始 JSONL。
4. 部分旧脚本硬编码原用户 C:/Users/yangliuxiang/.codex/visualizations。若新用户名不同，将这些脚本中的该路径替换为实际 CODEX_HOME 下的 visualizations。若不导入侧栏，请手动复制 Migration/CodexHome 下的 visualizations 和 skills 到本机 Codex 用户目录。凭据请在新机登录配置。
5. 重建环境后运行 le-wm/.venv/Scripts/python.exe -B training-study/execution_summary.py 核对既有实验。
"""
        (stage/"JEPA/换机交接.md").write_text(note,encoding="utf8")
        roots=[(root,"JEPA"),(home/"skills/iclr-research-patterns","Migration/CodexHome/skills/iclr-research-patterns")]
        for p in (home/"visualizations").glob("*/*/*/*"):
            if p.name in threads:roots.append((p,"Migration/CodexHome/"+p.relative_to(home).as_posix()))
        for a in attach:
            p=home/"attachments"/a.decode()
            if p.is_dir():roots.append((p,"Migration/CodexHome/attachments/"+p.name))
        entries=[(f,prefix+"/"+f.relative_to(folder).as_posix()) for folder,prefix in roots for f in walk(folder)]
        entries=[(f,n) for f,n in entries if keep(n)]
        entries.extend((f,f.relative_to(stage).as_posix()) for f in walk(stage))
        assert len(entries)==len({n for _,n in entries})
        total=sum(p.stat().st_size for p,n in entries)
        if shutil.disk_usage(desktop).free<total+1_000_000_000:raise OSError("Insufficient desktop disk space")
        print("Writing",len(entries),"files,",total,"bytes,",len(threads),"threads",flush=True)
        with zipfile.ZipFile(partial,"x",allowZip64=True,strict_timestamps=False) as z:
            for p,name in entries:
                compressed=name.startswith("JEPA/LeWM-Datasets/") or p.suffix.lower() in (".zst",".npz",".pt",".pdf",".zip",".whl",".png")
                z.write(p,name,compress_type=zipfile.ZIP_STORED if compressed else zipfile.ZIP_DEFLATED,compresslevel=1)
                stats["written"]+=z.getinfo(name).file_size
        print("Verifying full ZIP CRC",flush=True)
        with zipfile.ZipFile(partial) as check:
            assert len([i for i in check.infolist() if not i.is_dir()])==len(entries)
            assert stats["written"]==total
            bad=check.testzip()
            if bad:raise IOError(bad)
            assert all(keep(n) for n in check.namelist() if not n.startswith("Migration/reinstall/"))
            for required in ("JEPA/LeWM-Datasets/README.md","JEPA/LeWM-Datasets/manifest.json","JEPA/LeWM-Datasets/restore.py",
                             "JEPA/training-study/execution-summary.json","JEPA/le-wm/local-pusht/finetuned.pt","JEPA/换机交接.md","Migration/CodexHome/state_5.sqlite"):
                check.getinfo(required)
            assert any(n.startswith("Migration/CodexHome/sessions/") for n in check.namelist())
        partial.replace(final)
        print("Verified:",final,final.stat().st_size,flush=True)

if __name__=="__main__":build()
