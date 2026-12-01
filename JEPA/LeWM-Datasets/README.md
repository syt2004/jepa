# 在新电脑恢复 LeWM 数据集

阅读聊天、代码和已有实验结论无需下载数据。从头训练或重做物理回放时，可以只恢复要研究的任务。四份压缩归档合计 **86.50 GB**（十进制），解压还需要额外空间。

| 任务名 | 压缩大小 | 文件与官方下载 |
|---|---:|---|
| tworooms | 3.43 GB | [tworoom.tar.zst](https://huggingface.co/datasets/quentinll/lewm-tworooms/resolve/main/tworoom.tar.zst) |
| pusht | 13.14 GB | [pusht_expert_train.h5.zst](https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst) |
| reacher | 23.75 GB | [reacher.tar.zst](https://huggingface.co/datasets/quentinll/lewm-reacher/resolve/main/reacher.tar.zst) |
| cube | 46.18 GB | [cube_single_expert.tar.zst](https://huggingface.co/datasets/quentinll/lewm-cube/resolve/main/cube_single_expert.tar.zst) |

## 下载、续传和校验

Windows 安装 Python 3.11，确认终端能运行 `curl.exe`。在解压后的 **JEPA 项目根目录**打开 PowerShell。下面三行分别是查看清单、仅下载 Cube、下载全部任务。

```powershell
py -3.11 LeWM-Datasets/restore.py --list
py -3.11 LeWM-Datasets/restore.py cube
py -3.11 LeWM-Datasets/restore.py
```

可一次指定多个任务，例如 `py -3.11 LeWM-Datasets/restore.py pusht tworooms`。访问 Hugging Face 不畅时可加 `--mirror`。中断后重跑同一命令即可续传。每个文件写入 `LeWM-Datasets/<任务名>/`，与 [manifest.json](manifest.json) 逐字节长度及 SHA-256 匹配后才由 `.part` 改为正式文件名。直接从表中链接手动下载也可以，放到相同位置后重跑脚本即可校验。

## 哪些流程需要解压

项目的诊断脚本支持直接读取原归档。原论文训练和评测读取 HDF5。运行这类任务时，把 `STABLEWM_HOME` 指向有足够空间的目录，安装支持 Zstandard 的 `tar` 和 `zstd`。以下为 PowerShell 的 Cube 示例。

```powershell
$env:STABLEWM_HOME = 'D:/LeWM-cache'
New-Item -ItemType Directory -Force $env:STABLEWM_HOME | Out-Null
tar --zstd -tf LeWM-Datasets/cube/cube_single_expert.tar.zst
tar --zstd -xf LeWM-Datasets/cube/cube_single_expert.tar.zst -C $env:STABLEWM_HOME
```

TwoRoom 和 Reacher 同样按 tar 归档解包。PushT 是单个压缩 HDF5 文件，使用 `zstd -d LeWM-Datasets/pusht/pusht_expert_train.h5.zst -o "$env:STABLEWM_HOME/pusht_expert_train.h5"`。核对提取后的相对路径与对应 YAML 的数据集名称一致，例如 Cube 的评测配置使用 `ogbench/cube_single_expert`。[LeWM 使用说明](../le-wm/README.md)
