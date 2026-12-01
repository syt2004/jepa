import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT=Path(os.environ.get("LEWM_WORKSPACE", "D:/文档/ChatGPT/JEPA"))
host_cache = Path("C:/Users/yangliuxiang/.codex/visualizations/2026/11/21/01a1fd49-a647-7491-b5f6-3962112723df/lewm-study-cache")
CACHE = Path(os.environ.get("LEWM_STUDY_CACHE", host_cache if host_cache.exists() else HERE))
