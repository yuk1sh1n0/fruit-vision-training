#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LocateAnything 二次定位占位脚本。
后续会读取 hard_cases/gpt_labeled/*.gpt.json 中的 locateanything_queries，调用本地 LocateAnything-3B。
"""
from pathlib import Path
WORKFLOW_DIR = Path(__file__).resolve().parents[1]
print('这是占位脚本：等待确认本地 LocateAnything 调用入口后接入。')
print('模型建议路径: D:/date/models/LocateAnything-3B')
print('环境建议路径: D:/date/eagle_env')
