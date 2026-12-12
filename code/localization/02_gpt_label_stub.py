#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPT 视觉标注占位脚本。
当前不自动调用外部 GPT API；用于说明输入输出格式。
后续确认接口后，把 pending/*.jpg 转成 gpt_labeled/*.gpt.json。
"""
from pathlib import Path
import json, time, shutil

WORKFLOW_DIR = Path(__file__).resolve().parents[1]
PENDING = WORKFLOW_DIR/'hard_cases'/'pending'
OUT = WORKFLOW_DIR/'hard_cases'/'gpt_labeled'
OUT.mkdir(parents=True, exist_ok=True)

print('这是占位脚本：需要接入 GPT-5.5 视觉接口后才能自动标注。')
print('待处理 fail json 数量:', len(list(PENDING.glob('*.fail.json'))))
print('输出格式参考 configs/gpt_prompt_template.txt 和工作流 md 文档。')
