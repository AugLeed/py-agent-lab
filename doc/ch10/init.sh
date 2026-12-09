#!/bin/sh
# 新会话开场先跑它，确认环境可用（教案 10.2.4 上手流程的第 5 步）。
set -e
uv sync
uv run python -m pytest -q
