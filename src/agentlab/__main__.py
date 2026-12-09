"""命令行入口：uv run python -m agentlab [问题]"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="agentlab",
        description="py-agent-lab：第 10 章 子代理 + Harness + Skills + MCP + Agent Loop",
    )
    parser.add_argument("question", nargs="?", help="要问模型的问题；不传则运行内置演示")
    args = parser.parse_args()

    from agentlab.demo import chat, run_demo
    from agentlab.kernel.model import model_from_env

    if args.question:
        chat(model_from_env(), args.question)
    else:
        run_demo()


if __name__ == "__main__":
    main()
