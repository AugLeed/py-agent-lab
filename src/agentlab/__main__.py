"""命令行入口：uv run python -m agentlab [问题]"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="agentlab",
        description="py-agent-lab：最小 Agent Loop 演示",
    )
    parser.add_argument("question", nargs="?", help="要问 Agent 的问题；不传则运行内置演示")
    args = parser.parse_args()

    from agentlab.demo import ask, run_demo

    if args.question:
        ask(args.question)
    else:
        run_demo()


if __name__ == "__main__":
    main()
