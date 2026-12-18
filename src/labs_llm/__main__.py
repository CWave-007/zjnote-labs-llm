"""labs_llm 命令行入口：仅提供 `--selftest`（不联网、不写库）。"""
from __future__ import annotations

import sys

from labs_llm import __version__


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ("--selftest", "-s"):
        print("用法: python -m labs_llm --selftest")
        return 2
    print(f"labs_llm {__version__} 自检")
    import tempfile, pathlib
    from labs_core.config import load_settings
    from labs_llm import budget
    with tempfile.TemporaryDirectory() as td:
        s = load_settings(root=pathlib.Path(td))
        b = budget.Budget(s) if hasattr(budget, "Budget") else None
        print(f"  预算模块={budget.__name__} 接口={[x for x in dir(budget) if not x.startswith('_')][:6]}")
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
