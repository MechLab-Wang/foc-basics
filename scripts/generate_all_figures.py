"""One-shot generator for all FOC teaching figures (14 PNGs + 5 GIFs).

用法：
    python scripts/generate_all_figures.py
    python scripts/generate_all_figures.py --no-gif   # 仅重新生成 14 张静态 PNG，速度更快
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], cwd: Path) -> int:
    print(f"[run] {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(cwd))


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate all figures for the FOC lecture notes.")
    parser.add_argument(
        "--no-gif",
        action="store_true",
        help="Skip GIF export (only regenerate static PNG figures).",
    )
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    repo = here.parent
    py = sys.executable

    scripts = [
        here / "foc_fundamentals_demo.py",
        here / "foc_clarke_normalization_demo.py",
        here / "foc_torque_geometry_demo.py",
        here / "foc_svpwm_utilization_demo.py",
    ]
    for script in scripts:
        rc = _run([py, str(script)], repo)
        if rc != 0:
            return rc

    if args.no_gif:
        code = (
            "from pathlib import Path; import sys; "
            f"sys.path.insert(0, {str(here)!r}); "
            "import foc_transforms_demo as d; "
            "d.run_batch_export(Path('docs/figures'), png=True, gif=False)"
        )
        rc = _run([py, "-c", code], repo)
    else:
        rc = _run([py, str(here / "foc_transforms_demo.py"), "--batch-save", "docs/figures"], repo)

    if rc != 0:
        return rc

    print("[ok] All figures generated under docs/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
