"""Figure for amplitude-invariant vs power-invariant Clarke normalization.

生成：
  - docs/figures/foc_clarke_invariants.png

用法：
    py -3 scripts/foc_clarke_normalization_demo.py

图中用英文标注，正文负责中文解释，以避免 Matplotlib 默认字体缺 CJK。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _out_dir() -> Path:
    repo = Path(__file__).resolve().parent.parent
    out = repo / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _axis_arrow(ax, angle_deg: float, length: float, color: str, label: str) -> None:
    a = np.deg2rad(angle_deg)
    x, y = length * np.cos(a), length * np.sin(a)
    ax.annotate(
        "", xy=(x, y), xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", lw=1.2, color=color, alpha=0.9),
    )
    ax.text(1.08 * x, 1.08 * y, label, color=color, fontsize=10,
            ha="center", va="center")


def main() -> int:
    out = _out_dir()

    # pick one snapshot of balanced three-phase currents (all three phases clearly non-zero)
    theta_deg = 18.0
    theta = np.deg2rad(theta_deg)
    Im = 1.0
    ia = Im * np.cos(theta)
    ib = Im * np.cos(theta - 2 * np.pi / 3)
    ic = Im * np.cos(theta - 4 * np.pi / 3)

    a = np.exp(1j * 2 * np.pi / 3)
    raw = ia + ib * a + ic * a * a
    amp = (2.0 / 3.0) * raw
    pwr = np.sqrt(2.0 / 3.0) * raw

    fig = plt.figure(figsize=(11.6, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0])

    # ------------------------------------------------------------------
    # Left: vector geometry
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])

    _axis_arrow(ax, 0, 1.25, "#7f8c8d", "A axis")
    _axis_arrow(ax, 120, 1.25, "#7f8c8d", "B axis")
    _axis_arrow(ax, 240, 1.25, "#7f8c8d", "C axis")

    phase_colors = ["#e74c3c", "#27ae60", "#3498db"]
    phase_offsets = [(0.02, -0.14), (0.18, -0.12), (-0.12, 0.14)]
    for (value, angle_deg, color, label), (ox, oy) in zip(
        [
            (ia, 0, phase_colors[0], rf"$i_A={ia:.2f}$"),
            (ib, 120, phase_colors[1], rf"$i_B={ib:.2f}$"),
            (ic, 240, phase_colors[2], rf"$i_C={ic:.2f}$"),
        ],
        phase_offsets,
    ):
        ang = np.deg2rad(angle_deg)
        x, y = value * np.cos(ang), value * np.sin(ang)
        ax.annotate(
            "", xy=(x, y), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", lw=2.0, color=color),
        )
        ax.text(x + ox, y + oy, label, color=color, fontsize=9.5,
                ha="center", va="center")

    # Draw collinear resultant vectors from longest to shortest so all three tips remain visible
    for vec, color, lw in [
        (raw, "#2c3e50", 2.8),
        (pwr, "#8e44ad", 2.4),
        (amp, "#f39c12", 2.2),
    ]:
        ax.annotate(
            "", xy=(vec.real, vec.imag), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", lw=lw, color=color),
        )

    # Leader-line callouts to avoid text overlap
    ax.annotate(
        r"raw sum: $|i_A+i_Ba+i_Ca^2| = \frac{3}{2}I_m$",
        xy=(raw.real, raw.imag),
        xytext=(0.10, 1.16),
        arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.0),
        color="#2c3e50", fontsize=9.5,
    )
    ax.annotate(
        r"power-invariant: $\sqrt{\frac{2}{3}}\,\mathrm{raw}$ ($\approx 1.22\,I_m$)",
        xy=(pwr.real, pwr.imag),
        xytext=(0.25, 0.85),
        arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.0),
        color="#8e44ad", fontsize=9.5,
    )
    ax.annotate(
        r"amplitude-invariant: $\frac{2}{3}\,\mathrm{raw}$ ($= I_m$)",
        xy=(amp.real, amp.imag),
        xytext=(0.35, -0.58),
        arrowprops=dict(arrowstyle="->", color="#d68910", lw=1.0),
        color="#b9770e", fontsize=9.5,
    )

    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_aspect("equal")
    ax.set_xlim(-1.45, 2.05)
    ax.set_ylim(-1.45, 1.45)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        "One balanced-three-phase snapshot on the complex plane\n"
        rf"$I_m=1,\ \theta={theta_deg:.0f}^\circ$",
        fontsize=11,
    )
    ax.grid(alpha=0.15)

    # ------------------------------------------------------------------
    # Right: scale and magnitude comparison
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    labels = ["raw", "amp.\ninv.", "power\ninv."]
    k_vals = [1.0, 2.0 / 3.0, np.sqrt(2.0 / 3.0)]
    mags = [abs(raw), abs(amp), abs(pwr)]
    x = np.arange(len(labels))
    w = 0.34

    ax2.bar(x - w / 2, k_vals, w, color="#95a5a6", label="scale K")
    ax2.bar(x + w / 2, mags, w, color="#5dade2", label=r"resulting $|\vec{i}_s|$")
    ax2.axhline(1.0, color="#c0392b", linestyle="--", lw=1.2,
                label=r"$I_m = 1$")
    ax2.text(1.85, 1.03, r"$I_m$", color="#c0392b", fontsize=10)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 1.7)
    ax2.set_ylabel("normalized value")
    ax2.set_title(
        "Normalization constants and vector magnitudes\n"
        r"raw = $i_A+i_Ba+i_Ca^2$",
        fontsize=11,
    )
    ax2.grid(axis="y", alpha=0.2)
    ax2.legend(fontsize=9, loc="upper right")

    ax2.text(
        0.02, 0.07,
        "raw magnitude = 1.5 Im\n"
        "2/3 makes |is| = Im\n"
        "sqrt(2/3) keeps power inner product",
        transform=ax2.transAxes, fontsize=10,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9f9",
                  edgecolor="#d5dbdb"),
    )

    fig.suptitle(
        "Clarke normalization: raw sum vs amplitude-invariant vs power-invariant",
        fontsize=13, y=0.98,
    )
    fig.tight_layout()
    fig.savefig(out / "foc_clarke_invariants.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    print(f"[ok] wrote {out / 'foc_clarke_invariants.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
