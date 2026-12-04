"""Generate a figure comparing SPWM and SVPWM linear modulation limits.

Output:
  - docs/figures/foc_svpwm_utilization.png

Usage:
  py -3 scripts/foc_svpwm_utilization_demo.py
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


def main() -> int:
    out = _out_dir()

    vdc = 1.0
    r_hex = 2.0 / 3.0 * vdc
    r_svpwm = vdc / np.sqrt(3.0)
    r_spwm = 0.5 * vdc

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.6))

    # Left: geometric view in alpha-beta plane
    ang = np.deg2rad(np.arange(0, 360, 60))
    pts = np.c_[r_hex * np.cos(ang), r_hex * np.sin(ang)]
    pts = np.vstack([pts, pts[0]])
    ax1.plot(pts[:, 0], pts[:, 1], color="#2c3e50", lw=2.0, label="active-vector hexagon")

    circ = np.linspace(0, 2 * np.pi, 360)
    ax1.plot(r_spwm * np.cos(circ), r_spwm * np.sin(circ),
             color="#3498db", lw=2.0, label=r"SPWM linear limit  $V_{dc}/2$")
    ax1.plot(r_svpwm * np.cos(circ), r_svpwm * np.sin(circ),
             color="#e67e22", lw=2.2, label=r"SVPWM linear limit  $V_{dc}/\sqrt{3}$")

    for k, a in enumerate(ang):
        x, y = r_hex * np.cos(a), r_hex * np.sin(a)
        ax1.annotate("", xy=(x, y), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#7f8c8d", alpha=0.8))
        ax1.text(1.08 * x, 1.08 * y, f"V{k+1}", fontsize=9, color="#555",
                 ha="center", va="center")

    ax1.annotate(
        "", xy=(r_svpwm * np.cos(np.deg2rad(20)), r_svpwm * np.sin(np.deg2rad(20))),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#e67e22"),
    )
    ax1.annotate(
        "", xy=(r_spwm * np.cos(np.deg2rad(-25)), r_spwm * np.sin(np.deg2rad(-25))),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#3498db"),
    )
    ax1.text(0.03, 0.90, "same DC bus,\nSVPWM reaches farther",
             transform=ax1.transAxes, fontsize=9.0, va="top",
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8f9f9", edgecolor="#d5dbdb"))
    ax1.set_title("Reference-vector range in the alpha-beta plane", fontsize=11)
    ax1.set_aspect("equal")
    ax1.set_xlim(-0.88, 0.88)
    ax1.set_ylim(-1.02, 0.96)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.grid(alpha=0.15)
    ax1.legend(loc="lower center", fontsize=8.5, framealpha=0.92)

    # Right: radial comparison
    labels = ["SPWM", "SVPWM"]
    vals = [r_spwm, r_svpwm]
    colors = ["#3498db", "#e67e22"]
    ax2.bar(labels, vals, color=colors, width=0.52)
    uplift = (r_svpwm / r_spwm - 1.0) * 100.0
    ax2.set_ylim(0, 0.72)
    ax2.set_ylabel(r"max linear reference magnitude  $|\vec v^*|/V_{dc}$")
    ax2.set_title("Linear modulation range", fontsize=11)
    ax2.grid(axis="y", alpha=0.2)
    ax2.text(0, r_spwm + 0.015, r"$V_{dc}/2 \approx 0.500\,V_{dc}$", ha="center", color="#1f618d", fontsize=9.5)
    ax2.text(1, r_svpwm + 0.015, r"$V_{dc}/\sqrt{3} \approx 0.577\,V_{dc}$", ha="center", color="#a04000", fontsize=9.5)
    ax2.annotate(
        f"+{uplift:.1f}% usable radius",
        xy=(0.74, r_svpwm),
        xytext=(0.12, 0.65),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
        color="#c0392b",
        fontsize=10.5,
    )
    ax2.text(
        0.06, 0.08,
        "SPWM touches a smaller circle.\n"
        "SVPWM exploits the full hexagon\n"
        "through zero-vector redistribution.",
        transform=ax2.transAxes, fontsize=10,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9f9", edgecolor="#d5dbdb"),
    )

    fig.suptitle("Why SVPWM provides about 15% more linear voltage utilization", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "foc_svpwm_utilization.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    print(f"[ok] wrote {out / 'foc_svpwm_utilization.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
