"""Figures for the torque-from-vectors & SPM-vs-IPM sections.

生成三张图（写入 docs/figures/）：
  - foc_torque_geometry.png   d-q 平面上 ψ_f、i_s 矢量与 i_d/i_q 分解，以及
                              平行四边形面积 ∝ 转矩的几何直觉。
  - foc_spm_vs_ipm.png        SPM（表贴）与 IPM（内置/凸极）转子截面示意，
                              以及气隙磁路在 d / q 方向的对称性差异。
  - foc_torque_vs_gamma.png   在 |i_s| 固定时，改变电流超前角 γ，SPM 与
                              IPM 的转矩-角度曲线及 MTPA 最优点。

运行：
    py -3 scripts/foc_torque_geometry_demo.py

所有标注用英文以避免 Matplotlib 默认字体缺 CJK 字形（与
`foc_transforms_demo.py` 的约定一致）。中文解释写在配文里。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Polygon, Rectangle, Wedge


def _out_dir() -> Path:
    repo = Path(__file__).resolve().parent.parent
    out = repo / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Figure 1: geometric view of T_e = (3/2) p ψ_f × i_s on the dq plane.
# ---------------------------------------------------------------------------

def fig_torque_geometry(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.4))

    psi_mag = 1.6
    ax.annotate(
        "", xy=(psi_mag, 0), xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", lw=2.4, color="#c0392b"),
    )
    ax.text(psi_mag + 0.05, 0.05, r"$\vec{\psi}_f$ (on d-axis)",
            color="#c0392b", fontsize=13)

    gamma_deg = 35.0
    gamma = np.deg2rad(gamma_deg)
    is_mag = 1.5
    id_val = -is_mag * np.sin(gamma)
    iq_val = is_mag * np.cos(gamma)
    ax.annotate(
        "", xy=(id_val, iq_val), xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", lw=2.4, color="#2980b9"),
    )
    ax.text(id_val - 0.08, iq_val + 0.08, r"$\vec{i}_s$",
            color="#2980b9", fontsize=15, ha="right")

    ax.plot([id_val, id_val], [0, iq_val], "--", color="#7f8c8d", lw=1.0)
    ax.plot([0, id_val], [iq_val, iq_val], "--", color="#7f8c8d", lw=1.0)
    ax.text(id_val, -0.14, rf"$i_d={id_val:.2f}$",
            ha="center", color="#34495e", fontsize=11)
    ax.text(0.06, iq_val + 0.04, rf"$i_q={iq_val:.2f}$",
            ha="left", va="bottom", color="#34495e", fontsize=11)

    parallelogram = Polygon(
        [[0, 0], [psi_mag, 0], [psi_mag + id_val, iq_val], [id_val, iq_val]],
        closed=True, facecolor="#f1c40f", alpha=0.25, edgecolor="#b7950b",
    )
    ax.add_patch(parallelogram)
    ax.text(
        psi_mag * 0.52 + id_val * 0.45, iq_val * 0.50,
        "Area  $\\propto$  $|\\vec{\\psi}_f \\times \\vec{i}_s|$\n"
        "$\\Rightarrow$ torque magnitude",
        ha="center", va="center", fontsize=10, color="#6e4b0a",
    )

    # gamma is measured CCW from the +q axis (90 deg) toward the -d axis (90 + gamma)
    arc = Arc((0, 0), 0.65, 0.65, angle=0,
              theta1=90.0, theta2=90.0 + gamma_deg, color="#8e44ad", lw=2.0)
    ax.add_patch(arc)
    mid_ang = np.deg2rad(90.0 + 0.45 * gamma_deg)
    ax.text(0.56 * np.cos(mid_ang), 0.56 * np.sin(mid_ang) + 0.04,
            rf"$\gamma={gamma_deg:.0f}^\circ$",
            color="#8e44ad", fontsize=12, ha="center", va="bottom")

    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.text(2.15, -0.11, "d axis", fontsize=11, ha="center")
    ax.text(0.06, 1.82, "q axis", fontsize=11, ha="left")

    ax.set_xlim(-1.30, 2.45)
    ax.set_ylim(-0.35, 1.95)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        "Torque as the cross product of rotor flux and stator current\n"
        r"$T_e = \frac{3}{2}\,p\,|\vec{\psi}_f \times \vec{i}_s| "
        r"= \frac{3}{2}\,p\,\psi_f\, i_q$   (for $L_d=L_q$)",
        fontsize=12,
    )
    ax.grid(alpha=0.15)

    fig.tight_layout()
    fig.savefig(out_dir / "foc_torque_geometry.png", dpi=140,
                bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: SPM vs IPM rotor cross-section (schematic, not CAD-faithful).
# ---------------------------------------------------------------------------

def _draw_stator(ax):
    ax.add_patch(Circle((0, 0), 1.0, facecolor="#ecf0f1",
                        edgecolor="#34495e", lw=1.2))
    ax.add_patch(Circle((0, 0), 0.9, facecolor="white",
                        edgecolor="#95a5a6", lw=1.0, linestyle="--"))
    for k in range(12):
        a = np.deg2rad(k * 30)
        r0, r1 = 0.9, 1.0
        ax.plot([r0 * np.cos(a), r1 * np.cos(a)],
                [r0 * np.sin(a), r1 * np.sin(a)],
                color="#95a5a6", lw=0.8)


def fig_spm_vs_ipm(out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.6))

    # ---- SPM ----
    _draw_stator(ax1)
    ax1.add_patch(Circle((0, 0), 0.68, facecolor="#d5dbdb",
                         edgecolor="black", lw=1.0))
    for a_deg, color, label in [
        (0,   "#e74c3c", "N"),
        (90,  "#3498db", "S"),
        (180, "#e74c3c", "N"),
        (270, "#3498db", "S"),
    ]:
        wedge = Wedge(center=(0, 0), r=0.84, theta1=a_deg - 22,
                      theta2=a_deg + 22, width=0.16,
                      facecolor=color, edgecolor="black", lw=1.0)
        ax1.add_patch(wedge)
        a = np.deg2rad(a_deg)
        ax1.text(0.75 * np.cos(a), 0.75 * np.sin(a),
                 label, ha="center", va="center",
                 color="white", fontsize=12, fontweight="bold")

    # For a 4-pole (p=2) rotor, 90 deg electrical corresponds to 45 deg mechanical:
    # d-axis points along the N-pole center (0 deg mech), q-axis lies midway between N and S (45 deg mech).
    q_ang = np.deg2rad(45.0)
    ax1.annotate("", xy=(0.86, 0), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#c0392b"))
    ax1.text(0.90, -0.09, "d (0° elec.)", color="#c0392b", fontsize=9.5,
             fontweight="bold", ha="left", va="top")
    ax1.annotate("", xy=(0.86 * np.cos(q_ang), 0.86 * np.sin(q_ang)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#27ae60"))
    ax1.text(0.90 * np.cos(q_ang), 0.90 * np.sin(q_ang) + 0.04,
             "q (90° elec.\n= 45° mech.)", color="#27ae60", fontsize=9.0,
             fontweight="bold", ha="left", va="bottom")

    ax1.set_xlim(-1.25, 1.45)
    ax1.set_ylim(-1.42, 1.28)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("SPM  (Surface-mounted PM, 4-pole)\n"
                  r"magnets on rotor surface   $\Rightarrow$   $L_d \approx L_q$",
                  fontsize=11)
    ax1.text(0, -1.28,
             "d / q effective air-gap reluctance is nearly uniform\n"
             "no reluctance torque",
             ha="center", fontsize=9.5, color="#555")

    # ---- IPM ----
    _draw_stator(ax2)
    ax2.add_patch(Circle((0, 0), 0.82, facecolor="#d5dbdb",
                         edgecolor="black", lw=1.0))
    for a_deg, color, label in [
        (0,   "#e74c3c", "N"),
        (90,  "#3498db", "S"),
        (180, "#e74c3c", "N"),
        (270, "#3498db", "S"),
    ]:
        a = np.deg2rad(a_deg)
        # Buried tangential/V-shaped magnet pair blocking the d-axis path, leaving q-axis (45 deg mech) pure iron
        for side in (-1, 1):
            cx = 0.50 * np.cos(a) - 0.16 * side * np.sin(a)
            cy = 0.50 * np.sin(a) + 0.16 * side * np.cos(a)
            rect = Rectangle((cx - 0.055, cy - 0.145), 0.11, 0.29,
                             angle=a_deg + 16 * side,
                             rotation_point="center",
                             facecolor=color, edgecolor="black", lw=0.9)
            ax2.add_patch(rect)
        ax2.text(0.69 * np.cos(a), 0.69 * np.sin(a),
                 label, ha="center", va="center",
                 color="#2c3e50", fontsize=10.5, fontweight="bold")

    ax2.annotate("", xy=(0.86, 0), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#c0392b"))
    ax2.text(0.90, -0.09, "d (crosses\nmagnet)",
             color="#c0392b", fontsize=9.0, fontweight="bold", ha="left", va="top")
    ax2.annotate("", xy=(0.86 * np.cos(q_ang), 0.86 * np.sin(q_ang)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#27ae60"))
    ax2.text(0.90 * np.cos(q_ang), 0.90 * np.sin(q_ang) + 0.04,
             "q (iron path,\n45° mech.)",
             color="#27ae60", fontsize=9.0, fontweight="bold", ha="left", va="bottom")

    ax2.set_xlim(-1.25, 1.45)
    ax2.set_ylim(-1.42, 1.28)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title("IPM  (Interior PM / salient, 4-pole)\n"
                  r"buried magnets  $\Rightarrow$  $L_d < L_q$",
                  fontsize=11)
    ax2.text(0, -1.28,
             "d-axis crosses low-$\\mu_r$ magnets; q-axis runs through iron\n"
             "$\\Rightarrow$ $L_q > L_d$, reluctance torque available",
             ha="center", fontsize=9.5, color="#555")

    fig.tight_layout()
    fig.savefig(out_dir / "foc_spm_vs_ipm.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: T_e vs current advance angle γ, SPM vs IPM, with MTPA point.
# ---------------------------------------------------------------------------

def fig_torque_vs_gamma(out_dir: Path) -> None:
    p = 4
    psi_f = 0.15
    is_mag = 10.0

    gamma_deg = np.linspace(-20, 90, 500)
    g = np.deg2rad(gamma_deg)
    id_arr = -is_mag * np.sin(g)
    iq_arr = is_mag * np.cos(g)

    Ld_spm = Lq_spm = 3.0e-3
    Te_spm = 1.5 * p * (psi_f * iq_arr + (Ld_spm - Lq_spm) * id_arr * iq_arr)

    Ld_ipm = 2.5e-3
    Lq_ipm = 5.5e-3
    Te_ipm_mag = 1.5 * p * psi_f * iq_arr
    Te_ipm_rel = 1.5 * p * (Ld_ipm - Lq_ipm) * id_arr * iq_arr
    Te_ipm = Te_ipm_mag + Te_ipm_rel

    idx_mtpa = int(np.argmax(Te_ipm))

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(gamma_deg, Te_spm, color="#2980b9", lw=2.0,
            label=r"SPM: $L_d=L_q$  (magnet term only)")
    ax.plot(gamma_deg, Te_ipm, color="#c0392b", lw=2.0,
            label=r"IPM: $L_d<L_q$  (magnet + reluctance)")
    ax.plot(gamma_deg, Te_ipm_mag, color="#e74c3c", lw=1.0, linestyle="--",
            label=r"  IPM magnet part  $\frac{3}{2}p\,\psi_f i_q$")
    ax.plot(gamma_deg, Te_ipm_rel, color="#e74c3c", lw=1.0, linestyle=":",
            label=r"  IPM reluctance part  $\frac{3}{2}p(L_d-L_q) i_d i_q$")

    ax.axvline(gamma_deg[idx_mtpa], color="#c0392b", alpha=0.3)
    ax.annotate(
        f"MTPA $\\approx$ {gamma_deg[idx_mtpa]:.1f}° ({Te_ipm[idx_mtpa]:.2f} N·m)",
        xy=(gamma_deg[idx_mtpa], Te_ipm[idx_mtpa]),
        xytext=(gamma_deg[idx_mtpa] + 10, Te_ipm[idx_mtpa] + 0.45),
        arrowprops=dict(arrowstyle="->", color="#c0392b"),
        color="#c0392b", fontsize=10.5,
    )

    idx0 = int(np.argmin(np.abs(gamma_deg - 0)))
    ax.axvline(0, color="black", alpha=0.25, linestyle=":")
    ax.plot([0], [Te_spm[idx0]], "o", color="#2980b9")
    ax.annotate(
        f"$\\gamma=0$: $i_d=0$, $T_e={Te_spm[idx0]:.2f}$ N·m",
        xy=(0, Te_spm[idx0]),
        xytext=(-19, Te_spm[idx0] - 1.3),
        arrowprops=dict(arrowstyle="->", color="#2980b9"),
        color="#2980b9", fontsize=10,
    )

    ax.set_xlabel(r"current advance angle $\gamma$ (deg, from q-axis)")
    ax.set_ylabel(r"electromagnetic torque $T_e$ (N·m)")
    ax.set_title(
        r"Torque vs current-angle at fixed $|\vec{i}_s|$"
        f"  ($|i_s|$ = {is_mag:.0f} A, p = {p}, "
        rf"$\psi_f$ = {psi_f:.2f} Wb)"
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_xlim(-22, 92)
    ax.set_ylim(-1.0, 10.4)

    fig.tight_layout()
    fig.savefig(out_dir / "foc_torque_vs_gamma.png", dpi=140,
                bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    out = _out_dir()
    fig_torque_geometry(out)
    fig_spm_vs_ipm(out)
    fig_torque_vs_gamma(out)
    print(f"[ok] figures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
