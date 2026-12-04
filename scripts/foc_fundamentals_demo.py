"""Generate four intuitive teaching figures for FOC electromagnetic fundamentals & waveforms.

生成四张插图（写入 docs/figures/）：
  1. foc_rotating_field_4steps.png  三相绕组在 4 个典型时刻 (0°, 60°, 120°, 180°) 的电流分布与旋转磁场合成
  2. foc_em_rules.png               右手螺旋定则（生磁）、左手定则（受力与切向转矩）、法拉第/楞次定律（反电势落于 q 轴）
  3. foc_svpwm_saddle_wave.png      扇区 I 七段式中心对齐 PWM 开关时序 + Min-Max 零序注入马鞍波
  4. foc_pwm_sampling_deadtime.png  中心对齐 PWM 中点采样滤除纹波 + 死区效应导致的电流过零畸变

运行：
    py -3 scripts/foc_fundamentals_demo.py

图内标注统一用英文，避免不同系统下 Matplotlib 缺 CJK 字体产生方框乱码；中文讲解见正文图注。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle


def _out_dir() -> Path:
    repo = Path(__file__).resolve().parent.parent
    out = repo / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Figure 1: 4-step rotating magnetic field from stationary 3-phase windings
# ---------------------------------------------------------------------------

def _draw_current_dot_cross(ax, x: float, y: float, val: float, color: str, radius: float = 0.105) -> None:
    """Draw conductor cross-section: dot (+) = out of page, cross (-) = into page."""
    alpha = min(1.0, 0.25 + 0.75 * abs(val))
    ax.add_patch(Circle((x, y), radius, facecolor="white", edgecolor=color, lw=1.6, alpha=alpha, zorder=5))
    if abs(val) < 0.08:
        ax.text(x, y, "0", ha="center", va="center", fontsize=8, color="#7f8c8d", zorder=6)
    elif val > 0:
        r_dot = radius * (0.28 + 0.32 * abs(val))
        ax.add_patch(Circle((x, y), r_dot, facecolor=color, edgecolor="none", zorder=6))
    else:
        d = radius * (0.42 + 0.22 * abs(val))
        ax.plot([x - d, x + d], [y - d, y + d], color=color, lw=1.6, zorder=6)
        ax.plot([x - d, x + d], [y + d, y - d], color=color, lw=1.6, zorder=6)


def fig_rotating_field_4steps(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.9))
    angles_deg = [0, 60, 120, 180]

    # Winding coil sides:
    # Phase A magnetic axis along 0 deg -> A+ at -90 deg (dot), A- at +90 deg (cross)
    # Wait: right-hand rule around coil side:
    # If A+ (dot, out of page) is at +90 deg and A- (cross, into page) is at -90 deg,
    # then inside the stator bore, field from top (dot) goes LEFT (-x) and bottom (cross) goes LEFT (-x).
    # So for +B along +x (0 deg): dot at -90 deg (bottom), cross at +90 deg (top)!
    # Let's verify: right hand thumb out of page at (0, -R) -> fingers curl CCW -> at origin (above the wire) B points +x!
    # Right hand thumb into page at (0, +R) -> fingers curl CW -> at origin (below the wire) B points +x!
    # Exact! So for axis angle phi: positive side (dot when i>0) is at phi - 90 deg, negative side at phi + 90 deg.
    phases = [
        ("A", 0.0, "#e74c3c"),
        ("B", 120.0, "#27ae60"),
        ("C", 240.0, "#2980b9"),
    ]

    for ax, wt_deg in zip(axes, angles_deg):
        wt = np.deg2rad(wt_deg)
        ia = np.cos(wt)
        ib = np.cos(wt - 2 * np.pi / 3)
        ic = np.cos(wt - 4 * np.pi / 3)
        currents = [ia, ib, ic]

        # Stator ring
        ax.add_patch(Circle((0, 0), 1.15, facecolor="#f4f6f7", edgecolor="#34495e", lw=1.4, zorder=1))
        ax.add_patch(Circle((0, 0), 0.78, facecolor="white", edgecolor="#95a5a6", lw=1.0, ls="--", zorder=2))

        # Draw 6 coil sides on stator bore
        r_coil = 0.96
        for (name, phi_deg, col), cur in zip(phases, currents):
            a_pos = np.deg2rad(phi_deg - 90.0)
            a_neg = np.deg2rad(phi_deg + 90.0)
            xp, yp = r_coil * np.cos(a_pos), r_coil * np.sin(a_pos)
            xn, yn = r_coil * np.cos(a_neg), r_coil * np.sin(a_neg)
            _draw_current_dot_cross(ax, xp, yp, cur, col)
            _draw_current_dot_cross(ax, xn, yn, -cur, col)
            ax.text(1.30 * np.cos(a_pos), 1.30 * np.sin(a_pos), f"{name}+",
                    color=col, fontsize=8.5, ha="center", va="center", fontweight="bold")
            ax.text(1.30 * np.cos(a_neg), 1.30 * np.sin(a_neg), f"{name}-",
                    color=col, fontsize=8.5, ha="center", va="center")

        # Resultant stator field vector Bs (constant magnitude, rotates CCW by wt)
        bx, by = 0.62 * np.cos(wt), 0.62 * np.sin(wt)
        ax.annotate(
            "", xy=(bx, by), xytext=(-0.35 * np.cos(wt), -0.35 * np.sin(wt)),
            arrowprops=dict(arrowstyle="-|>", lw=2.8, color="#8e44ad"),
            zorder=7,
        )
        # Rotor magnet icon slightly lagging Bs (showing magnetic pull)
        r_lag = wt - np.deg2rad(20.0)
        rx, ry = 0.34 * np.cos(r_lag), 0.34 * np.sin(r_lag)
        ax.plot([-rx, rx], [-ry, ry], color="#7f8c8d", lw=5.0, solid_capstyle="round", alpha=0.45, zorder=4)
        ax.scatter([rx], [ry], c="#e74c3c", s=26, zorder=6)
        ax.scatter([-rx], [-ry], c="#2980b9", s=26, zorder=6)

        ax.text(0.0, -1.55,
                rf"$i_A={ia:+.2f},\ i_B={ib:+.2f},\ i_C={ic:+.2f}$",
                ha="center", va="center", fontsize=8.5, color="#2c3e50")
        ax.set_title(rf"$\omega t = {wt_deg}^\circ$  ($\angle \vec{{B}}_s = {wt_deg}^\circ$)", fontsize=10.5)
        ax.set_xlim(-1.48, 1.48)
        ax.set_ylim(-1.72, 1.48)
        ax.set_aspect("equal")
        ax.axis("off")

    fig.suptitle(
        "Stationary three-phase windings create a smoothly rotating stator field $\\vec{B}_s$\n"
        "(dot = current out of page, cross = current into page; purple arrow = resultant $\\vec{B}_s$)",
        fontsize=11.5, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "foc_rotating_field_4steps.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Three fundamental electromagnetic rules linked to FOC d/q axes
# ---------------------------------------------------------------------------

def fig_em_rules(out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.6))

    # ---- Panel 1: Right-hand grip rule (MMF & field creation) ----
    ax1.set_title("1. Right-Hand Grip Rule\nCurrent $i$ creates magnetic field $\\vec{B}$", fontsize=10.5)
    # Solenoid core
    ax1.add_patch(Rectangle((-0.9, -0.38), 1.8, 0.76, facecolor="#ecf0f1",
                            edgecolor="#7f8c8d", lw=1.2, zorder=1))
    # Top conductors (cross = into page), bottom conductors (dot = out of page) -> B points right (+x)
    for x in np.linspace(-0.7, 0.7, 5):
        _draw_current_dot_cross(ax1, x, 0.48, -1.0, "#e74c3c", radius=0.085)
        _draw_current_dot_cross(ax1, x, -0.48, +1.0, "#e74c3c", radius=0.085)

    # Field lines through core pointing right
    for y in (-0.18, 0.0, 0.18):
        ax1.annotate("", xy=(1.22, y), xytext=(-1.18, y),
                     arrowprops=dict(arrowstyle="-|>", lw=1.8 if y == 0 else 1.2, color="#2980b9"),
                     zorder=3)
    # Return flux arcs outside
    ax1.add_patch(Arc((0, 0.48), 2.35, 1.05, angle=0, theta1=0, theta2=180,
                      color="#2980b9", lw=1.0, ls="--", alpha=0.65))
    ax1.add_patch(Arc((0, -0.48), 2.35, 1.05, angle=0, theta1=180, theta2=360,
                      color="#2980b9", lw=1.0, ls="--", alpha=0.65))

    ax1.text(1.08, 0.28, "N", color="#c0392b", fontsize=12, fontweight="bold", ha="center")
    ax1.text(-1.08, 0.28, "S", color="#2980b9", fontsize=12, fontweight="bold", ha="center")
    ax1.text(0.0, 0.72, "top: current into page (x)", color="#c0392b", fontsize=8.5, ha="center")
    ax1.text(0.0, -0.74, "bottom: current out of page (.)", color="#c0392b", fontsize=8.5, ha="center")
    ax1.text(0.0, -1.26,
             r"Fingers follow $i$ $\Rightarrow$ Thumb gives $\vec{B}$" "\n"
             r"MMF $\mathcal{F} = N i$,  $\Phi = \mathcal{F}/\mathcal{R}$",
             ha="center", va="center", fontsize=9.0, color="#2c3e50",
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8f9f9", edgecolor="#d5dbdb"))
    ax1.set_xlim(-1.45, 1.45)
    ax1.set_ylim(-1.55, 1.25)
    ax1.set_aspect("equal")
    ax1.axis("off")

    # ---- Panel 2: Left-hand rule (Lorentz force -> why q-axis gives max torque) ----
    ax2.set_title("2. Left-Hand Rule (Lorentz Force)\nWhy orthogonal current gives max torque", fontsize=10.5)
    # Rotor circle
    ax2.add_patch(Circle((0, 0), 0.78, facecolor="#f4f6f7", edgecolor="#34495e", lw=1.3, zorder=1))
    # Rotor PM flux along d-axis (+x)
    ax2.annotate("", xy=(0.72, 0), xytext=(-0.55, 0),
                 arrowprops=dict(arrowstyle="-|>", lw=2.4, color="#c0392b"), zorder=3)
    ax2.text(0.86, 0.0, "d-axis\n(N)", color="#c0392b", fontsize=9.0, fontweight="bold", ha="left", va="center")
    ax2.text(-0.92, 0.0, "S", color="#2980b9", fontsize=10.5, fontweight="bold", ha="center", va="center")

    # Conductor at 0 deg (under N pole -> radial B along +x, current out of page -> force upward +y = tangential!)
    _draw_current_dot_cross(ax2, 0.78, 0.0, +1.0, "#27ae60", radius=0.095)
    ax2.annotate("", xy=(0.78, 0.62), xytext=(0.78, 0.12),
                 arrowprops=dict(arrowstyle="-|>", lw=2.4, color="#27ae60"), zorder=6)
    ax2.text(0.86, 0.56, r"$\vec{F}_{\mathrm{tan}}$ (max" "\ntorque arm)", color="#1e8449", fontsize=8.5, ha="left")

    # Conductor at +90 deg (on q-axis -> B is nearly tangential; force is radial -> zero torque arm!)
    _draw_current_dot_cross(ax2, 0.0, 0.78, +1.0, "#7f8c8d", radius=0.09)
    ax2.annotate("", xy=(0.0, 1.18), xytext=(0.0, 0.89),
                 arrowprops=dict(arrowstyle="-|>", lw=1.8, ls="--", color="#7f8c8d"), zorder=6)
    ax2.text(0.10, 1.08, "radial force\n(zero torque)", color="#555", fontsize=8.2, ha="left")

    # Rotation cue
    rot = Arc((0, 0), 1.05, 1.05, angle=0, theta1=115, theta2=160, color="#27ae60", lw=1.4)
    ax2.add_patch(rot)
    ax2.text(-0.55, 0.58, "torque", color="#1e8449", fontsize=8.5, style="italic")

    ax2.text(0.0, -1.26,
             r"$d\vec{F} = i\,d\vec{\ell}\times\vec{B}$" "\n"
             r"In $dq$ frame: $T_e = \frac{3}{2}p\,\psi_f i_q$ (SPM)",
             ha="center", va="center", fontsize=9.0, color="#2c3e50",
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8f9f9", edgecolor="#d5dbdb"))
    ax2.set_xlim(-1.25, 1.58)
    ax2.set_ylim(-1.55, 1.32)
    ax2.set_aspect("equal")
    ax2.axis("off")

    # ---- Panel 3: Faraday & Lenz law (Back-EMF = -dpsi/dt lies on q-axis) ----
    ax3.set_title("3. Faraday & Lenz Law\nRotating flux induces q-axis back-EMF", fontsize=10.5)
    th = np.linspace(0, 2 * np.pi, 300)
    psi_a = np.cos(th)
    emf_a = np.sin(th)  # -d(cos(wt))/dt = +w * sin(wt)

    ax3.plot(np.rad2deg(th), psi_a, color="#c0392b", lw=2.0, label=r"Flux $\psi_A = \psi_f \cos\theta_e$")
    ax3.plot(np.rad2deg(th), emf_a, color="#2980b9", lw=2.0, ls="--",
             label=r"Back-EMF $e_A = -\frac{d\psi_A}{dt} = \omega_e\psi_f\sin\theta_e$")
    ax3.axhline(0, color="k", lw=0.5)
    ax3.axvline(90, color="#7f8c8d", lw=0.8, ls=":")
    ax3.annotate(
        "90° phase shift\n(maps to q-axis!)",
        xy=(90, 1.0), xytext=(155, 0.78),
        arrowprops=dict(arrowstyle="->", color="#2980b9", lw=1.1),
        color="#1f618d", fontsize=8.8,
    )
    ax3.set_xlim(0, 360)
    ax3.set_ylim(-1.45, 1.45)
    ax3.set_xticks([0, 90, 180, 270, 360])
    ax3.set_xticklabels(["0°", "90°", "180°", "270°", "360°"])
    ax3.set_xlabel(r"Electrical angle $\theta_e$")
    ax3.set_ylabel("Normalized amplitude")
    ax3.grid(alpha=0.25)
    ax3.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "foc_em_rules.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: 7-segment SVPWM switching pattern + Min-Max saddle wave
# ---------------------------------------------------------------------------

def fig_svpwm_saddle_wave(out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # ---- Left: 7-segment symmetric switching in Sector I ----
    # Let T0=0.28, T1=0.40, T2=0.32 (sum = 1.00 Ts)
    t0, t1, t2 = 0.28, 0.40, 0.32
    # Segment boundaries across [0, 1] Ts
    edges = np.cumsum([0.0, t0 / 4, t1 / 2, t2 / 2, t0 / 2, t2 / 2, t1 / 2, t0 / 4])
    # Switching states: V0(000), V1(100), V2(110), V7(111), V2(110), V1(100), V0(000)
    sa = [0, 1, 1, 1, 1, 1, 0]
    sb = [0, 0, 1, 1, 1, 0, 0]
    sc = [0, 0, 0, 1, 0, 0, 0]
    vec_names = ["V0\n(000)", "V1\n(100)", "V2\n(110)", "V7\n(111)", "V2\n(110)", "V1\n(100)", "V0\n(000)"]
    seg_lens = ["T0/4", "T1/2", "T2/2", "T0/2", "T2/2", "T1/2", "T0/4"]

    # Plot 3 gate signals stacked vertically
    offsets = [2.6, 1.4, 0.2]
    colors = ["#e74c3c", "#27ae60", "#2980b9"]
    names = ["$S_A$", "$S_B$", "$S_C$"]
    for y0, sig, col, nm in zip(offsets, (sa, sb, sc), colors, names):
        xs, ys = [], []
        for k in range(7):
            xs.extend([edges[k], edges[k + 1]])
            ys.extend([y0 + 0.75 * sig[k], y0 + 0.75 * sig[k]])
        ax1.plot(xs, ys, color=col, lw=2.2)
        ax1.fill_between(xs, y0, ys, color=col, alpha=0.14)
        ax1.text(-0.04, y0 + 0.35, nm, color=col, fontsize=11, fontweight="bold", ha="right", va="center")

    # Vertical dashed lines & segment annotations
    for e in edges:
        ax1.axvline(e, color="#95a5a6", lw=0.8, ls=":", zorder=1)
    for k in range(7):
        xm = 0.5 * (edges[k] + edges[k + 1])
        ax1.text(xm, 3.62, vec_names[k], ha="center", va="bottom", fontsize=8.0, color="#2c3e50")
        ax1.text(xm, -0.18, seg_lens[k], ha="center", va="top", fontsize=8.0, color="#555")

    ax1.set_xlim(-0.09, 1.03)
    ax1.set_ylim(-0.55, 4.18)
    ax1.set_xticks([0.0, 0.5, 1.0])
    ax1.set_xticklabels(["0", r"$T_s/2$", r"$T_s$"])
    ax1.set_yticks([])
    ax1.set_xlabel("Time within one PWM period (Sector I)")
    ax1.set_title("7-segment symmetric SVPWM: only one leg switches per transition", fontsize=10.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_visible(False)

    # ---- Right: Min-Max zero-sequence injection (saddle wave) ----
    th = np.linspace(0, 2 * np.pi, 600)
    # Normalized sinusoidal reference at SVPWM linear limit: peak = 1/sqrt(3) * Vdc
    # Show normalized to Vdc/2 so SPWM limit = +-1.0, SVPWM allows reference amplitude 2/sqrt(3) = 1.155
    amp = 2.0 / np.sqrt(3.0)
    va = amp * np.sin(th)
    vb = amp * np.sin(th - 2 * np.pi / 3)
    vc = amp * np.sin(th - 4 * np.pi / 3)
    vmax = np.maximum(np.maximum(va, vb), vc)
    vmin = np.minimum(np.minimum(va, vb), vc)
    voff = -0.5 * (vmax + vmin)
    vpwm_a = va + voff

    deg = np.rad2deg(th)
    ax2.plot(deg, va, color="#3498db", lw=1.7, ls="--", label=r"Original sine $v_A^*$ (peak = $1.155\cdot\frac{V_{dc}}{2}$)")
    ax2.plot(deg, voff, color="#7f8c8d", lw=1.4, ls=":", label=r"Zero-seq. offset $v_{\mathrm{off}} = -\frac{1}{2}(v_{\max}+v_{\min})$")
    ax2.plot(deg, vpwm_a, color="#e67e22", lw=2.4, label=r"Saddle wave $v_{\mathrm{pwm},A} = v_A^* + v_{\mathrm{off}}$")

    ax2.axhline(1.0, color="#c0392b", lw=1.1, ls="-.", alpha=0.8)
    ax2.axhline(-1.0, color="#c0392b", lw=1.1, ls="-.", alpha=0.8)
    ax2.text(355, 1.04, r"Carrier limit $+V_{dc}/2$", color="#c0392b", fontsize=8.5, ha="right")

    ax2.annotate(
        "Peak pushed down\nfrom 1.155 to 1.00!",
        xy=(90, 0.866), xytext=(125, 1.18),
        arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.1),
        color="#a04000", fontsize=8.8,
    )

    ax2.set_xlim(0, 360)
    ax2.set_ylim(-1.42, 1.45)
    ax2.set_xticks([0, 90, 180, 270, 360])
    ax2.set_xticklabels(["0°", "90°", "180°", "270°", "360°"])
    ax2.set_xlabel(r"Electrical angle $\theta_e$")
    ax2.set_ylabel(r"Normalized voltage (unit: $V_{dc}/2$)")
    ax2.set_title("Min-Max zero-sequence injection: why a saddle wave boosts bus utilization", fontsize=10.5)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "foc_svpwm_saddle_wave.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Center-aligned ADC sampling & dead-time zero-crossing distortion
# ---------------------------------------------------------------------------

def fig_pwm_sampling_deadtime(out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # ---- Left: Center-aligned PWM current ripple & midpoint sampling ----
    # Two PWM periods [0, 2] Ts
    # Carrier triangle: 0 -> 1 -> 0 -> 1 -> 0
    # Average current rises gently, superimposed symmetric triangular ripple
    t = np.linspace(0.0, 2.0, 1000)
    i_avg = 4.0 + 0.35 * t
    # Symmetric triangular ripple with zero crossings at 0, 0.5, 1.0, 1.5, 2.0!
    # Switching occurs around 0.25, 0.75, 1.25, 1.75
    phase = (t % 1.0)
    ripple = np.where(
        phase < 0.25, -0.55 * (phase / 0.25),
        np.where(phase < 0.75, -0.55 + 1.10 * ((phase - 0.25) / 0.50),
                 0.55 - 0.55 * ((phase - 0.75) / 0.25))
    )
    i_real = i_avg + ripple

    # Shaded switching noise zones
    for sw in (0.25, 0.75, 1.25, 1.75):
        ax1.axvspan(sw - 0.04, sw + 0.04, color="#e74c3c", alpha=0.14)
    ax1.text(0.25, 3.12, "switching\nnoise", color="#c0392b", fontsize=8.0, ha="center")

    ax1.plot(t, i_avg, color="#7f8c8d", lw=1.6, ls="--", label="True average phase current")
    ax1.plot(t, i_real, color="#2980b9", lw=2.0, label="Actual current (with PWM ripple)")

    # Midpoint / valley sample points (V0 at 0, 1, 2; V7 at 0.5, 1.5)
    t_v0 = np.array([0.0, 1.0, 2.0])
    t_v7 = np.array([0.5, 1.5])
    ax1.scatter(t_v0, 4.0 + 0.35 * t_v0, color="#27ae60", s=65, zorder=6,
                label=r"Sample at $V_0$ valley (equals average)")
    ax1.scatter(t_v7, 4.0 + 0.35 * t_v7, color="#f39c12", marker="D", s=50, zorder=6,
                label=r"Sample at $V_7$ peak (equals average)")

    ax1.set_xlim(-0.08, 2.08)
    ax1.set_ylim(2.95, 5.55)
    ax1.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax1.set_xticklabels(["0\n($V_0$)", r"$0.5T_s$" "\n($V_7$)", r"$T_s$" "\n($V_0$)",
                         r"$1.5T_s$" "\n($V_7$)", r"$2T_s$" "\n($V_0$)"])
    ax1.set_xlabel("PWM timeline (center-aligned)")
    ax1.set_ylabel("Phase current (A)")
    ax1.set_title("Center-aligned PWM: sampling at zero-vector center removes ripple", fontsize=10.2)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    # ---- Right: Dead-time voltage error & current zero-crossing clamping ----
    th = np.linspace(0, 2 * np.pi, 600)
    deg = np.rad2deg(th)
    i_ideal = np.sin(th)
    # Typical zero-crossing clamping distortion caused by dead-time square-wave voltage error
    dv_err = -0.22 * np.sign(i_ideal)
    # Approximate distorted current: flattened near zero crossings + slight 5th/7th harmonic
    i_dist = np.where(
        np.abs(i_ideal) < 0.16,
        0.25 * i_ideal,
        i_ideal - 0.12 * np.sign(i_ideal) + 0.03 * np.sin(5 * th),
    )

    ax2.plot(deg, i_ideal, color="#2980b9", lw=1.8, ls="--", label="Ideal sinusoidal current")
    ax2.plot(deg, i_dist, color="#c0392b", lw=2.2, label="Distorted current (with dead-time)")
    ax2.plot(deg, dv_err, color="#8e44ad", lw=1.3, ls=":", label=r"Dead-time voltage error $\Delta V \propto -\mathrm{sgn}(i)$")
    ax2.axhline(0, color="k", lw=0.5)

    ax2.annotate(
        "Zero-crossing\nclamping plateau",
        xy=(180, 0.0), xytext=(205, 0.42),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
        color="#c0392b", fontsize=9.0,
    )

    ax2.set_xlim(0, 360)
    ax2.set_ylim(-1.25, 1.25)
    ax2.set_xticks([0, 90, 180, 270, 360])
    ax2.set_xticklabels(["0°", "90°", "180°", "270°", "360°"])
    ax2.set_xlabel(r"Electrical angle $\theta_e$")
    ax2.set_ylabel("Normalized amplitude")
    ax2.set_title("Dead-time effect: opposite voltage error clamps current near zero", fontsize=10.2)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "foc_pwm_sampling_deadtime.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    out = _out_dir()
    fig_rotating_field_4steps(out)
    fig_em_rules(out)
    fig_svpwm_saddle_wave(out)
    fig_pwm_sampling_deadtime(out)
    print(f"[ok] 4 fundamental figures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
