#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FOC coordinate transforms and SVPWM teaching demo (NumPy + Matplotlib).

Matches `docs/theory_foc_svpwm_flux_weakening.md` (amplitude-invariant convention, K = 2/3):
  - Clarke: i_alpha = (2/3)*(i_a - 0.5*i_b - 0.5*i_c)
            i_beta  = (2/3)*(sqrt(3)/2)*(i_b - i_c)
            (reduces to i_alpha = i_a, i_beta = (i_a + 2*i_b)/sqrt(3) when i_a+i_b+i_c=0)
  - Park:   i_d = i_alpha*cos(theta) + i_beta*sin(theta)
            i_q = -i_alpha*sin(theta) + i_beta*cos(theta)

Requires: numpy, matplotlib; for GIF export also: pip install pillow

  python scripts/foc_transforms_demo.py              # GUI: sliders + radio (UI strings in English)
  python scripts/foc_transforms_demo.py --batch-save docs/figures
  python scripts/foc_transforms_demo.py --static
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import widgets as mpl_widgets
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Arc

try:
    import PIL  # noqa: F401

    _HAS_PILLOW = True
except ImportError:
    _HAS_PILLOW = False


@dataclass
class DemoParams:
    """动画 / GIF 共用参数（运行时长、电气周期、采样与 SVPWM 指令）。"""

    duration_s: float = 2.0
    """动画覆盖的仿真时间长度 (s)，帧数约等于 duration_s * fps。"""
    period_s: float = 0.5
    """基波一个电气周期 T (s)，角频率 omega = 2*pi/T。"""
    fps: int = 15
    """显示与 GIF 帧率；帧数 nframes = round(duration_s * fps)，并限制在合理范围。"""
    i_amp: float = 1.0
    """三相电流幅值 (pu)。"""
    vdc: float = 48.0
    svpwm_ts: float = 100e-6
    vd_ref: float = -5.0
    vq_ref: float = 14.0
    field_hz: float = 25.0
    """逆 Park 时 dq 电压矢量相对定子旋转的电气频率 (Hz)，用于 SVPWM 轨迹动画。"""


def _nframes(cfg: DemoParams) -> int:
    n = int(round(cfg.duration_s * float(cfg.fps)))
    return max(8, min(1200, n))


def _omega_elec(cfg: DemoParams) -> float:
    return 2.0 * np.pi / max(cfg.period_s, 1e-9)


# ---------------------------------------------------------------------------
# Clarke / Park（与理论文档一致）
# ---------------------------------------------------------------------------


def clarke(ia: np.ndarray, ib: np.ndarray, ic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """三相电流 -> 静止 alpha-beta（等幅值 K=2/3 完整形式，天然滤除零序分量）。"""
    i_alpha = (2.0 / 3.0) * (ia - 0.5 * ib - 0.5 * ic)
    i_beta = (2.0 / 3.0) * (np.sqrt(3.0) / 2.0) * (ib - ic)
    return i_alpha, i_beta


def park(
    i_alpha: np.ndarray, i_beta: np.ndarray, theta_e: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """静止 alpha-beta -> 同步旋转 dq（theta_e 为电角度，弧度）。"""
    c = np.cos(theta_e)
    s = np.sin(theta_e)
    id_ = i_alpha * c + i_beta * s
    iq = -i_alpha * s + i_beta * c
    return id_, iq


def inv_park(
    vd: np.ndarray, vq: np.ndarray, theta_e: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """dq -> alpha-beta（逆 Park，用于电压指令送 SVPWM）。"""
    c = np.cos(theta_e)
    s = np.sin(theta_e)
    v_alpha = vd * c - vq * s
    v_beta = vd * s + vq * c
    return v_alpha, v_beta


# ---------------------------------------------------------------------------
# SVPWM：六矢量顶点 + 相邻矢量伏秒平衡（2x2 求解 T1, T2）
# ---------------------------------------------------------------------------


def space_vector_vertex(k: int, vdc: float) -> np.ndarray:
    """
    两电平逆变器第 k 个非零基本空间矢量（k=0..5），在 alpha-beta 平面。
    采用常见约定：|V_k| = (2/3)*Vdc，方向角 k*pi/3。
    """
    ang = k * np.pi / 3.0
    mag = (2.0 / 3.0) * vdc
    return np.array([mag * np.cos(ang), mag * np.sin(ang)])


def svpwm_times(
    v_alpha: float,
    v_beta: float,
    vdc: float,
    ts: float,
) -> tuple[int, float, float, float]:
    """
    对单个目标电压矢量 (v_alpha, v_beta) 计算扇区与作用时间 T1,T2,T0。

    返回: (sector_index_0_based, T1, T2, T0)，其中 sector 为 0..5，
    使用相邻矢量 V_sector 与 V_{sector+1}。
    """
    phi = float(np.arctan2(v_beta, v_alpha))
    phi = np.mod(phi, 2.0 * np.pi)
    sector = int(phi // (np.pi / 3.0))
    if sector >= 6:
        sector = 5

    v1 = space_vector_vertex(sector, vdc)
    v2 = space_vector_vertex((sector + 1) % 6, vdc)
    target = np.array([v_alpha, v_beta], dtype=float) * ts
    # 解 [v1 v2] @ [T1, T2]^T = target
    mat = np.column_stack([v1, v2])
    det = np.linalg.det(mat)
    if abs(det) < 1e-12:
        return sector, 0.0, 0.0, ts
    t1, t2 = np.linalg.solve(mat, target)
    if t1 < 0.0 or t2 < 0.0:
        # 数值边界：强制非负并重新分配零矢量
        t1 = max(0.0, t1)
        t2 = max(0.0, t2)
    if t1 + t2 > ts:
        scale = ts / (t1 + t2)
        t1 *= scale
        t2 *= scale
    t0 = max(0.0, ts - t1 - t2)
    return sector, float(t1), float(t2), float(t0)


def balanced_three_phase(amplitude: float, omega: float, t: np.ndarray, phase0: float = 0.0):
    """对称正序三相正弦电流 i_a, i_b, i_c。"""
    ang = omega * t + phase0
    ia = amplitude * np.cos(ang)
    ib = amplitude * np.cos(ang - 2.0 * np.pi / 3.0)
    ic = amplitude * np.cos(ang + 2.0 * np.pi / 3.0)
    return ia, ib, ic


def plot_abc_space_vector_instant(save_dir: Path | None) -> None:
    """
    某一时刻：三相电流沿互差 120° 的轴分解，矢量合成 = 与 Clarke 一致的平面矢量（等幅值 K=2/3 约定）。
    """
    i_mag = 1.0
    wt = np.deg2rad(20.0)  # 选取三相均明显非零的典型时刻
    ia = i_mag * np.cos(wt)
    ib = i_mag * np.cos(wt - 2.0 * np.pi / 3.0)
    ic = i_mag * np.cos(wt + 2.0 * np.pi / 3.0)
    k = 2.0 / 3.0
    dirs = [
        np.array([1.0, 0.0]),
        np.array([np.cos(2.0 * np.pi / 3.0), np.sin(2.0 * np.pi / 3.0)]),
        np.array([np.cos(4.0 * np.pi / 3.0), np.sin(4.0 * np.pi / 3.0)]),
    ]
    labels = ("A", "B", "C")
    colors = ("C0", "C1", "C2")
    parts = [k * ia * dirs[0], k * ib * dirs[1], k * ic * dirs[2]]
    total = parts[0] + parts[1] + parts[2]

    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    ax.axhline(0, color="k", lw=0.4)
    ax.axvline(0, color="k", lw=0.4)
    axis_label_pos = [(1.14, 0.06), (-0.64, 1.06), (-0.64, -1.08)]
    for d, lab, (lx, ly) in zip(dirs, labels, axis_label_pos):
        ax.plot([0, 1.12 * d[0]], [0, 1.12 * d[1]], "k:", lw=0.8, alpha=0.5)
        ax.text(lx, ly, f"{lab}-axis", fontsize=10, ha="center", va="center")

    origin = np.array([0.0, 0.0])
    for p, c, lab, cur in zip(parts, colors, labels, (ia, ib, ic)):
        ax.quiver(
            *origin,
            *p,
            angles="xy",
            scale_units="xy",
            scale=1,
            color=c,
            width=0.007,
            label=rf"$\frac{{2}}{{3}}i_{lab}\hat{{e}}_{lab}$  ($i_{lab}={cur:+.2f}$)",
        )
    ax.quiver(
        *origin,
        *total,
        angles="xy",
        scale_units="xy",
        scale=1,
        color="k",
        width=0.009,
        label=rf"sum -> $(i_\alpha, i_\beta)=({total[0]:.2f}, {total[1]:.2f})$",
    )
    i_alpha, i_beta = clarke(
        np.array([ia]),
        np.array([ib]),
        np.array([ic]),
    )
    ax.scatter([i_alpha[0]], [i_beta[0]], s=90, c="m", marker="x", lw=2.0, zorder=6, label="Clarke check (x)")
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.28)
    ax.set_ylim(-1.22, 1.20)
    ax.set_xlabel(r"$i_\alpha$ direction")
    ax.set_ylabel(r"$i_\beta$ direction")
    ax.set_title(r"Three-phase currents along $120^\circ$ axes ($\omega t = 20^\circ$)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.92)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_or_show(fig, save_dir, "foc_demo_abc_space_vector.png")


def plot_dq_reference_frame(save_dir: Path | None) -> None:
    """转子同步 dq 坐标系：相对静止 alpha-beta 旋转电角度 theta_e，并示意电流矢量投影到 (id, iq)。"""
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)

    theta_deg = 35.0
    th = np.deg2rad(theta_deg)
    d_hat = np.array([np.cos(th), np.sin(th)])
    q_hat = np.array([-np.sin(th), np.cos(th)])

    # Stationary alpha-beta axes
    ax.annotate("", xy=(1.25, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#7f8c8d"))
    ax.annotate("", xy=(0, 1.25), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#7f8c8d"))
    ax.text(1.26, -0.07, r"$\alpha$ (stator)", color="#555", fontsize=10, ha="right")
    ax.text(0.04, 1.22, r"$\beta$ (stator)", color="#555", fontsize=10, ha="left")

    # Rotating d-q axes
    L = 1.05
    ax.annotate("", xy=L * d_hat, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color="navy"))
    ax.annotate("", xy=L * q_hat, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color="darkgreen"))
    ax.text(1.10 * d_hat[0], 1.10 * d_hat[1] - 0.04,
            "d-axis\n(PM flux)", color="navy", fontsize=10, fontweight="bold")
    ax.text(1.10 * q_hat[0] - 0.05, 1.10 * q_hat[1],
            "q-axis\n(leads d by 90°)", color="darkgreen", fontsize=10, fontweight="bold", ha="right")

    # Electrical angle arc theta_e
    arc = Arc((0, 0), 0.56, 0.56, angle=0, theta1=0.0, theta2=theta_deg, color="#8e44ad", lw=1.8)
    ax.add_patch(arc)
    mid = np.deg2rad(0.5 * theta_deg)
    ax.text(0.38 * np.cos(mid), 0.38 * np.sin(mid), r"$\theta_e$",
            color="#8e44ad", fontsize=12, ha="center", va="center")

    # Sample stator current vector and its d/q projections
    id_val, iq_val = 0.25, 0.85
    vec = id_val * d_hat + iq_val * q_hat
    p_d = id_val * d_hat
    p_q = iq_val * q_hat
    ax.annotate("", xy=vec, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=2.4, color="#c0392b"))
    ax.text(vec[0] + 0.04, vec[1] + 0.04, r"$\vec{i}_s$", color="#c0392b", fontsize=13, fontweight="bold")
    ax.plot([p_d[0], vec[0]], [p_d[1], vec[1]], "--", color="#c0392b", alpha=0.55, lw=1.0)
    ax.plot([p_q[0], vec[0]], [p_q[1], vec[1]], "--", color="#c0392b", alpha=0.55, lw=1.0)
    ax.text(p_d[0] - 0.04, p_d[1] + 0.08, r"$i_d$", color="navy", fontsize=10, ha="right")
    ax.text(p_q[0] - 0.14, p_q[1] - 0.02, r"$i_q$", color="darkgreen", fontsize=10)

    # Rotation direction cue
    rot_arc = Arc((0, 0), 1.75, 1.75, angle=0, theta1=48, theta2=78, color="gray", lw=1.2, linestyle="--")
    ax.add_patch(rot_arc)
    ax.text(0.45, 0.96, r"$\omega_e$ (CCW)", color="gray", fontsize=9.5, style="italic")

    ax.set_aspect("equal")
    ax.set_xlim(-1.05, 1.38)
    ax.set_ylim(-0.32, 1.32)
    ax.set_xlabel(r"$\alpha$ axis (fixed to stator)", fontsize=9.5)
    ax.set_ylabel(r"$\beta$ axis (fixed to stator)", fontsize=9.5)
    ax.set_title(r"Rotor-synchronous $dq$ frame rotated by $\theta_e$ relative to $\alpha\beta$")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _save_or_show(fig, save_dir, "foc_demo_dq_axes.png")


def plot_transforms(save_dir: Path | None) -> None:
    i_amp = 1.0
    f_hz = 2.0
    omega = 2.0 * np.pi * f_hz
    t = np.linspace(0.0, 1.0, 2000)
    # Give the current vector a +75 deg lead over the d-axis (typical torque-producing operating point)
    phase0 = np.deg2rad(75.0)
    ia, ib, ic = balanced_three_phase(i_amp, omega, t, phase0=phase0)

    i_alpha, i_beta = clarke(ia, ib, ic)
    theta_correct = omega * t  # 与转子 d 轴同步旋转的电角度
    id_ok, iq_ok = park(i_alpha, i_beta, theta_correct)
    theta_wrong = np.zeros_like(t)  # 角度锁死在 0：坐标系不旋转
    id_bad, iq_bad = park(i_alpha, i_beta, theta_wrong)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.0))

    ax = axes[0, 0]
    ax.plot(t, ia, label=r"$i_A$")
    ax.plot(t, ib, label=r"$i_B$")
    ax.plot(t, ic, label=r"$i_C$", alpha=0.85)
    ax.set_title("Balanced three-phase currents (positive sequence)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Current (pu)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(i_alpha, i_beta, lw=1.4)
    ax.scatter([i_alpha[0]], [i_beta[0]], c="green", s=50, zorder=5, label=r"$t=0$ start")
    # Mark CCW direction along the locus
    idx_arr = len(t) // 16
    ax.annotate(
        "", xy=(i_alpha[idx_arr], i_beta[idx_arr]),
        xytext=(i_alpha[idx_arr - 15], i_beta[idx_arr - 15]),
        arrowprops=dict(arrowstyle="-|>", lw=1.8, color="C0"),
    )
    ax.set_aspect("equal")
    ax.set_title(r"After Clarke: $(i_\alpha, i_\beta)$ locus (CCW circle)")
    ax.set_xlabel(r"$i_\alpha$")
    ax.set_ylabel(r"$i_\beta$")
    ax.axhline(0, color="k", lw=0.3)
    ax.axvline(0, color="k", lw=0.3)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[1, 0]
    ax.plot(t, id_ok, lw=1.8, label=rf"$i_d \approx {id_ok[0]:.2f}$ ($\theta_e=\omega_e t$)")
    ax.plot(t, iq_ok, lw=1.8, label=rf"$i_q \approx {iq_ok[0]:.2f}$ ($\theta_e=\omega_e t$)")
    ax.set_ylim(-0.2, 1.2)
    ax.set_title("After Park (correct angle): dq become DC")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Current (pu)")
    ax.legend(loc="center right", fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(t, id_bad, label=r"$i_d$ ($\theta_e \equiv 0$, wrong)")
    ax.plot(t, iq_bad, label=r"$i_q$ ($\theta_e \equiv 0$, wrong)")
    ax.set_title("After Park (wrong angle): dq remain AC")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Current (pu)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_or_show(fig, save_dir, "foc_demo_clarke_park.png")


def plot_svpwm_hexagon(save_dir: Path | None) -> None:
    vdc = 48.0
    ts = 100e-6
    # 旋转的电压参考（逆 Park：d/q 常值 -> alpha-beta 圆轨迹）
    omega = 2.0 * np.pi * 30.0
    t = np.linspace(0.0, 0.04, 800)
    vd_ref, vq_ref = -5.0, 15.0
    theta = omega * t
    va, vb = inv_park(
        np.full_like(t, vd_ref),
        np.full_like(t, vq_ref),
        theta,
    )

    verts = np.stack([space_vector_vertex(k, vdc) for k in range(6)])
    hex_x = np.append(verts[:, 0], verts[0, 0])
    hex_y = np.append(verts[:, 1], verts[0, 1])

    sectors = []
    t1s, t2s, t0s = [], [], []
    for i in range(len(va)):
        sec, t1, t2, t0 = svpwm_times(float(va[i]), float(vb[i]), vdc, ts)
        sectors.append(sec)
        t1s.append(t1)
        t2s.append(t2)
        t0s.append(t0)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.4))

    ax = axes[0]
    ax.plot(hex_x, hex_y, "k-", lw=1.6, label=r"Hexagon boundary ($|V_k|=\frac{2}{3}V_{dc}$)")
    circ = np.linspace(0, 2 * np.pi, 360)
    r_lin = vdc / np.sqrt(3.0)
    ax.plot(r_lin * np.cos(circ), r_lin * np.sin(circ), "--", color="#e67e22", lw=1.3,
            label=r"Linear limit circle ($V_{dc}/\sqrt{3}$)")
    states = ("100", "110", "010", "011", "001", "101")
    for k in range(6):
        vx, vy = space_vector_vertex(k, vdc)
        ax.annotate("", xy=(vx, vy), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.1, color="gray", alpha=0.85))
        ax.text(vx * 1.13, vy * 1.10, f"V{k+1}\n({states[k]})", fontsize=8,
                ha="center", va="center", color="#333")
    ax.plot(va, vb, color="C0", lw=1.4, label=r"$(v_\alpha^*, v_\beta^*)$ trajectory")
    ax.scatter(va[0], vb[0], c="g", s=40, zorder=5)
    ax.set_aspect("equal")
    lim = vdc * 0.86
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 1.36, lim * 0.96)
    ax.set_title("SVPWM: active vectors V1..V6 and linear circle")
    ax.set_xlabel(r"$v_\alpha$ (V)")
    ax.set_ylabel(r"$v_\beta$ (V)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower center", fontsize=7.8, framealpha=0.92)

    ax = axes[1]
    ax.plot(t * 1e3, np.array(t1s) / ts, label=r"$T_1/T_s$")
    ax.plot(t * 1e3, np.array(t2s) / ts, label=r"$T_2/T_s$")
    ax.plot(t * 1e3, np.array(t0s) / ts, label=r"$T_0/T_s$", alpha=0.85)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Normalized times")
    ax.set_title("Adjacent-vector duty shares vs. time (fixed Vdc, Ts)")
    ax.legend(loc="center right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_or_show(fig, save_dir, "foc_demo_svpwm.png")


def plot_flux_weakening_schematic(save_dir: Path | None) -> None:
    """
    弱磁双面板概念图：
      左：电压平面 (vd, vq) —— 电动正转 (omega_e > 0, iq > 0) 落在第二象限 (vd < 0, vq > 0)。
          未弱磁 (id=0) 时高速电压需求顶出电压圆外；注入负 id 后 vq 下降，重新落回圆内。
      右：电流平面 (id, iq) —— 电流圆 Imax 与随转速升高向 (-psi_f/Ld, 0) 收缩的电压椭圆。
    """
    # Illustrative SPM parameters (Ld = Lq)
    psi_f = 0.15   # Wb
    Ld = Lq = 3.0e-3  # H
    v_max = 28.0   # V (e.g. 48 V bus / sqrt(3))
    i_max = 35.0   # A
    i_ch = psi_f / Ld  # 50 A (characteristic current, > i_max -> typical SPM)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.4))

    # ---- Left: (vd, vq) voltage circle (2nd quadrant motoring) ----
    ang = np.linspace(0.0, 2.0 * np.pi, 360)
    ax1.plot(v_max * np.cos(ang), v_max * np.sin(ang), "k-", lw=1.6,
             label=r"Voltage limit $v_d^2 + v_q^2 = V_{\max}^2$")

    # High-speed operating point: omega_e = 210 rad/s
    w_high = 210.0
    # Case 1: id = 0, iq = 25 A -> violates voltage circle
    iq_try = 25.0
    vd_no_fw = -w_high * Lq * iq_try
    vq_no_fw = w_high * psi_f
    # Case 2: flux weakening id = -18 A, iq = 25 A -> back inside voltage circle
    id_fw = -18.0
    vd_fw = -w_high * Lq * iq_try
    vq_fw = w_high * (psi_f + Ld * id_fw)

    ax1.annotate("", xy=(vd_no_fw, vq_no_fw), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", lw=2.2, ls="--", color="#c0392b"))
    ax1.annotate("", xy=(vd_fw, vq_fw), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", lw=2.4, color="#27ae60"))
    ax1.annotate("", xy=(vd_fw, vq_fw + 0.8), xytext=(vd_no_fw, vq_no_fw - 0.8),
                 arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#2980b9"))

    ax1.text(vd_no_fw - 1.0, vq_no_fw + 1.8,
             r"$i_d=0$: exceeds $V_{\max}$", color="#c0392b", fontsize=9.5, ha="center")
    ax1.text(vd_fw - 1.5, vq_fw - 4.2,
             r"with $i_d<0$: feasible", color="#27ae60", fontsize=9.5, ha="right")
    ax1.text(vd_no_fw - 1.5, 0.5 * (vq_no_fw + vq_fw),
             r"$\Delta v_q = \omega_e L_d i_d < 0$", color="#2980b9", fontsize=9.0, ha="right")

    ax1.axhline(0, color="k", lw=0.4)
    ax1.axvline(0, color="k", lw=0.4)
    ax1.set_aspect("equal")
    ax1.set_xlim(-38, 34)
    ax1.set_ylim(-34, 40)
    ax1.set_xlabel(r"$v_d$ (V)")
    ax1.set_ylabel(r"$v_q$ (V)")
    ax1.set_title(r"Voltage plane $(v_d, v_q)$: motoring in 2nd quadrant")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.5)

    # ---- Right: (id, iq) current circle & shrinking voltage ellipses ----
    ax2.plot(i_max * np.cos(ang), i_max * np.sin(ang), "k-", lw=1.8,
             label=r"Current circle $i_d^2 + i_q^2 = I_{\max}^2$")

    colors_w = ["#2980b9", "#e67e22", "#c0392b"]
    omegas = [140.0, 210.0, 320.0]
    labels_w = [r"$\omega_1$ (base speed)", r"$\omega_2$ (medium-high)", r"$\omega_3$ (high speed)"]
    for w_val, col, lab in zip(omegas, colors_w, labels_w):
        rx = v_max / (w_val * Ld)
        ry = v_max / (w_val * Lq)
        ax2.plot(-i_ch + rx * np.cos(ang), ry * np.sin(ang), "--", color=col, lw=1.5, label=lab)

    # Center (-Ich, 0)
    ax2.scatter([-i_ch], [0.0], c="#8e44ad", s=45, zorder=6)
    ax2.annotate(
        r"center $(-I_{ch}, 0) = (-\psi_f/L_d, 0)$",
        xy=(-i_ch, 0.0),
        xytext=(-58, -22),
        arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.1),
        color="#8e44ad", fontsize=9.0,
    )

    # Operating-point shift from id=0 toward id<0 along current circle
    ax2.scatter([0.0], [iq_try], c="#2980b9", s=45, zorder=6)
    ax2.scatter([id_fw], [iq_try], c="#27ae60", s=50, zorder=6)
    ax2.annotate("", xy=(id_fw + 1.2, iq_try), xytext=(-1.2, iq_try),
                 arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#27ae60"))
    ax2.text(0.5 * id_fw, iq_try + 3.0, "flux weakening\n(shift $i_d < 0$)",
             color="#27ae60", fontsize=8.8, ha="center")

    ax2.axhline(0, color="k", lw=0.4)
    ax2.axvline(0, color="k", lw=0.4)
    ax2.set_aspect("equal")
    ax2.set_xlim(-72, 42)
    ax2.set_ylim(-42, 48)
    ax2.set_xlabel(r"$i_d$ (A)")
    ax2.set_ylabel(r"$i_q$ (A)")
    ax2.set_title(r"Current plane $(i_d, i_q)$: shrinking voltage ellipses")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    _save_or_show(fig, save_dir, "foc_demo_voltage_limit.png")


# ---------------------------------------------------------------------------
# GIF / batch animations (DemoParams)
# ---------------------------------------------------------------------------


def _anims_dir(save_dir: Path) -> Path:
    d = save_dir / "anims"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _finalize_animation(
    fig: plt.Figure,
    anim: FuncAnimation,
    gif_path: Path | None,
    fps: int,
    *,
    do_save_gif: bool,
    do_show: bool,
) -> None:
    """Optionally save GIF, optionally show, then close the figure."""
    if do_save_gif and gif_path is not None:
        if not _HAS_PILLOW:
            print(f"skip GIF (pip install pillow): {gif_path.name}")
        else:
            gif_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                anim.save(str(gif_path), writer=PillowWriter(fps=fps))
                print(f"saved: {gif_path}")
            except Exception as exc:  # noqa: BLE001
                print(f"skip GIF {gif_path.name}: {exc}")
    if do_show:
        plt.show(block=True)
    plt.close(fig)


def make_anim_abc_synthesis(
    cfg: DemoParams, nframes: int, fps: int
) -> tuple[plt.Figure, FuncAnimation]:
    """三相电流沿 120° 轴变化，合成矢量旋转；wt = omega * t_sim，t_sim 在 [0, duration] 上线性扫描。"""
    k = 2.0 / 3.0
    dirs = [
        np.array([1.0, 0.0]),
        np.array([np.cos(2.0 * np.pi / 3.0), np.sin(2.0 * np.pi / 3.0)]),
        np.array([np.cos(4.0 * np.pi / 3.0), np.sin(4.0 * np.pi / 3.0)]),
    ]
    labels = ("A", "B", "C")
    colors = ("C0", "C1", "C2")
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    i_mag = cfg.i_amp
    w = _omega_elec(cfg)

    def draw(wt: float) -> None:
        ax.clear()
        ia = i_mag * np.cos(wt)
        ib = i_mag * np.cos(wt - 2.0 * np.pi / 3.0)
        ic = i_mag * np.cos(wt + 2.0 * np.pi / 3.0)
        parts = [k * ia * dirs[0], k * ib * dirs[1], k * ic * dirs[2]]
        total = parts[0] + parts[1] + parts[2]
        ax.axhline(0, color="k", lw=0.3)
        ax.axvline(0, color="k", lw=0.3)
        for d in dirs:
            ax.plot([0, 1.08 * d[0]], [0, 1.08 * d[1]], "k:", lw=0.6, alpha=0.45)
        o = (0.0, 0.0)
        for p, c, lab, d in zip(parts, colors, labels, dirs):
            ax.quiver(*o, *p, angles="xy", scale_units="xy", scale=1, color=c, width=0.006)
            ax.text(1.12 * d[0], 1.12 * d[1], lab, fontsize=10)
        ax.quiver(*o, *total, angles="xy", scale_units="xy", scale=1, color="k", width=0.008)
        iax, ibx = clarke(np.array([ia]), np.array([ib]), np.array([ic]))
        ax.scatter([iax[0]], [ibx[0]], s=65, c="m", marker="x", zorder=6)
        ax.set_aspect("equal")
        lim = 1.05 * max(i_mag, 0.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(r"$i_\alpha$")
        ax.set_ylabel(r"$i_\beta$")
        ax.set_title(
            f"ABC -> space vector | T={cfg.period_s}s f={1.0/cfg.period_s:.2f}Hz dur={cfg.duration_s}s"
        )
        ax.grid(True, alpha=0.25)

    def update(frame: int) -> None:
        t_i = cfg.duration_s * float(frame) / float(max(nframes - 1, 1))
        draw(w * t_i)

    anim = FuncAnimation(fig, update, frames=nframes, interval=1000.0 / max(fps, 1), blit=False, repeat=True)
    return fig, anim


def make_anim_clarke_vector(
    cfg: DemoParams, nframes: int, fps: int
) -> tuple[plt.Figure, FuncAnimation]:
    """Clarke 平面电流矢量 + 轨迹。"""
    t = np.linspace(0.0, cfg.duration_s, nframes)
    w = _omega_elec(cfg)
    ia, ib, ic = balanced_three_phase(cfg.i_amp, w, t)
    i_alpha, i_beta = clarke(ia, ib, ic)
    fig, ax = plt.subplots(figsize=(5.0, 5.0))

    def update(frame: int) -> None:
        ax.clear()
        ax.plot(i_alpha[: frame + 1], i_beta[: frame + 1], color="steelblue", lw=1.5, alpha=0.85)
        ax.quiver(
            0.0,
            0.0,
            float(i_alpha[frame]),
            float(i_beta[frame]),
            angles="xy",
            scale_units="xy",
            scale=1,
            color="crimson",
            width=0.009,
        )
        th = np.linspace(0, 2 * np.pi, 120)
        ax.plot(cfg.i_amp * np.cos(th), cfg.i_amp * np.sin(th), "k:", lw=0.6, alpha=0.35)
        ax.set_aspect("equal")
        lim = 1.15 * max(cfg.i_amp, 0.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(r"$i_\alpha$")
        ax.set_ylabel(r"$i_\beta$")
        ax.set_title("Clarke: (ialpha, ibeta) + trail")
        ax.grid(True, alpha=0.25)

    anim = FuncAnimation(fig, update, frames=nframes, interval=1000.0 / max(fps, 1), blit=False, repeat=True)
    return fig, anim


def make_anim_park_compare(
    cfg: DemoParams, nframes: int, fps: int
) -> tuple[plt.Figure, FuncAnimation]:
    """Park 角度正确 vs 错误。"""
    n_sim = max(200, min(4000, int(cfg.duration_s * max(500.0, float(cfg.fps) * 40.0))))
    t = np.linspace(0.0, cfg.duration_s, n_sim)
    w = _omega_elec(cfg)
    ia, ib, ic = balanced_three_phase(cfg.i_amp, w, t, phase0=np.deg2rad(75.0))
    i_alpha, i_beta = clarke(ia, ib, ic)
    theta_ok = w * t
    id_ok, iq_ok = park(i_alpha, i_beta, theta_ok)
    id_bad, iq_bad = park(i_alpha, i_beta, np.zeros_like(t))
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.8), sharex=True)

    def update(frame: int) -> None:
        n = max(1, int((frame + 1) / float(nframes) * len(t)))
        for ax in axes:
            ax.clear()
        axes[0].plot(t[:n], id_ok[:n], color="darkgreen", lw=1.4, label="id (theta=wt)")
        axes[0].plot(t[:n], iq_ok[:n], color="tab:green", lw=1.4, alpha=0.85, label="iq (theta=wt)")
        axes[0].axhline(0, color="k", lw=0.3)
        axes[0].set_ylim(-0.2 * cfg.i_amp, 1.2 * cfg.i_amp)
        axes[0].set_ylabel("dq (correct)")
        axes[0].legend(loc="upper right", fontsize=7)
        axes[0].set_title("Park: angle tracks field")
        axes[0].grid(True, alpha=0.25)
        axes[1].plot(t[:n], id_bad[:n], color="navy", lw=1.0, label="id (theta=0)")
        axes[1].plot(t[:n], iq_bad[:n], color="tab:orange", lw=1.0, label="iq (theta=0)")
        axes[1].axhline(0, color="k", lw=0.3)
        axes[1].set_ylabel("dq (wrong)")
        axes[1].set_xlabel("Time (s)")
        axes[1].legend(loc="upper right", fontsize=7)
        axes[1].set_title("Park: angle fixed")
        axes[1].grid(True, alpha=0.25)

    anim = FuncAnimation(fig, update, frames=nframes, interval=1000.0 / max(fps, 1), blit=False, repeat=True)
    return fig, anim


def make_anim_svpwm_hexagon(
    cfg: DemoParams, nframes: int, fps: int
) -> tuple[plt.Figure, FuncAnimation]:
    """SVPWM 电压参考在 alpha-beta 平面运动。"""
    omega_f = 2.0 * np.pi * max(cfg.field_hz, 0.01)
    t = np.linspace(0.0, cfg.duration_s, nframes)
    va, vb = inv_park(
        np.full_like(t, cfg.vd_ref),
        np.full_like(t, cfg.vq_ref),
        omega_f * t,
    )
    vdc = cfg.vdc
    ts = cfg.svpwm_ts
    verts = np.stack([space_vector_vertex(k, vdc) for k in range(6)])
    hex_x = np.append(verts[:, 0], verts[0, 0])
    hex_y = np.append(verts[:, 1], verts[0, 1])
    circ = np.linspace(0.0, 2.0 * np.pi, 240)
    r_lin = vdc / np.sqrt(3.0)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))

    def update(frame: int) -> None:
        ax.clear()
        ax.plot(hex_x, hex_y, "k-", lw=1.3)
        ax.plot(r_lin * np.cos(circ), r_lin * np.sin(circ), "--", color="#e67e22", lw=1.0)
        for k in range(6):
            vx, vy = space_vector_vertex(k, vdc)
            ax.annotate("", xy=(vx, vy), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", lw=0.9, color="gray"))
            ax.text(vx * 1.11, vy * 1.11, f"V{k + 1}", fontsize=8, ha="center", va="center")
        ax.plot(va[: frame + 1], vb[: frame + 1], "C0-", lw=1.0, alpha=0.7)
        ax.scatter([float(va[frame])], [float(vb[frame])], s=55, c="red", zorder=5)
        sec, t1, t2, t0 = svpwm_times(float(va[frame]), float(vb[frame]), vdc, ts)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$v_\alpha$ (V)")
        ax.set_ylabel(r"$v_\beta$ (V)")
        ax.set_title(
            f"SVPWM | sec={sec + 1} T1={t1 * 1e6:.0f}us T2={t2 * 1e6:.0f}us T0={t0 * 1e6:.0f}us "
            f"Vdc={vdc:g} field={cfg.field_hz:g}Hz"
        )
        ax.grid(True, alpha=0.25)
        lim = vdc * 0.82
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)

    anim = FuncAnimation(fig, update, frames=nframes, interval=1000.0 / max(fps, 1), blit=False, repeat=True)
    return fig, anim


def make_anim_dq_frame(
    cfg: DemoParams, nframes: int, fps: int
) -> tuple[plt.Figure, FuncAnimation]:
    """dq 轴在定子平面旋转，角速度由电气周期 period 推导。"""
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    L = 0.95
    w = _omega_elec(cfg)

    def update(frame: int) -> None:
        ax.clear()
        t_i = cfg.duration_s * float(frame) / float(max(nframes - 1, 1))
        theta = w * t_i
        da, db = np.cos(theta), np.sin(theta)
        qa, qb = -np.sin(theta), np.cos(theta)
        ax.axhline(0, color="k", lw=0.3)
        ax.axvline(0, color="k", lw=0.3)
        ax.arrow(
            0,
            0,
            L * da,
            L * db,
            head_width=0.06,
            head_length=0.06,
            fc="navy",
            ec="navy",
            length_includes_head=True,
        )
        ax.arrow(
            0,
            0,
            L * qa,
            L * qb,
            head_width=0.06,
            head_length=0.06,
            fc="darkgreen",
            ec="darkgreen",
            length_includes_head=True,
        )
        ax.text(L * 1.15 * da, L * 1.15 * db, "d", color="navy", fontsize=12)
        ax.text(L * 1.15 * qa, L * 1.15 * qb, "q", color="darkgreen", fontsize=12)
        ax.set_aspect("equal")
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_xlabel(r"$\alpha$ (stator)")
        ax.set_ylabel(r"$\beta$ (stator)")
        ax.set_title(f"dq frame | theta={np.degrees(theta):.0f} deg")
        ax.grid(True, alpha=0.25)

    anim = FuncAnimation(fig, update, frames=nframes, interval=1000.0 / max(fps, 1), blit=False, repeat=True)
    return fig, anim


_ANIM_BUILDERS: list[
    tuple[str, Callable[[DemoParams, int, int], tuple[plt.Figure, FuncAnimation]]]
] = [
    ("foc_anim_abc_synthesis.gif", make_anim_abc_synthesis),
    ("foc_anim_clarke_vector.gif", make_anim_clarke_vector),
    ("foc_anim_park_compare.gif", make_anim_park_compare),
    ("foc_anim_svpwm_hexagon.gif", make_anim_svpwm_hexagon),
    ("foc_anim_dq_frame.gif", make_anim_dq_frame),
]


def run_animation_sequence(
    cfg: DemoParams,
    out_dir: Path | None,
    *,
    do_save_gif: bool,
    do_show: bool,
) -> None:
    """Run all five GIF demos; optionally save under out_dir; optionally show each."""
    nframes = _nframes(cfg)
    fps = max(1, int(cfg.fps))
    for fname, factory in _ANIM_BUILDERS:
        fig, anim = factory(cfg, nframes, fps)
        gif_path = (_anims_dir(out_dir) / fname) if (out_dir is not None and do_save_gif) else None
        _finalize_animation(fig, anim, gif_path, fps, do_save_gif=bool(gif_path), do_show=do_show)


# ---------------------------------------------------------------------------
# Interactive demo (sliders + radio + GIF export) — UI text in English for font portability
# ---------------------------------------------------------------------------

RADIO_LABELS = ["ABC space", "Clarke", "Park idq", "SVPWM", "dq frame"]


def _gui_precompute(mode: int, cfg: DemoParams, nframes: int) -> dict:
    w = _omega_elec(cfg)
    if mode == 0:
        return {"kind": 0, "nframes": nframes, "w": w, "i_amp": cfg.i_amp}
    if mode == 1:
        t = np.linspace(0.0, cfg.duration_s, nframes)
        ia, ib, ic = balanced_three_phase(cfg.i_amp, w, t)
        i_alpha, i_beta = clarke(ia, ib, ic)
        return {"kind": 1, "i_alpha": i_alpha, "i_beta": i_beta, "i_amp": cfg.i_amp}
    if mode == 2:
        n_sim = max(200, min(4000, int(cfg.duration_s * max(500.0, float(cfg.fps) * 40.0))))
        t = np.linspace(0.0, cfg.duration_s, n_sim)
        ia, ib, ic = balanced_three_phase(cfg.i_amp, w, t, phase0=np.deg2rad(75.0))
        i_alpha, i_beta = clarke(ia, ib, ic)
        theta_ok = w * t
        id_ok, iq_ok = park(i_alpha, i_beta, theta_ok)
        id_bad, iq_bad = park(i_alpha, i_beta, np.zeros_like(t))
        return {
            "kind": 2,
            "t": t,
            "id_ok": id_ok,
            "iq_ok": iq_ok,
            "id_bad": id_bad,
            "iq_bad": iq_bad,
            "nframes_anim": nframes,
        }
    if mode == 3:
        omega_f = 2.0 * np.pi * max(cfg.field_hz, 0.01)
        t = np.linspace(0.0, cfg.duration_s, nframes)
        va, vb = inv_park(
            np.full_like(t, cfg.vd_ref),
            np.full_like(t, cfg.vq_ref),
            omega_f * t,
        )
        vdc = cfg.vdc
        verts = np.stack([space_vector_vertex(k, vdc) for k in range(6)])
        hex_x = np.append(verts[:, 0], verts[0, 0])
        hex_y = np.append(verts[:, 1], verts[0, 1])
        return {"kind": 3, "va": va, "vb": vb, "hex_x": hex_x, "hex_y": hex_y, "vdc": vdc, "ts": cfg.svpwm_ts}
    return {"kind": 4, "nframes": nframes, "w": w}


def _gui_draw_frame(ax: plt.Axes, mode: int, cfg: DemoParams, nframes: int, frame: int, cache: dict) -> None:
    ax.clear()
    k = 2.0 / 3.0
    dirs = (
        np.array([1.0, 0.0]),
        np.array([np.cos(2.0 * np.pi / 3.0), np.sin(2.0 * np.pi / 3.0)]),
        np.array([np.cos(4.0 * np.pi / 3.0), np.sin(4.0 * np.pi / 3.0)]),
    )
    labels = ("A", "B", "C")
    colors = ("C0", "C1", "C2")

    if cache["kind"] == 0:
        w = float(cache["w"])
        i_mag = float(cache["i_amp"])
        wt = w * cfg.duration_s * float(frame) / float(max(nframes - 1, 1))
        ia = i_mag * np.cos(wt)
        ib = i_mag * np.cos(wt - 2.0 * np.pi / 3.0)
        ic = i_mag * np.cos(wt + 2.0 * np.pi / 3.0)
        parts = [k * ia * dirs[0], k * ib * dirs[1], k * ic * dirs[2]]
        total = parts[0] + parts[1] + parts[2]
        ax.axhline(0, color="k", lw=0.3)
        ax.axvline(0, color="k", lw=0.3)
        for d in dirs:
            ax.plot([0, 1.08 * d[0]], [0, 1.08 * d[1]], "k:", lw=0.6, alpha=0.45)
        o = (0.0, 0.0)
        for p, c, lab, d in zip(parts, colors, labels, dirs):
            ax.quiver(*o, *p, angles="xy", scale_units="xy", scale=1, color=c, width=0.006)
            ax.text(1.12 * d[0], 1.12 * d[1], lab, fontsize=10)
        ax.quiver(*o, *total, angles="xy", scale_units="xy", scale=1, color="k", width=0.008)
        iax, ibx = clarke(np.array([ia]), np.array([ib]), np.array([ic]))
        ax.scatter([iax[0]], [ibx[0]], s=65, c="m", marker="x", zorder=6)
        lim = 1.05 * max(i_mag, 0.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title("ABC -> space vector")
    elif cache["kind"] == 1:
        i_alpha = cache["i_alpha"]
        i_beta = cache["i_beta"]
        i_amp = float(cache["i_amp"])
        ax.plot(i_alpha[: frame + 1], i_beta[: frame + 1], color="steelblue", lw=1.5, alpha=0.85)
        ax.quiver(
            0.0,
            0.0,
            float(i_alpha[frame]),
            float(i_beta[frame]),
            angles="xy",
            scale_units="xy",
            scale=1,
            color="crimson",
            width=0.009,
        )
        th = np.linspace(0, 2 * np.pi, 120)
        ax.plot(i_amp * np.cos(th), i_amp * np.sin(th), "k:", lw=0.6, alpha=0.35)
        lim = 1.15 * max(i_amp, 0.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title("Clarke (ialpha, ibeta) + trail")
    elif cache["kind"] == 2:
        t = cache["t"]
        n = max(1, int((frame + 1) / float(nframes) * len(t)))
        ax.plot(t[:n], cache["id_ok"][:n], color="darkgreen", lw=1.2, label="id (wt)")
        ax.plot(t[:n], cache["iq_ok"][:n], color="tab:green", lw=1.2, alpha=0.85, label="iq (wt)")
        ax.plot(t[:n], cache["id_bad"][:n], "--", color="navy", lw=1.0, label="id (0)")
        ax.plot(t[:n], cache["iq_bad"][:n], "--", color="tab:orange", lw=1.0, label="iq (0)")
        ax.legend(loc="upper right", fontsize=7)
        ax.set_title("Park: solid=theta=wt  dashed=theta=0")
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("t (s)")
        ax.set_ylabel("dq")
        ax.set_aspect("auto")
        return
    elif cache["kind"] == 3:
        va = cache["va"]
        vb = cache["vb"]
        vdc = float(cache["vdc"])
        ts = float(cache["ts"])
        ax.plot(cache["hex_x"], cache["hex_y"], "k-", lw=1.3)
        circ = np.linspace(0.0, 2.0 * np.pi, 240)
        r_lin = vdc / np.sqrt(3.0)
        ax.plot(r_lin * np.cos(circ), r_lin * np.sin(circ), "--", color="#e67e22", lw=1.0)
        for kk in range(6):
            vx, vy = space_vector_vertex(kk, vdc)
            ax.annotate("", xy=(vx, vy), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", lw=0.9, color="gray"))
            ax.text(vx * 1.11, vy * 1.11, f"V{kk + 1}", fontsize=8, ha="center", va="center")
        ax.plot(va[: frame + 1], vb[: frame + 1], "C0-", lw=1.0, alpha=0.7)
        ax.scatter([float(va[frame])], [float(vb[frame])], s=55, c="red", zorder=5)
        sec, t1, t2, t0 = svpwm_times(float(va[frame]), float(vb[frame]), vdc, ts)
        lim = vdc * 0.82
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(f"SVPWM sec={sec + 1} T1={t1 * 1e6:.0f}us T2={t2 * 1e6:.0f}us T0={t0 * 1e6:.0f}us")
    else:
        w = float(cache["w"])
        L = 0.95
        t_i = cfg.duration_s * float(frame) / float(max(nframes - 1, 1))
        theta = w * t_i
        da, db = np.cos(theta), np.sin(theta)
        qa, qb = -np.sin(theta), np.cos(theta)
        ax.axhline(0, color="k", lw=0.3)
        ax.axvline(0, color="k", lw=0.3)
        ax.arrow(0, 0, L * da, L * db, head_width=0.06, head_length=0.06, fc="navy", ec="navy", length_includes_head=True)
        ax.arrow(0, 0, L * qa, L * qb, head_width=0.06, head_length=0.06, fc="darkgreen", ec="darkgreen", length_includes_head=True)
        ax.text(L * 1.15 * da, L * 1.15 * db, "d", color="navy", fontsize=12)
        ax.text(L * 1.15 * qa, L * 1.15 * qb, "q", color="darkgreen", fontsize=12)
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_title(f"dq frame theta={np.degrees(theta):.0f} deg")

    ax.set_aspect("equal", adjustable="box")
    if cache["kind"] != 2:
        ax.grid(True, alpha=0.25)


class FocDemoInteractiveWindow:
    """One window: radio to pick demo, sliders for params, Apply / Export GIF."""

    def __init__(self) -> None:
        self.cfg = DemoParams()
        self.mode = 0
        self.cache: dict = {}
        self.nframes = _nframes(self.cfg)
        self.anim: FuncAnimation | None = None

        self.fig = plt.figure(figsize=(11.5, 8.2))
        try:
            self.fig.canvas.manager.set_window_title("FOC demo — sliders")
        except Exception:
            pass

        self.ax_main = self.fig.add_axes([0.30, 0.36, 0.67, 0.60])
        rax = self.fig.add_axes([0.03, 0.52, 0.24, 0.42])
        self.radio = mpl_widgets.RadioButtons(rax, RADIO_LABELS, active=0)
        self.radio.on_clicked(self._on_radio)

        sx, sw, sh = 0.30, 0.52, 0.022
        y0 = 0.07
        dy = 0.028

        def mk(axrect: list[float], label: str, vmin: float, vmax: float, v0: float) -> mpl_widgets.Slider:
            axs = self.fig.add_axes(axrect)
            return mpl_widgets.Slider(axs, label, vmin, vmax, valinit=v0)

        self.sl_duration = mk([sx, y0 + 7 * dy, sw, sh], "Tsim", 0.2, 5.0, self.cfg.duration_s)
        self.sl_period = mk([sx, y0 + 6 * dy, sw, sh], "Tperiod", 0.08, 2.0, self.cfg.period_s)
        self.sl_fps = mk([sx, y0 + 5 * dy, sw, sh], "fps", 5.0, 45.0, float(self.cfg.fps))
        self.sl_iamp = mk([sx, y0 + 4 * dy, sw, sh], "Iamp", 0.1, 1.5, self.cfg.i_amp)
        self.sl_vdc = mk([sx, y0 + 3 * dy, sw, sh], "Vdc", 10.0, 80.0, self.cfg.vdc)
        self.sl_vd = mk([sx, y0 + 2 * dy, sw, sh], "Vd", -15.0, 20.0, self.cfg.vd_ref)
        self.sl_vq = mk([sx, y0 + 1 * dy, sw, sh], "Vq", 0.0, 35.0, self.cfg.vq_ref)
        self.sl_field = mk([sx, y0 + 0 * dy, sw, sh], "f_rot", 1.0, 60.0, self.cfg.field_hz)
        self.sl_ts = mk([sx, y0 - 1 * dy + 0.005, sw, sh], "Ts_us", 20.0, 400.0, self.cfg.svpwm_ts * 1e6)

        self.btn_apply = mpl_widgets.Button(self.fig.add_axes([0.82, 0.12, 0.15, 0.045]), "Apply")
        self.btn_apply.on_clicked(self._on_apply)
        self.btn_export = mpl_widgets.Button(self.fig.add_axes([0.82, 0.06, 0.15, 0.045]), "Export GIF")
        self.btn_export.on_clicked(self._on_export_gif)

        self.txt_hint = self.fig.text(
            0.30,
            0.30,
            "Adjust sliders, then Apply. Export GIF saves current demo to foc_demo_exports/.",
            fontsize=9,
            color="dimgray",
        )

        self._restart()

    def _read_cfg(self) -> None:
        self.cfg.duration_s = float(self.sl_duration.val)
        self.cfg.period_s = max(0.05, float(self.sl_period.val))
        self.cfg.fps = int(round(max(1.0, min(60.0, self.sl_fps.val))))
        self.cfg.i_amp = max(0.05, float(self.sl_iamp.val))
        self.cfg.vdc = max(5.0, float(self.sl_vdc.val))
        self.cfg.vd_ref = float(self.sl_vd.val)
        self.cfg.vq_ref = max(0.0, float(self.sl_vq.val))
        self.cfg.field_hz = max(0.5, float(self.sl_field.val))
        self.cfg.svpwm_ts = max(10e-6, float(self.sl_ts.val) * 1e-6)

    def _stop_anim(self) -> None:
        if self.anim is not None:
            self.anim.event_source.stop()
            self.anim = None

    def _restart(self, _event: object | None = None) -> None:
        self._read_cfg()
        self.nframes = _nframes(self.cfg)
        self.cache = _gui_precompute(self.mode, self.cfg, self.nframes)
        self._stop_anim()

        def _upd(fr: int) -> None:
            _gui_draw_frame(self.ax_main, self.mode, self.cfg, self.nframes, int(fr), self.cache)
            self.txt_hint.set_text(
                f"mode={RADIO_LABELS[self.mode]}  nframes={self.nframes}  fps={self.cfg.fps}  "
                f"Tsim={self.cfg.duration_s:.2f}s  T={self.cfg.period_s:.3f}s"
            )

        self.anim = FuncAnimation(
            self.fig,
            _upd,
            frames=self.nframes,
            interval=1000.0 / max(1, int(self.cfg.fps)),
            blit=False,
            repeat=True,
        )
        self.fig.canvas.draw_idle()

    def _on_radio(self, label: str) -> None:
        self.mode = RADIO_LABELS.index(label)
        self._restart()

    def _on_apply(self, _event: object) -> None:
        self._restart()

    def _on_export_gif(self, _event: object) -> None:
        self._read_cfg()
        self.nframes = _nframes(self.cfg)
        fname, factory = _ANIM_BUILDERS[self.mode]
        out = Path.cwd() / "foc_demo_exports"
        out.mkdir(parents=True, exist_ok=True)
        path = out / fname
        fps = max(1, int(self.cfg.fps))
        fig2, anim2 = factory(self.cfg, self.nframes, fps)
        if not _HAS_PILLOW:
            plt.close(fig2)
            self.txt_hint.set_text("pillow not installed (pip install pillow)")
            self.fig.canvas.draw_idle()
            return
        try:
            anim2.save(str(path), writer=PillowWriter(fps=fps))
            self.txt_hint.set_text(f"Saved: {path.resolve()}")
        except Exception as exc:  # noqa: BLE001
            self.txt_hint.set_text(f"Export failed: {exc}")
        plt.close(fig2)
        self.fig.canvas.draw_idle()

    def show(self) -> None:
        plt.show()


def _configure_matplotlib_ui_fonts() -> None:
    """Prefer fonts with reliable Latin glyphs (avoids CJK tofu in default Matplotlib builds)."""
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "DejaVu Sans",
        "Bitstream Vera Sans",
        "Arial",
        "Helvetica",
        "sans-serif",
    ]


def run_interactive_gui() -> None:
    """Open the interactive demo (default entry)."""
    _configure_matplotlib_ui_fonts()
    app = FocDemoInteractiveWindow()
    app.show()


def _save_or_show(fig: plt.Figure, save_dir: Path | None, name: str) -> None:
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        path = save_dir / name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"saved: {path}")
        plt.close(fig)
    else:
        plt.show()
        plt.close(fig)


def run_batch_export(save_dir: Path, *, png: bool = True, gif: bool = True) -> None:
    """Headless export of PNG and/or GIF using built-in defaults (docs / CI)."""
    plt.switch_backend("Agg")
    cfg = DemoParams()
    save_dir.mkdir(parents=True, exist_ok=True)
    if png:
        plot_abc_space_vector_instant(save_dir)
        plot_dq_reference_frame(save_dir)
        plot_transforms(save_dir)
        plot_svpwm_hexagon(save_dir)
        plot_flux_weakening_schematic(save_dir)
    if gif:
        run_animation_sequence(cfg, save_dir, do_save_gif=True, do_show=False)
    print(f"Done: batch export -> {save_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FOC demo: default GUI with sliders; optional headless export.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--batch-save",
        type=str,
        default=None,
        metavar="DIR",
        help="Headless: write PNGs and anims/*.gif under DIR (built-in defaults)",
    )
    parser.add_argument(
        "--static",
        action="store_true",
        help="Show only the five static figure windows (no slider GUI)",
    )
    args = parser.parse_args()

    if args.batch_save:
        run_batch_export(Path(args.batch_save).resolve())
        return

    if args.static:
        plot_abc_space_vector_instant(None)
        plot_dq_reference_frame(None)
        plot_transforms(None)
        plot_svpwm_hexagon(None)
        plot_flux_weakening_schematic(None)
        print("Done: 5 static windows (--static).")
        return

    run_interactive_gui()


if __name__ == "__main__":
    main()
