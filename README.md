# foc-basics

永磁同步电机（PMSM）磁场定向控制（FOC）、空间矢量调制（SVPWM）与弱磁控制的原理讲义及配套 Python 演示程序。

## 核心讲义

- **[永磁同步电机 FOC 控制原理与工程实现](docs/theory_foc_svpwm_flux_weakening.md)**  
  按「旋转磁场与三大电磁定则 → Clarke / Park 坐标变换 → $dq$ 电压与转矩模型 → 双环架构与零极点对消整定 → SVPWM 与零序注入 → MTPA 与弱磁 → 采样/延迟/死区工程细节」的顺序展开，配套 14 张原理图与 5 组动态 GIF。

![电机里的三大电磁定则与 dq 轴对应关系](docs/figures/foc_em_rules.png)

## 仓库结构

```text
foc-basics/
├── docs/
│   ├── theory_foc_svpwm_flux_weakening.md   # 完整教学讲义
│   └── figures/                             # 14 张 PNG 原理图与 5 个 GIF 动画
│       └── anims/
├── scripts/
│   ├── foc_transforms_demo.py               # 交互式滑块 GUI + 静态图/GIF 批量导出
│   ├── foc_fundamentals_demo.py             # 旋转磁场、三大电磁定则、七段式/马鞍波、采样与死区
│   ├── foc_clarke_normalization_demo.py     # Clarke 等幅值 (2/3) vs 等功率 (sqrt(2/3)) 对照
│   ├── foc_torque_geometry_demo.py          # 转矩叉乘面积、SPM/IPM 结构对比、Te-gamma 曲线
│   ├── foc_svpwm_utilization_demo.py        # SPWM vs SVPWM 15.5% 母线利用率对比
│   ├── generate_all_figures.py              # 一键重新生成全部 14 张 PNG 与 5 个 GIF
│   ├── render_theory_to_html.py             # 讲义导出为独立 HTML（KaTeX + Mermaid 浏览器渲染）
│   └── render_theory_to_pdf.py              # 调用 Edge/Chrome headless 导出 PDF
├── requirements.txt
└── pyproject.toml
```

## 快速开始

### 1. 安装依赖

建议使用 Python 3.10+：

```bash
pip install -r requirements.txt
```

### 2. 运行交互式滑块演示

```bash
python scripts/foc_transforms_demo.py
```

左侧可切换 **ABC space / Clarke / Park idq / SVPWM / dq frame** 五种演示，下方滑块可实时调节幅值、频率、母线电压与 $(v_d^*, v_q^*)$，支持一键导出当前参数的 GIF 到 `foc_demo_exports/`。

| 动态演示（`docs/figures/anims/`） | 说明 |
|---|---|
| `foc_anim_abc_synthesis.gif` | 三相电流沿 $120^\circ$ 轴合成旋转矢量 |
| `foc_anim_clarke_vector.gif` | Clarke 变换后的 $(i_\alpha, i_\beta)$ 圆轨迹 |
| `foc_anim_park_compare.gif` | Park 变换正确电角度（直流）与错误角度（交流）对比 |
| `foc_anim_svpwm_hexagon.gif` | 电压矢量在六边形与线性内切圆内运动及 $T_1, T_2, T_0$ 分配 |
| `foc_anim_dq_frame.gif` | 转子同步 $dq$ 坐标系在静止 $\alpha\beta$ 平面旋转 |

### 3. 一键刷新全部插图

```bash
python scripts/generate_all_figures.py          # 生成全部 14 张 PNG + 5 个 GIF
python scripts/generate_all_figures.py --no-gif # 仅刷新 14 张静态 PNG
```

### 4. 导出离线 HTML 与 PDF

如果本地编辑器 Markdown 预览不支持 KaTeX 公式或 Mermaid 框图，可一键导出为离线 HTML（用浏览器打开）或 PDF（依赖本机 Edge 或 Chrome）：

```bash
python scripts/render_theory_to_html.py
python scripts/render_theory_to_pdf.py
```
