"""Render docs/theory_foc_svpwm_flux_weakening.md to PDF via headless Edge/Chrome.

用法：
    py -3 scripts/render_theory_to_pdf.py

输出：
    docs/theory_foc_svpwm_flux_weakening.pdf

原理：
    1) 调 render_theory_to_html.py 刷新独立 HTML（内嵌 KaTeX + mermaid）。
    2) 定位 Edge（优先）或 Chrome 的 msedge.exe / chrome.exe。
    3) 以 --headless=new --print-to-pdf 模式渲染该 HTML 为 PDF。
       用 --virtual-time-budget 让 KaTeX/mermaid 的异步渲染有足够虚拟
       时间完成（mermaid v10 的 Promise 必须在 budget 内 resolve）。

为什么不用 weasyprint / wkhtmltopdf / pandoc：
    - weasyprint 不跑 JavaScript → mermaid 无法渲染。
    - wkhtmltopdf 用老 WebKit，mermaid v10 的 ESM 语法报错。
    - pandoc 走 LaTeX，中文 + Mermaid + KaTeX 组合折腾很多，收益低。
    - Edge 是 Windows 自带且即时是真 Blink，渲染结果和用户日常浏览一致。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _find_browser() -> tuple[str, str] | None:
    """Return (label, path). Prefer Edge because it's preinstalled on Windows."""
    candidates: list[tuple[str, str]] = [
        ("Edge", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        ("Edge", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        ("Chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        ("Chrome", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ]
    for label, path in candidates:
        if Path(path).exists():
            return label, path
    for name, label in (("msedge", "Edge"), ("chrome", "Chrome")):
        hit = shutil.which(name) or shutil.which(name + ".exe")
        if hit:
            return label, hit
    return None


def _file_url(p: Path) -> str:
    # Windows: C:\foo\bar.html -> file:///C:/foo/bar.html
    s = str(p.resolve()).replace("\\", "/")
    if not s.startswith("/"):
        s = "/" + s
    return "file://" + s


def _pdf_looks_complete(pdf: Path) -> bool:
    """Check whether PDF exists, is non-trivial, and ends with %%EOF."""
    if not pdf.exists():
        return False
    try:
        size = pdf.stat().st_size
        if size < 10_000:
            return False
        with pdf.open("rb") as f:
            f.seek(max(0, size - 64))
            tail = f.read()
        return b"%%EOF" in tail
    except OSError:
        return False


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> int:
    here = Path(__file__).resolve().parent
    repo = here.parent
    html = repo / "docs" / "theory_foc_svpwm_flux_weakening.html"
    pdf = repo / "docs" / "theory_foc_svpwm_flux_weakening.pdf"

    # Always regenerate HTML to pick up any recent md edits.
    print("[1/3] 刷新独立 HTML（render_theory_to_html.py）……")
    rc = subprocess.call(
        [sys.executable, str(here / "render_theory_to_html.py")],
        cwd=str(repo),
    )
    if rc != 0 or not html.exists():
        print(f"[error] HTML 生成失败（rc={rc}）")
        return 1

    found = _find_browser()
    if not found:
        print("[error] 没找到 Edge 或 Chrome，可执行文件路径如下都不存在：")
        print("  C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe")
        print("  C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe")
        print("  C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe")
        print("回退方案：手动在浏览器里打开 HTML → Ctrl+P → 另存为 PDF。")
        print(f"  HTML: {html}")
        return 2
    label, exe = found
    print(f"[2/3] 使用 {label}: {exe}")

    # 先清掉旧 PDF，避免混淆是否新生成
    if pdf.exists():
        try:
            pdf.unlink()
        except OSError:
            pass

    profile_dir = Path(tempfile.mkdtemp(prefix="foc_pdf_profile_"))
    stderr_log = profile_dir / "browser_stderr.log"

    cmd = [
        exe,
        "--headless=new",
        f"--user-data-dir={profile_dir}",
        "--disable-gpu",
        "--no-sandbox",
        "--no-first-run",
        "--disable-extensions",
        "--disable-sync",
        "--no-pdf-header-footer",
        "--hide-scrollbars",
        # 让 KaTeX + mermaid 的 Promise/setTimeout 链在虚拟时间内跑完
        "--virtual-time-budget=20000",
        "--run-all-compositor-stages-before-draw",
        f"--print-to-pdf={pdf}",
        _file_url(html),
    ]

    print("[3/3] headless 打印 PDF……")
    t0 = time.time()
    timeout_s = 120.0
    timed_out = False
    completed_early = False
    last_size = -1
    stable_since: float | None = None

    try:
        with stderr_log.open("wb") as err_f:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=err_f,
            )
            while True:
                if proc.poll() is not None:
                    break
                now = time.time()
                if now - t0 > timeout_s:
                    timed_out = True
                    _kill_process_tree(proc)
                    break

                # 新版 Edge 在 --headless=new 下写完 PDF 后偶尔不主动退出进程；
                # 若 PDF 已包含 %%EOF 且大小连续稳定 1.5s，即可安全收尾。
                if _pdf_looks_complete(pdf):
                    cur_size = pdf.stat().st_size
                    if cur_size == last_size:
                        if stable_since is None:
                            stable_since = now
                        elif now - stable_since >= 1.5:
                            completed_early = True
                            _kill_process_tree(proc)
                            break
                    else:
                        last_size = cur_size
                        stable_since = now

                time.sleep(0.3)

        dt = time.time() - t0
        stderr_text = ""
        if stderr_log.exists():
            stderr_text = stderr_log.read_text(encoding="utf-8", errors="replace")
    finally:
        shutil.rmtree(profile_dir, ignore_errors=True)

    if timed_out:
        print(f"[error] 浏览器打印超时（{int(timeout_s)}s）")
        if stderr_text:
            print("--- stderr (tail) ---")
            print(stderr_text[-1500:])
        return 3

    if not completed_early and proc.returncode != 0:
        print(f"[error] 浏览器退出码 {proc.returncode}")
        if stderr_text:
            print("--- stderr (tail) ---")
            print(stderr_text[-2000:])
        return 4

    if not pdf.exists():
        print(f"[error] 浏览器声称成功但 PDF 不存在：{pdf}")
        return 5

    size_kb = pdf.stat().st_size / 1024
    print(f"[ok] 生成 {pdf.name} ({size_kb:.1f} KB, 用时 {dt:.1f}s)")
    print(f"     路径：{pdf}")
    if size_kb < 50:
        print(
            "[warn] PDF 体积偏小，可能 mermaid 未渲染完就截屏了。"
            "可把 --virtual-time-budget 调高后重试。"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
