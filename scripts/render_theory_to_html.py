"""Render docs/theory_foc_svpwm_flux_weakening.md to a standalone HTML file.

用法：
    py -3 scripts/render_theory_to_html.py

输出：
    docs/theory_foc_svpwm_flux_weakening.html

为什么需要这个脚本？
    Cursor 3.x 自带 Markdown 预览在这个文档上不渲染 $...$ 与 ```mermaid```，
    Markdown Preview Enhanced 初次渲染 ~900 行 + 242 公式 + 9 个流程图
    会明显卡住。改走"浏览器离线 HTML"路径：生成一个单文件 HTML，
    用 Edge/Chrome 打开，浏览器端 V8 跑 KaTeX 和 mermaid.js 比任何
    IDE 插件都快，且完全脱离编辑器扩展冲突。

生成的 HTML 仍是外链 CDN 方式引入 markdown-it / KaTeX / mermaid，
首次打开需要联网拉脚本（约 600 KB）。之后浏览器本地缓存即可离线用。
"""

from __future__ import annotations

from pathlib import Path


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>__TITLE__</title>
<link rel="stylesheet"
      href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<style>
  :root { --text:#1f2328; --muted:#57606a; --border:#d0d7de; --bg:#f6f8fa; }
  html { scroll-behavior: smooth; }
  body {
    max-width: 980px; margin: 2em auto; padding: 0 1.2em;
    font-family: -apple-system, "Segoe UI", "Microsoft YaHei",
                 "PingFang SC", "Noto Sans CJK SC", sans-serif;
    line-height: 1.7; color: var(--text);
    background: #fff;
  }
  h1, h2, h3, h4 {
    border-bottom: 1px solid #eaecef; padding-bottom: .3em;
    margin-top: 1.8em; margin-bottom: .6em;
  }
  h1 { font-size: 1.9em; }
  h2 { font-size: 1.5em; }
  h3 { font-size: 1.25em; border-bottom: none; }
  h4 { font-size: 1.05em; border-bottom: none; color: var(--muted); }
  p, li { font-size: 16px; }
  code {
    background: var(--bg); padding: 2px 5px; border-radius: 3px;
    font-family: Consolas, "JetBrains Mono", "Courier New", monospace;
    font-size: .92em;
  }
  pre {
    background: var(--bg); padding: 14px; overflow-x: auto;
    border-radius: 6px; border: 1px solid #eaecef;
  }
  pre code { background: transparent; padding: 0; font-size: .9em; }
  img { max-width: 100%; display: block; margin: 1.2em auto;
        border: 1px solid #eee; border-radius: 4px; }
  table { border-collapse: collapse; margin: 1em 0; }
  th, td { border: 1px solid var(--border); padding: 6px 12px; }
  th { background: var(--bg); }
  blockquote {
    border-left: 4px solid #d0d7de; padding: 4px 1em;
    color: var(--muted); margin: 1em 0;
    background: #fafbfc;
  }
  hr { border: none; border-top: 1px solid #eaecef; margin: 2em 0; }
  .mermaid {
    background: #fafbfc; padding: 14px; border-radius: 6px;
    text-align: center; border: 1px solid #eaecef; margin: 1em 0;
  }
  .katex-display { overflow-x: auto; overflow-y: hidden; padding: .3em 0; }
  #loading {
    position: fixed; top: 1em; right: 1em; padding: .4em .8em;
    background: #fffbdd; border: 1px solid #eed888; border-radius: 4px;
    font-size: 13px;
  }

  /* ---- 打印（PDF 导出）专用样式 ---------------------------------------
     Headless Edge/Chrome 用 --print-to-pdf 生成 PDF 时，下列规则确保：
     - 不把"正在渲染"黄条印进 PDF
     - 分页时不把公式/流程图/表格切成两半
     - A4 页边合理（GitHub 风格 ≈ 15–20 mm）
  */
  @page { size: A4; margin: 18mm 15mm; }
  @media print {
    body { max-width: none; margin: 0; padding: 0 2mm; }
    #loading { display: none !important; }
    a { color: inherit; text-decoration: none; }
    img, pre, table, .mermaid, .katex-display { page-break-inside: avoid; }
    h1, h2, h3, h4 { page-break-after: avoid; }
    h2, h3 { page-break-before: auto; }
    blockquote { page-break-inside: avoid; }
  }
</style>
</head>
<body>
<div id="loading">正在渲染……首次加载需联网拉取 KaTeX / mermaid.js（~600 KB）</div>
<div id="content"></div>

<script type="text/markdown" id="md-source">
__MD_CONTENT__
</script>

<script src="https://cdn.jsdelivr.net/npm/markdown-it@13/dist/markdown-it.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/markdown-it-texmath@1.0.0/texmath.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<script>
(function () {
  // ---- markdown-it setup --------------------------------------------------
  const md = window.markdownit({
    html: true, linkify: true, typographer: false, breaks: false,
  });

  // KaTeX: use dollar delimiters ($...$ and $$...$$).
  // markdown-it-texmath registers an *inline* rule that is applied BEFORE
  // emphasis/strong, so `$\vec{v}^*$` won't be mangled by `**` detection.
  md.use(window.texmath, {
    engine: window.katex,
    delimiters: 'dollars',
    katexOptions: { throwOnError: false, strict: 'ignore' },
  });

  // Override fenced-code rendering: `mermaid` fences become <div class="mermaid">
  // so that mermaid.js can find and render them, everything else uses default.
  const defaultFence = md.renderer.rules.fence;
  md.renderer.rules.fence = function (tokens, idx, options, env, self) {
    const token = tokens[idx];
    if ((token.info || '').trim().toLowerCase() === 'mermaid') {
      return '<div class="mermaid">' + escapeHtml(token.content) + '</div>';
    }
    return defaultFence(tokens, idx, options, env, self);
  };

  function escapeHtml(s) {
    return s.replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');
  }

  // ---- render ------------------------------------------------------------
  const src = document.getElementById('md-source').textContent;
  const html = md.render(src);
  const content = document.getElementById('content');
  content.innerHTML = html;

  // Mermaid: init AFTER markdown is rendered so the .mermaid divs exist.
  if (window.mermaid) {
    mermaid.initialize({
      startOnLoad: false,
      theme: 'default',
      flowchart: { htmlLabels: true, curve: 'basis' },
      securityLevel: 'loose',
    });
    mermaid.run({ querySelector: '.mermaid' })
      .then(() => {
        const el = document.getElementById('loading');
        if (el) el.remove();
      })
      .catch((err) => {
        const el = document.getElementById('loading');
        if (el) el.textContent = 'Mermaid 渲染出错: ' + err.message;
      });
  } else {
    const el = document.getElementById('loading');
    if (el) el.remove();
  }
})();
</script>
</body>
</html>
"""


def main() -> int:
    here = Path(__file__).resolve().parent
    repo = here.parent
    src_md = repo / "docs" / "theory_foc_svpwm_flux_weakening.md"
    out_html = repo / "docs" / "theory_foc_svpwm_flux_weakening.html"

    if not src_md.exists():
        print(f"[error] 找不到 md: {src_md}")
        return 1

    md_text = src_md.read_text(encoding="utf-8")

    # Safety: if the source ever contained "</script>" it would break the
    # inline <script type="text/markdown"> container. Current file has 0
    # occurrences (checked), but keep the guard so future edits don't bite.
    if "</script>" in md_text:
        print(
            "[error] 源 md 包含 </script>，无法直接内嵌。"
            "改用 URL 编码或拆分脚本标签。"
        )
        return 2

    title = "永磁同步电机 FOC 控制原理与工程实现"
    html = (
        HTML_TEMPLATE
        .replace("__TITLE__", title)
        .replace("__MD_CONTENT__", md_text)
    )

    out_html.write_text(html, encoding="utf-8")
    print(f"[ok] 生成 {out_html}")
    print(f"[hint] 直接双击打开或浏览器拖入: {out_html.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
