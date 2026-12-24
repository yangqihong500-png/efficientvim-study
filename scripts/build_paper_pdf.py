"""将课程复现研究报告 Markdown 渲染为 NeurIPS/ICLR 学术排版 PDF。

使用纯标准库解析报告结构并生成内嵌高清插图与三线表（booktabs 风格）的 HTML，
调用本机 Chrome Headless 打印为高质量 A4 PDF（零外网 CDN 依赖）。
"""

from __future__ import annotations

import argparse
import html
import re
import subprocess
from pathlib import Path

CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

ACADEMIC_CSS = """
@page {
  size: A4;
  margin: 18mm 18mm 20mm 18mm;
  @bottom-center {
    content: counter(page);
    font-family: "Times New Roman", "Songti SC", serif;
    font-size: 9.5pt;
    color: #555;
  }
}
body {
  font-family: "Times New Roman", "Songti SC", "STSong", "PingFang SC", serif;
  font-size: 10.2pt;
  line-height: 1.58;
  color: #1a1a1a;
  max-width: 100%;
  margin: 0;
}
.title-block {
  text-align: center;
  border-top: 2.5pt solid #111;
  border-bottom: 1pt solid #111;
  padding: 12pt 8pt 10pt 8pt;
  margin-bottom: 14pt;
}
.title-block h1 {
  font-size: 15.5pt;
  line-height: 1.32;
  margin: 0 0 8pt 0;
  font-weight: 700;
}
.meta {
  font-size: 9.2pt;
  color: #333;
  line-height: 1.5;
}
h2 {
  font-size: 12.2pt;
  font-weight: 700;
  margin-top: 14pt;
  margin-bottom: 6pt;
  border-bottom: 0.6pt solid #ccc;
  padding-bottom: 2pt;
  page-break-after: avoid;
}
h3 {
  font-size: 10.8pt;
  font-weight: 700;
  margin-top: 10pt;
  margin-bottom: 4pt;
  page-break-after: avoid;
}
p {
  margin: 4pt 0 6pt 0;
  text-align: justify;
}
ul, ol {
  margin: 4pt 0 6pt 0;
  padding-left: 18pt;
}
li {
  margin-bottom: 3pt;
}
.abstract-box {
  background: #fafafa;
  border-left: 2.5pt solid #333;
  padding: 8pt 12pt;
  margin: 8pt 0 12pt 0;
  font-size: 9.6pt;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 8pt 0 10pt 0;
  font-size: 8.4pt;
  line-height: 1.35;
  page-break-inside: avoid;
}
thead tr {
  border-top: 1.4pt solid #111;
  border-bottom: 0.8pt solid #111;
  background: #f5f7fa;
}
tbody tr:last-child {
  border-bottom: 1.4pt solid #111;
}
th, td {
  padding: 4pt 4.5pt;
  text-align: left;
  vertical-align: middle;
}
th {
  font-weight: 700;
}
tbody tr:nth-child(even) {
  background: #fbfcfd;
}
figure {
  margin: 10pt 0 12pt 0;
  text-align: center;
  page-break-inside: avoid;
}
figure img {
  max-width: 98%;
  height: auto;
  border: 0.4pt solid #e0e0e0;
}
figcaption {
  font-size: 8.8pt;
  color: #333;
  margin-top: 4pt;
  font-weight: 600;
}
code {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 8.6pt;
  background: #f3f4f6;
  padding: 0.5pt 3pt;
  border-radius: 2pt;
}
pre {
  background: #f6f8fa;
  border: 0.5pt solid #d8dee4;
  border-radius: 3pt;
  padding: 7pt 9pt;
  font-size: 8pt;
  line-height: 1.4;
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-all;
  page-break-inside: avoid;
}
pre code {
  background: transparent;
  padding: 0;
}
.math-block {
  text-align: center;
  font-family: "Times New Roman", Georgia, serif;
  font-style: italic;
  font-size: 10.5pt;
  margin: 7pt 0;
  padding: 4pt 0;
}
.math-inline {
  font-family: "Times New Roman", Georgia, serif;
  font-style: italic;
}
.ref-item {
  font-size: 9.2pt;
  line-height: 1.48;
  padding-left: 22pt;
  text-indent: -22pt;
  margin: 2pt 0 4pt 0;
}
hr {
  border: none;
  border-top: 0.6pt solid #ddd;
  margin: 10pt 0;
}
"""


def _tex_to_html(expr: str) -> str:
    """将报告中的常见 LaTeX 数学记号转换为高可读性的 HTML 排版。"""
    s = html.escape(expr.strip())
    replacements = [
        (r"\hat{\mathbf{a}}", "â"),
        (r"\hat{\mathbf{B}}", "B̂"),
        (r"\hat{\mathbf{h}}", "ĥ"),
        (r"\hat{\beta}", "β̂"),
        (r"\mathbf{1}", "1"),
        (r"\mathbb{R}", "ℝ"),
        (r"\mathcal{O}", "𝒪"),
        (r"\parallel", "‖"),
        (r"\epsilon", "ε"),
        (r"\lambda", "λ"),
        (r"\right)", ")"),
        (r"\left(", "("),
        (r"\times", "×"),
        (r"\Delta", "Δ"),
        (r"\cdot", "·"),
        (r"\odot", "⊙"),
        (r"\quad", "&emsp;"),
        (r"\beta", "β"),
        (r"\big(", "("),
        (r"\big)", ")"),
        (r"\sim", "~"),
        (r"\sum", "Σ"),
        (r"\top", "ᵀ"),
        (r"\log", "<span style='font-style:normal'>log</span>"),
        (r"\mid", "|"),
        (r"\pm", "±"),
        (r"\ll", "≪"),
        (r"\gg", "≫"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\to", "→"),
        (r"\in", "∈"),
        (r"\|", "‖"),
        (r"\;", " "),
        (r"\,", " "),
        (r"\!", ""),
    ]
    # 按键长度降序替换，防止短前缀误伤长命令（如 \to 误替换 \top）
    for old, new in sorted(replacements, key=lambda kv: len(kv[0]), reverse=True):
        s = s.replace(old, new)
    s = re.sub(r"\\mathbf\{([^}]+)\}", r"<b>\1</b>", s)
    s = re.sub(r"\\text\{([^}]+)\}", r"<span style='font-style:normal'>\1</span>", s)
    s = re.sub(r"\\hat\{([^}]+)\}", r"\1&#770;", s)
    s = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9ᵀ])", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    return s


def _render_inline(text: str) -> str:
    """渲染行内代码、数学公式、加粗、斜体与链接。"""
    code_tokens: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        code_tokens.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\x00CODE{len(code_tokens) - 1}\x00"

    text = re.sub(r"`([^`]+)`", _stash_code, text)

    math_tokens: list[str] = []

    def _stash_math(match: re.Match[str]) -> str:
        math_tokens.append(
            f"<span class='math-inline'>{_tex_to_html(match.group(1))}</span>"
        )
        return f"\x00MATH{len(math_tokens) - 1}\x00"

    text = re.sub(r"\$([^$]+)\$", _stash_math, text)
    text = html.escape(text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)

    for idx, tok in enumerate(math_tokens):
        text = text.replace(f"\x00MATH{idx}\x00", tok)
    for idx, tok in enumerate(code_tokens):
        text = text.replace(f"\x00CODE{idx}\x00", tok)
    return text


def markdown_to_academic_html(md_path: Path) -> str:
    """将结构化 Markdown 报告转换为 NeurIPS/ICLR 风格 HTML。"""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    base_dir = md_path.parent.resolve()
    parts: list[str] = []
    idx = 0
    title = ""
    meta_lines: list[str] = []
    in_abstract = False

    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()

        # 标题与顶部元数据块
        if stripped.startswith("# ") and not title:
            title = stripped[2:].strip()
            idx += 1
            while idx < len(lines) and (
                lines[idx].strip().startswith(">") or lines[idx].strip() == ""
            ):
                if lines[idx].strip().startswith(">"):
                    meta_lines.append(lines[idx].strip().lstrip(">").strip())
                idx += 1
            meta_html = "<br/>".join(_render_inline(m) for m in meta_lines)
            parts.append(
                f"<div class='title-block'><h1>{_render_inline(title)}</h1>"
                f"<div class='meta'>{meta_html}</div></div>"
            )
            continue

        if stripped == "---":
            if in_abstract:
                parts.append("</div>")
                in_abstract = False
            idx += 1
            continue

        if stripped == "":
            idx += 1
            continue

        # 代码块
        if stripped.startswith("```"):
            idx += 1
            code_lines: list[str] = []
            while idx < len(lines) and not lines[idx].strip().startswith("```"):
                code_lines.append(lines[idx])
                idx += 1
            idx += 1
            parts.append(
                f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>"
            )
            continue

        # 独立数学公式块
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            parts.append(
                f"<div class='math-block'>{_tex_to_html(stripped[2:-2])}</div>"
            )
            idx += 1
            continue

        # 图片 ![caption](rel_path)
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_match:
            cap, rel = img_match.group(1), img_match.group(2)
            abs_img = (base_dir / rel).resolve()
            parts.append(
                f"<figure><img src='{abs_img.as_uri()}' alt='{html.escape(cap)}'/>"
                f"<figcaption>{_render_inline(cap)}</figcaption></figure>"
            )
            idx += 1
            continue

        # 标题
        if stripped.startswith("## "):
            if in_abstract:
                parts.append("</div>")
                in_abstract = False
            heading = stripped[3:].strip()
            parts.append(f"<h2>{_render_inline(heading)}</h2>")
            if "摘要" in heading:
                parts.append("<div class='abstract-box'>")
                in_abstract = True
            idx += 1
            continue

        if stripped.startswith("### "):
            parts.append(f"<h3>{_render_inline(stripped[4:].strip())}</h3>")
            idx += 1
            continue

        # Markdown 表格
        if (
            stripped.startswith("|")
            and idx + 1 < len(lines)
            and "| :---" in lines[idx + 1]
            or (
                stripped.startswith("|")
                and idx + 1 < len(lines)
                and "| ---" in lines[idx + 1]
            )
        ):
            header_cells = [c.strip() for c in stripped.strip("|").split("|")]
            idx += 2
            body_rows: list[list[str]] = []
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                body_rows.append(
                    [c.strip() for c in lines[idx].strip().strip("|").split("|")]
                )
                idx += 1
            th_html = "".join(f"<th>{_render_inline(c)}</th>" for c in header_cells)
            tr_html = "".join(
                "<tr>" + "".join(f"<td>{_render_inline(c)}</td>" for c in r) + "</tr>"
                for r in body_rows
            )
            parts.append(
                f"<table><thead><tr>{th_html}</tr></thead><tbody>{tr_html}</tbody></table>"
            )
            continue

        # 无序列表
        if stripped.startswith("- "):
            items: list[str] = []
            while idx < len(lines) and lines[idx].strip().startswith("- "):
                items.append(f"<li>{_render_inline(lines[idx].strip()[2:])}</li>")
                idx += 1
            parts.append("<ul>" + "".join(items) + "</ul>")
            continue

        # 有序列表（保留起始序号，避免跨公式块时编号重置为 1）
        ol_match = re.match(r"^(\d+)\.\s+", stripped)
        if ol_match:
            start_num = int(ol_match.group(1))
            items = []
            while idx < len(lines) and re.match(r"^\d+\.\s+", lines[idx].strip()):
                item_txt = re.sub(r"^\d+\.\s+", "", lines[idx].strip())
                items.append(f"<li>{_render_inline(item_txt)}</li>")
                idx += 1
            start_attr = f" start='{start_num}'" if start_num != 1 else ""
            parts.append(f"<ol{start_attr}>" + "".join(items) + "</ol>")
            continue

        # 参考文献条目（形如 [1] Author...）
        if re.match(r"^\[\d+\]\s+", stripped):
            parts.append(f"<p class='ref-item'>{_render_inline(stripped)}</p>")
            idx += 1
            continue

        # 普通段落（保留 Markdown 行尾双空格硬换行）
        para_parts: list[str] = [_render_inline(stripped)]
        hard_break = line.rstrip("\r\n").endswith("  ")
        idx += 1
        while (
            idx < len(lines)
            and lines[idx].strip() != ""
            and not lines[idx]
            .strip()
            .startswith(("#", "|", "- ", "```", "![", "$$", "---"))
            and not re.match(r"^\d+\.\s+", lines[idx].strip())
            and not re.match(r"^\[\d+\]\s+", lines[idx].strip())
        ):
            sep = "<br/>" if hard_break else " "
            para_parts.append(sep + _render_inline(lines[idx].strip()))
            hard_break = lines[idx].rstrip("\r\n").endswith("  ")
            idx += 1
        parts.append(f"<p>{''.join(para_parts)}</p>")

    if in_abstract:
        parts.append("</div>")

    return (
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'/>"
        f"<title>{html.escape(title)}</title><style>{ACADEMIC_CSS}</style>"
        f"</head><body>{''.join(parts)}</body></html>"
    )


def main() -> None:
    """将指定 Markdown 报告编译为 HTML 并调用 Chrome Headless 生成 PDF。"""
    parser = argparse.ArgumentParser(
        description="构建 NeurIPS/ICLR 风格学术 PDF 报告。"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("paper/EfficientViM_CIFAR100_复现研究报告.md"),
        help="输入 Markdown 报告路径。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("paper/EfficientViM_CIFAR100_复现研究报告.pdf"),
        help="输出 PDF 路径。",
    )
    args = parser.parse_args()

    html_content = markdown_to_academic_html(args.input)
    tmp_html = args.output.with_suffix(".html")
    tmp_html.write_text(html_content, encoding="utf-8")

    if not CHROME_BIN.exists():
        raise FileNotFoundError(f"Chrome binary not found at {CHROME_BIN}")

    cmd = [
        str(CHROME_BIN),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={args.output.resolve()}",
        tmp_html.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)
    tmp_html.unlink(missing_ok=True)
    size_kb = args.output.stat().st_size / 1024
    print(f"Generated academic PDF: {args.output} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
