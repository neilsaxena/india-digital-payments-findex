"""
06_export_pdf.py
Renders the Global Findex 2021 (India) Research Brief into a publication-grade A4 PDF
(report/Global_Findex_India_2021_Brief.pdf) with all 8 300-DPI figures embedded as
base64 data URIs via headless Google Chrome.
"""

import base64
import html
import re
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MD_PATH = BASE_DIR / "report" / "Global_Findex_India_2021_Brief.md"
FIG_DIR = BASE_DIR / "outputs" / "figures"
OUT_HTML = BASE_DIR / "report" / "_brief_print.html"
OUT_PDF = BASE_DIR / "report" / "Global_Findex_India_2021_Brief.pdf"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def img_to_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def clean_inline(text: str) -> str:
    """Convert minimal inline markdown (bold, italic, code, LaTeX math) to crisp HTML."""
    # Exact literal LaTeX replacements (NO backslash stripping!)
    replacements = [
        (r"$N = 3,000$", "<em>N</em> = 3,000"),
        (r"$n = 2,964$", "<em>n</em> = 2,964"),
        (r"$n = 2,306$", "<em>n</em> = 2,306"),
        (r"$n = 1,492$", "<em>n</em> = 1,492"),
        (r"$n = 1,087$", "<em>n</em> = 1,087"),
        (r"$n = 822$", "<em>n</em> = 822"),
        (r"$n = 672$", "<em>n</em> = 672"),
        (r"$n_{\text{eff}} = 2,230.8$", "<em>n</em><sub>eff</sub> = 2,230.8"),
        (r"$n_{\text{eff}}$", "<em>n</em><sub>eff</sub>"),
        (r"$\sum w_i = 3,000.0$", "&Sigma;<em>w</em><sub>i</sub> = 3,000.0"),
        (r"$0.217$–$2.417$", "0.217–2.417"),
        (r"$p < 10^{-6}$", "<em>p</em> &lt; 10<sup>&minus;6</sup>"),
        (r"$p < 10^{-17}$", "<em>p</em> &lt; 10<sup>&minus;17</sup>"),
        (r"$p < 10^{-70}$", "<em>p</em> &lt; 10<sup>&minus;70</sup>"),
        (r"$p = 1.4 \times 10^{-7}$", "<em>p</em> = 1.4 &times; 10<sup>&minus;7</sup>"),
        (r"$p = 2.9 \times 10^{-11}$", "<em>p</em> = 2.9 &times; 10<sup>&minus;11</sup>"),
        (r"$p = 1.8 \times 10^{-18}$", "<em>p</em> = 1.8 &times; 10<sup>&minus;18</sup>"),
        (r"$p = 1.5 \times 10^{-5}$", "<em>p</em> = 1.5 &times; 10<sup>&minus;5</sup>"),
        (r"$p = 5.6 \times 10^{-11}$", "<em>p</em> = 5.6 &times; 10<sup>&minus;11</sup>"),
        (r"$\chi^2 = 0.00, p = 0.980$", "&chi;<sup>2</sup> = 0.00, <em>p</em> = 0.980"),
        (r"$\chi^2$", "&chi;<sup>2</sup>"),
        (r"$OR = 0.533, p = 0.0012$", "<em>OR</em> = 0.533, <em>p</em> = 0.0012"),
        (r"$OR = 0.533$", "<em>OR</em> = 0.533"),
        (r"$OR = 0.602$", "<em>OR</em> = 0.602"),
        (r"$R^2 = 0.249$", "<em>R</em><sup>2</sup> = 0.249"),
        (r"$R^2 = 0.316$", "<em>R</em><sup>2</sup> = 0.316"),
        (r"$R^2 = 0.474$", "<em>R</em><sup>2</sup> = 0.474"),
        (r"$R^2 = 0.088$", "<em>R</em><sup>2</sup> = 0.088"),
        (r"$R^2 = 0.134$", "<em>R</em><sup>2</sup> = 0.134"),
        (r"$R^2 = 0.222$", "<em>R</em><sup>2</sup> = 0.222"),
        (r"$R^2 = 0.064$", "<em>R</em><sup>2</sup> = 0.064"),
        (r"$R^2 = 0.090$", "<em>R</em><sup>2</sup> = 0.090"),
        (r"$\rightarrow$", "&rarr;"),
        (r"$\alpha = 0.05$", "&alpha; = 0.05"),
        (r"$80\%$", "80%"),
        (r"$\text{DEFF} = 1 + (m - 1)\rho$", "DEFF = 1 + (<em>m</em> &minus; 1)&rho;"),
        (r"$^{***}\ p<0.001,\ ^{**}\ p<0.01,\ ^{*}\ p<0.05$", "<sup>***</sup> <em>p</em>&lt;0.001, <sup>**</sup> <em>p</em>&lt;0.01, <sup>*</sup> <em>p</em>&lt;0.05"),
        (r"$^{***}$", "<sup>***</sup>"),
        (r"$^{**}$", "<sup>**</sup>"),
        (r"$^{*}$", "<sup>*</sup>"),
        (r"$-5.98^{***}$", "&minus;5.98<sup>***</sup>"),
        (r"$-4.25^{***}$", "&minus;4.25<sup>***</sup>"),
        (r"$-2.93^{**}$", "&minus;2.93<sup>**</sup>"),
        (r"$-2.73^{*}$", "&minus;2.73<sup>*</sup>"),
        (r"$-2.51^{*}$", "&minus;2.51<sup>*</sup>"),
        (r"$-5.91^{***}$", "&minus;5.91<sup>***</sup>"),
        (r"$-3.53^{*}$", "&minus;3.53<sup>*</sup>"),
        (r"$-11.41^{***}$", "&minus;11.41<sup>***</sup>"),
        (r"$-15.44^{***}$", "&minus;15.44<sup>***</sup>"),
        (r"$+4.63^{**}$", "+4.63<sup>**</sup>"),
        (r"$+14.06^{***}$", "+14.06<sup>***</sup>"),
        (r"$+7.61^{***}$", "+7.61<sup>***</sup>"),
        (r"$+20.60^{***}$", "+20.60<sup>***</sup>"),
        (r"$+3.18^{*}$", "+3.18<sup>*</sup>"),
        (r"$+3.20^{**}$", "+3.20<sup>**</sup>"),
        (r"$+4.67^{*}$", "+4.67<sup>*</sup>"),
        (r"$-13.4$", "&minus;13.4"),
        (r"$-12.0$", "&minus;12.0"),
        (r"$-16.1$", "&minus;16.1"),
        (r"$-5.91$", "&minus;5.91"),
        (r"$-2.30$", "&minus;2.30"),
        (r"$-4.25$", "&minus;4.25"),
        (r"$-2.93$", "&minus;2.93"),
        (r"$-2.51$", "&minus;2.51"),
        (r"$-0.40$", "&minus;0.40"),
        (r"$-1.11$", "&minus;1.11"),
        (r"$-6.75$", "&minus;6.75"),
        (r"$-7.13$", "&minus;7.13"),
        (r"$+5.38$", "+5.38"),
        (r"$+0.07$", "+0.07"),
        (r"$+1.11$", "+1.11"),
        (r"$+32.6$", "+32.6"),
        (r"$+18.7$", "+18.7"),
        (r"$+3.0$", "+3.0"),
        (r"$+5.0$", "+5.0"),
        (r"$+6.0$", "+6.0"),
        (r"$0.0758$", "0.0758"),
    ]
    t = text
    for pat, rep in replacements:
        t = t.replace(pat, rep)
    # Catch any remaining simple $x$ tokens cleanly (convert \rightarrow, \times, superscripts, etc.)
    def _fallback_math(m):
        inner = m.group(1)
        inner = (
            inner.replace(r"\rightarrow", "&rarr;")
            .replace(r"\times", "&times;")
            .replace(r"\chi^2", "&chi;<sup>2</sup>")
            .replace(r"\%", "%")
            .replace(r"\ ", " ")
            .replace("-", "&minus;")
        )
        inner = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", inner)
        inner = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", inner)
        return inner if "<sup>" in inner or "<sub>" in inner else f"<em>{inner}</em>"
    t = re.sub(r"\$([^$]+)\$", _fallback_math, t)
    # Inline code
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    # Bold + italic (handle nested italic inside bold gracefully)
    t = re.sub(r"\*\*\*([^*]+)\*\*\*", r"<strong><em>\1</em></strong>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", t)
    return t


def md_to_html_body(md_text: str) -> str:
    lines = md_text.splitlines()
    out = []
    in_ul = False
    in_ol = False
    in_table = False
    table_rows = []
    fig_counter = 0

    def flush_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    def flush_table():
        nonlocal in_table, table_rows
        if not in_table or not table_rows:
            return
        header = table_rows[0]
        body = [r for r in table_rows[1:] if not all(re.fullmatch(r"[:\-\s]+", c) for c in r)]
        out.append("<table><thead><tr>")
        for cell in header:
            out.append(f"<th>{clean_inline(cell.strip())}</th>")
        out.append("</tr></thead><tbody>")
        for r in body:
            out.append("<tr>")
            for cell in r:
                out.append(f"<td>{clean_inline(cell.strip())}</td>")
            out.append("</tr>")
        out.append("</tbody></table>")
        in_table = False
        table_rows = []

    for line in lines:
        s = line.strip()
        # Skip the markdown H1/subtitle block (rendered in the custom cover masthead)
        if s.startswith("# From bank accounts to everyday digital payments"):
            continue
        if s.startswith("Analytical research brief using World Bank"):
            continue

        if s == "---":
            flush_lists()
            flush_table()
            out.append('<hr class="section-rule">')
            continue

        if s.startswith("|") and s.endswith("|"):
            flush_lists()
            in_table = True
            table_rows.append([c for c in s.strip("|").split("|")])
            continue
        elif in_table:
            flush_table()

        img_m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", s)
        if img_m:
            flush_lists()
            caption, rel_path = img_m.group(1), img_m.group(2)
            abs_img = (MD_PATH.parent / rel_path).resolve()
            if abs_img.exists():
                num_m = re.search(r"fig(\d+)_", abs_img.name)
                fig_num = num_m.group(1) if num_m else str(fig_counter + 1)
                fig_counter += 1
                uri = img_to_data_uri(abs_img)
                out.append(
                    f'<figure class="fig-card"><img src="{uri}" alt="{html.escape(caption)}">'
                    f'<figcaption><strong>Figure {fig_num}.</strong> {html.escape(caption)}</figcaption></figure>'
                )
            continue

        if s.startswith("## "):
            flush_lists()
            out.append(f"<h2>{clean_inline(s[3:])}</h2>")
        elif s.startswith("### "):
            flush_lists()
            out.append(f"<h3>{clean_inline(s[4:])}</h3>")
        elif s.startswith("- "):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{clean_inline(s[2:])}</li>")
        elif re.match(r"^\d+\.\s+", s):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            start_num = int(re.match(r"^(\d+)\.", s).group(1))
            if not in_ol:
                out.append(f'<ol start="{start_num}">')
                in_ol = True
            content = re.sub(r"^\d+\.\s+", "", s)
            out.append(f"<li>{clean_inline(content)}</li>")
        elif s == "":
            flush_lists()
        else:
            flush_lists()
            out.append(f"<p>{clean_inline(s)}</p>")

    flush_lists()
    flush_table()
    return "\n".join(out)


PRINT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Global Findex 2021 India — Research Brief</title>
<style>
  @page {
    size: A4;
    margin: 15mm 14mm 16mm 14mm;
    @bottom-left {
      content: "Global Findex 2021 (India) · Independent Research Brief";
      font-family: -apple-system, Helvetica Neue, Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }
    @bottom-right {
      content: "Page " counter(page) " of " counter(pages);
      font-family: -apple-system, Helvetica Neue, Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }
  }
  @page :first { margin-top: 12mm; }

  * { box-sizing: border-box; }
  body {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 9.2pt;
    line-height: 1.5;
    color: #1e293b;
    margin: 0;
  }

  /* Cover Masthead */
  .masthead {
    border-top: 5px solid #1b365d;
    border-bottom: 1.5px solid #cbd5e1;
    padding: 12px 0 14px 0;
    margin-bottom: 14px;
    font-family: -apple-system, Helvetica Neue, Arial, sans-serif;
  }
  .kicker {
    font-size: 7.5pt;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #0f766e;
    margin-bottom: 6px;
  }
  .masthead h1 {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 18pt;
    line-height: 1.22;
    color: #0f172a;
    margin: 0 0 8px 0;
    letter-spacing: -0.015em;
  }
  .meta-line {
    font-size: 8.2pt;
    color: #475569;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }

  /* KPI Strip on Cover */
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin: 12px 0 14px 0;
    font-family: -apple-system, Helvetica Neue, Arial, sans-serif;
    page-break-inside: avoid;
  }
  .kpi {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 3.5px solid #1b365d;
    border-radius: 5px;
    padding: 8px 10px;
  }
  .kpi.coral { border-left-color: #c2410c; }
  .kpi.teal { border-left-color: #0f766e; }
  .kpi .k { font-size: 6.7pt; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; font-weight: 700; }
  .kpi .v { font-size: 14pt; font-weight: 800; color: #0f172a; margin: 1px 0; }
  .kpi .s { font-size: 6.8pt; color: #64748b; }

  h2 {
    font-family: -apple-system, Helvetica Neue, Arial, sans-serif;
    font-size: 12pt;
    font-weight: 750;
    color: #1b365d;
    margin: 16px 0 6px 0;
    padding-bottom: 3px;
    border-bottom: 1px solid #e2e8f0;
    page-break-after: avoid;
  }
  h3 {
    font-family: -apple-system, Helvetica Neue, Arial, sans-serif;
    font-size: 9.8pt;
    font-weight: 700;
    color: #0f172a;
    margin: 11px 0 4px 0;
    page-break-after: avoid;
  }
  p { margin: 0 0 6.5px 0; text-align: justify; }
  p:last-of-type { text-align: left; }
  ul, ol { margin: 4px 0 8px 0; padding-left: 18px; }
  li { margin-bottom: 3.5px; }
  code {
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 7.7pt;
    background: #f1f5f9;
    padding: 1px 3px;
    border-radius: 3px;
    color: #1b365d;
  }
  hr.section-rule {
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 12px 0;
  }

  table {
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 11px 0;
    font-family: -apple-system, Helvetica Neue, Arial, sans-serif;
    font-size: 7.8pt;
    page-break-inside: avoid;
  }
  th {
    background: #1b365d;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 5px 7px;
  }
  td {
    padding: 4.5px 7px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: top;
  }
  tr:nth-child(even) td { background: #f8fafc; }

  figure.fig-card {
    margin: 9px 0 11px 0;
    padding: 6px;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    background: #ffffff;
    page-break-inside: avoid;
  }
  figure.fig-card img {
    width: 100%;
    height: auto;
    display: block;
  }
  figcaption {
    font-family: -apple-system, Helvetica Neue, Arial, sans-serif;
    font-size: 7.5pt;
    color: #475569;
    margin-top: 4px;
    text-align: center;
  }
</style>
</head>
<body>
  <div class="masthead">
    <div class="kicker">Independent Research Brief · World Bank Global Findex 2021 (India)</div>
    <h1>From bank accounts to everyday digital payments: What India's Global Findex 2021 data shows</h1>
    <div class="meta-line">
      <span><strong>Data:</strong> World Bank Global Findex 2021 (India microdata)</span>
      <span><strong>Sample:</strong> N = 3,000 adults (15+), 119 variables, survey-weighted</span>
    </div>
  </div>

  <div class="kpi-strip">
    <div class="kpi"><div class="k">Account Ownership</div><div class="v">77.5%</div><div class="s">Gender parity (p = 0.980)</div></div>
    <div class="kpi coral"><div class="k">FI Account Dormancy</div><div class="v">36.1%</div><div class="s">42.4% F vs 30.2% M</div></div>
    <div class="kpi teal"><div class="k">Any Digital Pay (12m)</div><div class="v">34.9%</div><div class="s">28.0% F vs 41.4% M</div></div>
    <div class="kpi coral"><div class="k">Merchant Digital Pay</div><div class="v">11.9%</div><div class="s">5.7% F (3.1% Rural F)</div></div>
  </div>

  __BODY__
</body>
</html>
"""


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = md_to_html_body(md_text)
    full_html = PRINT_TEMPLATE.replace("__BODY__", body_html)
    OUT_HTML.write_text(full_html, encoding="utf-8")

    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        f"file://{OUT_HTML}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not OUT_PDF.exists():
        raise RuntimeError(f"Chrome PDF export failed (rc={res.returncode}): {res.stderr}")
    size_mb = OUT_PDF.stat().st_size / (1024 * 1024)
    print(f"Exported publication-grade PDF: {OUT_PDF} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
