# -*- coding: utf-8 -*-
"""Generate docs/js/i18n.js (all page texts, Chinese + English) from cal_H_app.py.

The module-level constants TXT, REGIME, DIST_NAME, DIST_SHORT, DIST_NOTE, PARAMS, GROUPS,
SENS_KEYS and METHOD_TXT are read from cal_H_app.py with the ast module (the Streamlit
app is not imported or run), so the static page carries the texts over verbatim.
Strings that cal_H_app.py writes inline in the page code are listed in INLINE below
(copied verbatim); strings the static page needs in addition are in ADDED.

METHOD_TXT (Markdown with inline HTML) is converted to HTML here: blank lines separate
paragraphs, **x** -> <strong>, *x* -> <em>; a line break inside a paragraph becomes a space,
except in the Chinese text between two CJK characters / CJK punctuation.

Usage:  python tools/gen_i18n.py
"""
import ast
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import ogd_model as om  # noqa: E402

APP = os.path.join(ROOT, "cal_H_app.py")
OUT = os.path.join(ROOT, "docs", "js", "i18n.js")
NAMES = ("TXT", "REGIME", "DIST_NAME", "DIST_SHORT", "DIST_NOTE", "PARAMS", "GROUPS", "SENS_KEYS",
         "METHOD_TXT")

# Texts written inline in cal_H_app.py (verbatim), (cn, en)
INLINE = {
    "plateau_hi_dc": "d<sub>c</sub>",
    "plateau_hi_kw": "D<sub>Kw</sub>",
    "plateau_note": ("本例中 {lo}–{hi} m（D_EC′ 至 {hi_name}）均不减产。",
                     " Here yield is not reduced from {lo} to {hi} m (D_EC′ to {hi_name})."),
    "ks1": ("Ks 达到 1", "Ks = 1"),
    "kw1": ("Kw 达到 1", "Kw = 1"),
    "band_legend": ("减产 ≤ 5%", "Yield loss ≤ 5%"),
    "shares": [("最优埋深在 D*（式13）", "Optimum at D* (Eq. 13)"),
               ("最优埋深在 D_EC′", "Optimum at D_EC′"),
               ("最优埋深在 D_Kw", "Optimum at D_Kw"),
               ("最优埋深在 dc", "Optimum at dc")],
    "method_cap": ("D* 为两种埋深弹性相等处的埋深；D<sub>EC′</sub>、D<sub>Kw</sub> 分别为盐分系数、水分系数刚达到 1 时的埋深；"
                   "d<sub>c</sub> 为生态红线。完整推导见论文。",
                   "D*: depth where the two elasticities are equal; D<sub>EC′</sub>, D<sub>Kw</sub>: depths at which the "
                   "salinity and water coefficients reach one; d<sub>c</sub>: ecological threshold. See the paper for the derivation."),
    "iso_title": ("全球潜水植被利用地下水的研究（稳定同位素）",
                  "Studies identifying groundwater use by vegetation (stable isotopes)"),
    "iso_caption": "Orellana, F., Verma, P., Loheide, S. P., Daly, E. (2012). Rev. Geophys. 50, RG3003, Table 2.",
    "citation": "Ma, Y., Zhu, T., Cai, X. Optimal Groundwater Depth in Arid Irrigation Areas: "
                "A Closed-form Solution. (under revision)",
}

# Texts the static page needs in addition (not in cal_H_app.py)
ADDED = {
    "computing": ("计算中…", "Computing…"),
    "params_toggle": ("参数设置", "Parameters"),
    "lang_group": ("语言", "Language"),
    "help": ("说明", "Help"),
    "dec": ("减小", "Decrease"),
    "inc": ("增大", "Increase"),
    "tabs_label": ("内容", "Sections"),
    "mc_failed": ("抽样计算失败，请调整参数后重试。", "The sampling run failed; please adjust the inputs and try again."),
    "no_plotly": ("图表库未能加载，请刷新页面。", "The chart library could not be loaded; please reload the page."),
    "no_perc": ("当前参数下年渗漏量 L = 0（没有淋洗），盐分平衡无定义，下列结果没有意义。请检查灌溉、降水与渗漏系数。",
                "With these inputs the annual percolation L is 0 (no leaching), so the salt balance is undefined "
                "and the results below are not meaningful. Please check the irrigation, rainfall and percolation inputs."),
}


def extract():
    src = open(APP, encoding="utf-8").read()
    tree = ast.parse(src)
    ns = {"om": om}
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in NAMES:
                code = compile(ast.Expression(node.value), APP, "eval")
                found[name] = eval(code, ns)  # literals plus om.<REGIME CODE> only
    missing = set(NAMES) - set(found)
    if missing:
        raise SystemExit(f"not found in cal_H_app.py: {sorted(missing)}")
    return found


def md_to_html(md, lang):
    paras = [p for p in re.split(r"\n\s*\n", md.strip()) if p.strip()]
    out = []
    for p in paras:
        text = ""
        for line in (ln.strip() for ln in p.strip().splitlines()):
            # Markdown soft break = space; dropped in the Chinese text between CJK characters
            spaced = lang != "cn" or re.search(r"[A-Za-z0-9>)*]$", text) or re.match(r"[A-Za-z0-9<(*]", line)
            text = (text + (" " if spaced else "") + line) if text else line
        text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
        out.append(f"<p>{text}</p>")
    return "\n".join(out)


def main():
    f = extract()
    data = {
        "TXT": f["TXT"],
        "REGIME": {str(k): v for k, v in f["REGIME"].items()},
        "DIST_NAME": f["DIST_NAME"],
        "DIST_SHORT": f["DIST_SHORT"],
        "DIST_NOTE": f["DIST_NOTE"],
        "PARAMS": f["PARAMS"],
        "GROUPS": f["GROUPS"],
        "SENS_KEYS": f["SENS_KEYS"],
        "METHOD_HTML": [md_to_html(f["METHOD_TXT"]["cn"], "cn"), md_to_html(f["METHOD_TXT"]["en"], "en")],
        "INLINE": INLINE,
        "ADDED": ADDED,
    }
    body = json.dumps(data, ensure_ascii=False, indent=1)
    js = ("/* All page texts (Chinese, English). GENERATED by tools/gen_i18n.py from cal_H_app.py;\n"
          " * edit cal_H_app.py (or INLINE / ADDED in the generator) and re-run, do not edit by hand.\n"
          " * Pairs are [cn, en]. PARAMS rows: [key, group, [label], unit, min, max, step, format, [help]]. */\n"
          "window.OGD_I18N = " + body + ";\n")
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(js)
    print(f"wrote {OUT} ({len(js.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    main()
