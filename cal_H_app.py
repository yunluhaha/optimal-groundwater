# -*- coding: utf-8 -*-
"""Optimal groundwater depth calculator (Streamlit).

Model: ogd_model.py (closed form of the revised manuscript, 5 Dec 2026).
Run locally:  streamlit run cal_H_app.py
"""
import json

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import ogd_model as om

st.set_page_config(page_title="Optimal Groundwater Depth · 最优地下水埋深", page_icon="💧",
                   layout="wide", initial_sidebar_state="auto")

# ---------------------------------------------------------------------------
# Palette (water = blue, salinity = brown; readable for colour-blind viewers)
# ---------------------------------------------------------------------------
INK, MUTED, GRID, BAND = "#1f2937", "#6b7280", "#eceff3", "rgba(43,108,176,0.10)"
WATER, SALT, YIELD, ACCENT = "#2b6cb0", "#a0522d", "#1f2937", "#2b6cb0"

st.markdown("""
<style>
.block-container {padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1240px;}
#MainMenu, footer {visibility: hidden;}
h1, h2, h3 {letter-spacing: -0.01em;}
.app-title {font-size: 1.55rem; font-weight: 650; color: #111827; margin: 0; line-height: 1.3;}
.app-sub {color: #6b7280; font-size: 0.92rem; margin: 0.25rem 0 0;}
.kpi {border: 1px solid #e5e7eb; border-radius: 10px; padding: 14px 16px; background: #fff; height: 100%;}
.kpi .k {font-size: 0.80rem; color: #6b7280; margin-bottom: 4px;}
.kpi .v {font-size: 1.45rem; font-weight: 600; color: #111827; font-variant-numeric: tabular-nums; line-height: 1.2;}
.kpi .s {font-size: 0.78rem; color: #6b7280; margin-top: 4px;}
.hero {border: 1px solid #d6e2ef; border-left: 4px solid #2b6cb0; border-radius: 10px; padding: 16px 20px;
       background: #f7fafd; height: 100%;}
.hero .k {font-size: 0.85rem; color: #4b5563;}
.hero .v {font-size: 2.6rem; font-weight: 650; color: #1e4e80; font-variant-numeric: tabular-nums; line-height: 1.15;}
.hero .v small {font-size: 1.1rem; font-weight: 500; color: #4b5563;}
.tag {display: inline-block; font-size: 0.76rem; padding: 2px 9px; border-radius: 999px; margin-top: 6px;
      background: #e8f0f9; color: #1e4e80; border: 1px solid #c9daee;}
.tag.warn {background: #fbf1ea; color: #8a4a22; border-color: #ecd2c0;}
.hero .note {font-size: 0.83rem; color: #4b5563; margin-top: 8px; line-height: 1.55;}
.sec {font-size: 1.02rem; font-weight: 600; color: #111827; margin: 1.4rem 0 0.4rem;}
.cap {font-size: 0.82rem; color: #6b7280; line-height: 1.55;}
table.plain {border-collapse: collapse; width: 100%; font-size: 0.86rem; font-variant-numeric: tabular-nums;}
table.plain th {text-align: left; font-weight: 600; color: #4b5563; border-bottom: 1px solid #d1d5db; padding: 6px 8px;}
table.plain td.nw, table.plain th {white-space: nowrap;}
table.plain td {border-bottom: 1px solid #eef0f3; padding: 6px 8px; color: #1f2937;}
[data-testid="stSidebar"] [data-testid="stExpander"] details summary p {font-weight: 600;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
TXT = {
    "title": ("干旱灌区最优地下水埋深计算器", "Optimal Groundwater Depth Calculator for Arid Irrigation Areas"),
    "sub": ("干旱灌区最优地下水埋深的闭式解：兼顾作物供水、根区盐分与依赖地下水的天然植被。",
            "Closed-form optimal groundwater depth for arid irrigation districts, balancing crop water supply, "
            "root-zone salinity and groundwater-dependent vegetation."),
    "preset": ("参数预设", "Parameter preset"),
    "custom": ("自定义", "Custom"),
    "modified": ("参数已修改", "Parameters modified"),
    "reset": ("恢复预设值", "Reset to preset"),
    "tab_res": ("计算结果", "Result"), "tab_sens": ("参数影响", "Parameter effects"),
    "tab_dist": ("典型灌区", "Districts"), "tab_method": ("模型说明", "Method"),
    "dopt": ("最优地下水埋深", "Optimal groundwater depth"),
    "band5": ("减产 ≤ 5% 的埋深区间", "Depths with yield loss ≤ 5%"),
    "ymax": ("最优埋深处相对产量", "Relative yield at optimum"),
    "kskw": ("盐分系数 Ks / 水分系数 Kw", "Salinity Ks / water Kw coefficient"),
    "depth": ("地下水埋深 (m)", "Groundwater depth (m)"),
    "coef": ("系数 / 相对产量", "Coefficient / relative yield"),
    "elas": ("对埋深的弹性", "Elasticity to depth"),
    "fig1": ("产量系数随埋深的变化", "Yield coefficients versus depth"),
    "fig2": ("埋深弹性 GDE_W 与 GDE_S", "Depth elasticities GDE_W and GDE_S"),
    "fig_cap": ("阴影为减产 ≤ 5% 的埋深区间。", "Shaded: depths with yield loss ≤ 5%."),
    "bands": ("不同减产容许度下的埋深区间", "Depth ranges for a given yield loss"),
    "loss": ("容许减产", "Yield loss"), "range": ("埋深区间 (m)", "Depth range (m)"),
    "crit": ("关键埋深", "Characteristic depths"),
    "noyield": ("当前参数下各埋深产量均为零，请检查参数。", "Yield is zero at every depth with these parameters; please check the inputs."),
    "download": ("下载参数与结果 (JSON)", "Download inputs and results (JSON)"),
    "sens_param": ("改变的参数", "Parameter to vary"),
    "sens_cap": ("其余参数保持当前值；阴影为减产 ≤ 5% 区间。",
                 "Other parameters held at current values; shaded: yield loss ≤ 5%."),
    "mc": ("参数联合不确定性", "Joint parameter uncertainty"),
    "mc_mode": ("取值范围", "Ranges"),
    "mc_paper": ("论文中的灌区范围", "District ranges from the paper"),
    "mc_rel": ("当前值上下浮动", "± around current values"),
    "mc_relw": ("浮动幅度", "Relative range"),
    "mc_cap": ("所有参数按三角分布联合抽样，dc 固定。",
               "All parameters sampled jointly (triangular distributions); dc fixed."),
    "mc_q": ("最优埋深 均值（25%–75% 分位）", "Optimal depth, mean (25th–75th percentile)"),
    "mc_share": ("最优埋深所在位置", "Where the optimum lies"),
    "mc_cov": ("参数不确定下的管理区间", "Management band under parameter uncertainty"),
    "mc_cov5": ("≥80% 的组合减产 ≤ 5%", "Yield loss ≤ 5% in ≥ 80% of combinations"),
    "mc_cov10": ("≥90% 的组合减产 ≤ 10%", "Yield loss ≤ 10% in ≥ 90% of combinations"),
    "mc_cov_cap": ("减产相对各参数组合自身的最高产量。",
                   "Loss relative to each combination's own maximum yield."),
    "mc_nopreset": ("自定义参数没有论文范围，已改用当前值 ±10%。", "Custom parameters have no ranges in the paper; using ±10 % around current values."),
    "count": ("组数", "Samples"),
    "dist_cap": ("点击灌区按钮载入其参数。D_opt 为参数中值下的结果；最后一列为论文表3按参数范围联合抽样得到的均值与 25%–75% 分位。",
                 "Click a district to load its parameters. D_opt is computed at mid-range values; the last column gives the mean "
                 "and 25th–75th percentiles from joint sampling over the paper's ranges (Table 3)."),
    "loaded": ("已载入", "Loaded"),
    "col_d": ("灌区", "District"), "col_case": ("情形", "Case"),
    "col_rep": ("最优埋深 均值（P25–P75），论文表3", "Optimal depth, mean (P25–P75), paper Table 3"),
    "eco": ("生态红线", "Ecological threshold"),
    "crop": ("作物", "Crop"),
    "crop_custom": ("自定义取值", "Custom values"),
    "crop_note": ("EC′、b、Ky 取 FAO-56 表23–24 的值；作物需水量 Wm 与灌水量请改为当地该作物的数值。",
                  "EC′, b and Ky from FAO-56 Tables 23–24; set the crop water requirement Wm and irrigation "
                  "amounts to local values for this crop."),
}
REGIME = {  # name, explanation
    om.INTERIOR: (("两弹性相等的内部最优", "Interior optimum, GDE_W = GDE_S"),
                  ("盐分与供水同时限制产量，最优埋深处两者的边际影响相等。",
                   "Salinity and water supply both limit yield; at the optimum their marginal effects balance.")),
    om.SALINITY: (("盐分界限 D_EC′", "Salinity bound D_EC′"),
                  ("再加深已不能降低盐分胁迫，却继续减少毛管供水，最优埋深为根区盐分恰好降到耐盐阈值 EC′ 的深度。",
                   "Below this depth salinity no longer reduces yield but capillary supply keeps falling; the optimum is where root-zone salinity reaches EC′.")),
    om.PLATEAU: (("盐分界限 D_EC′（其下不减产）", "Salinity bound D_EC′ (no loss below it)"),
                 ("D_EC′ 以下盐分不再减产，作物需水仍能满足；最优埋深取无减产区间的最浅处 D_EC′。",
                  "Below D_EC′ salinity no longer reduces yield and the crop water requirement is still met; the optimum is D_EC′, the shallowest depth with no loss.")),
    om.WATER: (("水分界限 D_Kw", "Water bound D_Kw"),
               ("再抬高水位不增加可用水量，只增加盐分，最优埋深为灌溉、降水与毛管上升恰好满足作物需水的深度。",
                "A shallower water table adds no usable water but more salt; the optimum is where irrigation, rain and capillary rise just meet the requirement.")),
    om.ECO: (("生态红线 dc 约束", "Ecological threshold dc binding"),
             ("经济最优深于生态红线，埋深取 dc 以保护依赖地下水的天然植被。",
              "The economic optimum lies below the ecological threshold; the depth is held at dc to protect groundwater-dependent vegetation.")),
}
DIST_NAME = {
    "hetao": ("河套灌区（解放闸）", "Hetao Irrigation District"),
    "qingtongxia": ("青铜峡灌区", "Qingtongxia Irrigation District"),
    "fergana": ("费尔干纳盆地（锡尔河下游）", "Fergana Basin (Lower Syr Darya)"),
    "indus": ("印度河平原（信德省）", "Indus Plain (Sindh)"),
    "nile": ("尼罗河三角洲北部", "Northern Nile Delta"),
}
DIST_SHORT = {"hetao": ("河套", "Hetao"), "qingtongxia": ("青铜峡", "Qingtongxia"), "fergana": ("费尔干纳", "Fergana"),
              "indus": ("印度河", "Indus"), "nile": ("尼罗河", "Nile")}
DIST_NOTE = {
    "hetao": ("论文主算例：春小麦。", "Main case of the paper: spring wheat."),
    "qingtongxia": ("宁夏引黄灌区，冬灌参与洗盐。", "Yellow River diversion district in Ningxia; winter irrigation leaches salt."),
    "fergana": ("冬季洗盐灌溉，灌溉水矿化度较高。", "Winter leaching irrigation; relatively saline irrigation water."),
    "indus": ("夏季作物灌水（Ia）淋洗根区，只有水位浅于 D_EC′ 时盐分才减产；实际的浅水位界限由渍害决定，模型未纳入。",
              "Summer-crop irrigation (Ia) leaches the root zone, so salinity reduces yield only above D_EC′; in practice the "
              "shallow limit is set by waterlogging, which the model does not include."),
    "nile": ("结果只适用于远离海岸、不受海水入侵影响的区域。",
             "Results apply only away from the coast, outside the reach of seawater intrusion."),
}
CROP_NAME = {
    "spring_wheat": ("春小麦", "Spring wheat"), "winter_wheat": ("冬小麦", "Winter wheat"), "maize": ("玉米", "Maize"),
    "cotton": ("棉花", "Cotton"), "sugar_beet": ("甜菜", "Sugar beet"), "sorghum": ("高粱", "Sorghum"),
    "soybean": ("大豆", "Soybean"), "alfalfa": ("苜蓿", "Alfalfa"), "potato": ("马铃薯", "Potato"),
    "sugarcane": ("甘蔗", "Sugarcane"),
}

# Parameter widgets: key, group, (cn, en) label, unit, min, max, step, format, (cn, en) help
PARAMS = [
    ("E0", "evap", ("水面蒸发量 E₀", "Open-water evaporation E₀"), "m/yr", 0.3, 3.5, 0.01, "%.3f",
     ("年水面蒸发量，气象站记录", "Annual open-water evaporation, from station records")),
    ("lam", "evap", ("潜水蒸发系数 λ", "Phreatic ET coefficient λ"), "–", 0.2, 4.0, 0.01, "%.4f",
     ("随土质而定", "Depends on soil texture")),
    ("mu", "evap", ("潜水蒸发衰减系数 μ", "Phreatic ET decay μ"), "1/m", 0.3, 4.0, 0.01, "%.4f",
     ("μ 越小，毛管上升越强", "Smaller μ means stronger capillary rise")),
    ("theta", "evap", ("土壤体积含水率 θ", "Soil water content θ"), "–", 0.05, 0.60, 0.01, "%.2f",
     ("取田间持水量，如粉壤土 0.23", "Field capacity, e.g. 0.23 for silt loam")),
    ("rho", "evap", ("土壤容重 ρs", "Soil bulk density ρs"), "kg/m³", 1000.0, 2000.0, 5.0, "%.0f",
     ("常见 1300–1600 kg/m³", "Typically 1300–1600 kg/m³")),
    ("SI", "salt", ("灌溉水矿化度 SI", "Irrigation water salinity SI"), "mg/L", 50.0, 5000.0, 10.0, "%.0f",
     ("渠首或井口实测", "Measured at canal or well intake")),
    ("Sg", "salt", ("地下水矿化度 Sg", "Groundwater salinity Sg"), "mg/L", 200.0, 40000.0, 50.0, "%.0f",
     ("灌区空间平均实测值", "Field measurement, district average")),
    ("f", "salt", ("淋洗效率系数 f", "Leaching efficiency f"), "–", 0.05, 1.0, 0.01, "%.2f",
     ("常见 0.3–0.6；对结果影响最大的参数之一", "Typically 0.3–0.6; one of the most influential parameters")),
    ("I", "irr", ("生育期灌水量 I", "Growing-season irrigation I"), "m", 0.0, 1.5, 0.01, "%.3f",
     ("作物生育期内的田间灌水深度", "Field irrigation depth in the growing season")),
    ("delta", "irr", ("生育期灌水渗漏比例 δ", "Percolation fraction δ"), "–", 0.0, 0.9, 0.01, "%.2f",
     ("常见 0.2–0.4", "Typically 0.2–0.4")),
    ("Ia", "irr", ("生育期外灌水量 Ia", "Off-season irrigation Ia"), "m", 0.0, 2.0, 0.01, "%.3f",
     ("如河套秋浇、冬灌或另一季作物的灌水", "e.g. autumn/winter irrigation or irrigation of another crop")),
    ("da", "irr", ("生育期外灌水渗漏比例 δa", "Off-season percolation δa"), "–", 0.0, 0.9, 0.01, "%.2f", ("", "")),
    ("tau", "irr", ("Ia 留存于根区的比例 τ", "Carry-over fraction of Ia τ"), "–", 0.0, 1.0, 0.01, "%.2f",
     ("供下一季作物利用的部分", "Part available to the following crop")),
    ("Pa", "irr", ("年降水量 Pa", "Annual rainfall Pa"), "m", 0.0, 1.5, 0.005, "%.3f", ("", "")),
    ("rp", "irr", ("降水入渗补给系数 rp", "Rainfall percolation rp"), "–", 0.0, 0.8, 0.01, "%.2f", ("", "")),
    ("Pg", "irr", ("生育期有效降水 Pg", "Effective in-season rain Pg"), "m", 0.0, 1.0, 0.005, "%.3f", ("", "")),
    ("Ky", "crop", ("产量反应系数 Ky", "Yield response factor Ky"), "–", 0.2, 2.0, 0.01, "%.2f",
     ("全生育期取值（FAO-33；FAO-56 表24）", "Seasonal value (FAO-33; FAO-56 Table 24)")),
    ("b", "crop", ("耐盐斜率 b", "Salinity slope b"), "%/(dS/m)", 0.5, 30.0, 0.1, "%.1f",
     ("EC 每增加 1 dS/m 的减产百分数（FAO-29）", "Yield decrease per dS/m above threshold (FAO-29)")),
    ("ECp", "crop", ("耐盐阈值 EC′", "Salinity threshold EC′"), "dS/m", 0.5, 15.0, 0.1, "%.1f",
     ("开始减产的土壤 ECe（FAO-29；FAO-56 表23）", "Soil ECe at which yield starts to fall (FAO-29; FAO-56 Table 23)")),
    ("Wm", "crop", ("最高产量需水量 Wm", "Water requirement Wm"), "m", 0.1, 1.5, 0.01, "%.2f",
     ("达到最高产量所需的生育期耗水", "Seasonal water use for maximum yield")),
    ("eps", "crop", ("生育期潜水蒸发占比 ε", "In-season share of ETg ε"), "–", 0.05, 1.0, 0.01, "%.2f", ("", "")),
    ("hv", "eco", ("天然植被根层厚度 hv", "Vegetation root depth hv"), "m", 0.1, 10.0, 0.05, "%.2f",
     ("代表性潜水植被的典型根深", "Typical root depth of the dominant phreatophyte")),
    ("Dp", "eco", ("毛管影响层厚度 Dp", "Capillary fringe Dp"), "m", 0.0, 5.0, 0.01, "%.2f",
     ("由毛管上升理论估算（附录B）", "From capillary-rise theory (Appendix B)")),
]
PSPEC = {p[0]: p for p in PARAMS}
GROUPS = [("evap", ("潜水蒸发与土壤", "Phreatic ET & soil"), True),
          ("salt", ("盐分", "Salinity"), True),
          ("irr", ("灌溉与降水", "Irrigation & rainfall"), False),
          ("crop", ("作物", "Crop"), False),
          ("eco", ("生态红线", "Ecological threshold"), False)]
SENS_KEYS = ["Sg", "E0", "mu", "lam", "SI", "f", "I", "Ia", "delta", "Ky", "b", "ECp", "Wm", "theta"]

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
ss = st.session_state
if "lang" not in ss:
    ss.lang = "cn"
if "preset" not in ss:
    ss.preset = "hetao"
    for k, v in om.district_params("hetao").items():
        ss["p_" + k] = float(v)


def L(key):
    return TXT[key][0 if ss.lang == "cn" else 1]


def pick(pair):
    return pair[0 if ss.lang == "cn" else 1]


def load_preset(key):
    for k, v in om.district_params(key).items():
        ss["p_" + k] = float(v)


def pick_district(key):
    ss.preset = key
    load_preset(key)
    ss.just_loaded = key


def on_preset():
    ss.preset = ss["preset_w_" + ss.lang]
    if ss.preset != "custom":
        load_preset(ss.preset)


def on_crop():
    key = ss["crop_w_" + ss.lang]
    if key in om.CROPS:
        for k, v in om.CROPS[key].items():
            ss["p_" + k] = float(v)


# Keep widget values alive when labels change with the language
for k in om.PARAM_KEYS:
    ss["p_" + k] = ss["p_" + k]

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
h1, h2 = st.columns([5, 1], vertical_alignment="center")
with h1:
    st.markdown(f'<p class="app-title">{L("title")}</p><p class="app-sub">{L("sub")}</p>',
                unsafe_allow_html=True)
with h2:
    lang_label = st.segmented_control("Language", ["中文", "EN"], default="中文" if ss.lang == "cn" else "EN",
                                      key="lang_sel", label_visibility="collapsed")
    new_lang = ss.lang if lang_label is None else ("en" if lang_label == "EN" else "cn")
    if new_lang != ss.lang:
        ss.lang = new_lang
        st.rerun()

# ---------------------------------------------------------------------------
# Sidebar inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    opts = list(om.DISTRICTS) + ["custom"]
    ss["preset_w_" + ss.lang] = ss.preset   # widget key per language so option labels refresh
    st.selectbox(L("preset"), opts, key="preset_w_" + ss.lang, on_change=on_preset,
                 format_func=lambda k: pick(DIST_NAME[k]) if k in DIST_NAME else L("custom"))
    if ss.preset in om.DISTRICTS:
        ref = om.district_params(ss.preset)
        changed = [k for k in om.PARAM_KEYS if abs(ss["p_" + k] - ref[k]) > 1e-9]
        if changed:
            st.caption(f'{L("modified")}: {len(changed)}')
            st.button(L("reset"), on_click=load_preset, args=(ss.preset,), width="stretch")
    for gkey, gname, open_ in GROUPS:
        with st.expander(pick(gname), expanded=open_):
            if gkey == "crop":
                crop = om.crop_of({k: ss["p_" + k] for k in ("ECp", "b", "Ky")}) or "custom"
                copts = list(om.CROPS) + ([] if crop in om.CROPS else ["custom"])
                ss["crop_w_" + ss.lang] = crop   # derived from the current EC', b, Ky on every run
                st.selectbox(L("crop"), copts, key="crop_w_" + ss.lang, on_change=on_crop,
                             format_func=lambda k: pick(CROP_NAME[k]) if k in CROP_NAME else L("crop_custom"))
                st.caption(L("crop_note"))
            for k, g, lab, unit, lo, hi, step, fmt, hlp in PARAMS:
                if g != gkey:
                    continue
                label = pick(lab) + ("" if unit == "–" else f"  ({unit})")
                st.number_input(label, min_value=lo, max_value=hi, step=step, format=fmt,
                                key="p_" + k, help=pick(hlp) or None)
            if gkey == "eco":
                st.caption(f'dc = hv + Dp = **{ss.p_hv + ss.p_Dp:.2f} m**')

P = {k: float(ss["p_" + k]) for k in om.PARAM_KEYS}

# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------
R = om.solve(P)
f = lambda x: float(np.asarray(x))
dopt, dhi, reg, dc = f(R["Dopt"]), f(R["Dhi"]), int(R["reg"]), f(R["dc"])
BANDS, YMAX = om.bands(P, step=0.001)


def fmt_d(x):
    return "∞" if not np.isfinite(x) else f"{x:.2f}"


def fmt_range(a, b):
    return "—" if not (np.isfinite(a) and np.isfinite(b)) else f"{a:.2f}–{b:.2f}"


def base_layout(fig, xlab, ylab, height=360):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), template="plotly_white",
        font=dict(family="Inter, -apple-system, Segoe UI, Microsoft YaHei, sans-serif", size=12, color=INK),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=11)),
        hovermode="x unified", plot_bgcolor="#ffffff", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(title=xlab, gridcolor=GRID, zeroline=False, showline=True, linecolor="#c7ccd3", ticks="outside")
    fig.update_yaxes(title=ylab, gridcolor=GRID, zeroline=False, showline=True, linecolor="#c7ccd3", ticks="outside")
    return fig


def vline(fig, x, color, dash, text):
    if np.isfinite(x):
        fig.add_vline(x=x, line=dict(color=color, width=1.2, dash=dash),
                      annotation=dict(text=text, font=dict(size=10, color=color), textangle=-90,
                                      yanchor="top", xanchor="right"))


def kpi(k, v, s=""):
    sub = f'<div class="s">{s}</div>' if s else ""
    return f'<div class="kpi"><div class="k">{k}</div><div class="v">{v}</div>{sub}</div>'


@st.cache_data(show_spinner=False, max_entries=8)
def mc_run(p_items, r_items, n):
    """Joint sampling: solved sample (only the fields the page uses) and coverage bands."""
    q = om.sample(dict(p_items), dict(r_items), n=n, seed=om.MC_SEED)
    s = om.solve(q)
    return {k: np.asarray(s[k]) for k in ("Dopt", "reg")}, om.coverage_bands(q)


tab_res, tab_sens, tab_dist, tab_method = st.tabs([L("tab_res"), L("tab_sens"), L("tab_dist"), L("tab_method")])

# ---------------------------------------------------------------------------
# Tab 1 — result
# ---------------------------------------------------------------------------
with tab_res:
    if YMAX <= 0:
        st.warning(L("noyield"))
    name, note = REGIME[reg]
    val = f'{dopt:.2f} <small>m</small>'
    if reg == om.PLATEAU:
        note = (note[0] + f"本例中 {dopt:.2f}–{dhi:.2f} m 均不减产。",
                note[1] + f" Here yield is not reduced from {dopt:.2f} to {dhi:.2f} m.")
    tag_cls = "tag warn" if reg == om.ECO else "tag"
    b5 = BANDS[0.05]
    colA, colB = st.columns([1.25, 2], gap="medium")
    with colA:
        st.markdown(f'<div class="hero"><div class="k">{L("dopt")}</div><div class="v">{val}</div>'
                    f'<span class="{tag_cls}">{pick(name)}</span><div class="note">{pick(note)}</div></div>',
                    unsafe_allow_html=True)
    with colB:
        r1 = st.columns(3, gap="small")
        r1[0].markdown(kpi(L("band5"), f"{fmt_range(*b5)} m"), unsafe_allow_html=True)
        r1[1].markdown(kpi(L("ymax"), f"{f(R['Y']):.2f}"), unsafe_allow_html=True)
        r1[2].markdown(kpi(L("kskw"), f"{f(R['Ks']):.2f} / {f(R['Kw']):.2f}"), unsafe_allow_html=True)

    st.markdown(f'<div class="sec">{L("crit")}</div>', unsafe_allow_html=True)
    cc = st.columns(4, gap="small")
    cc[0].markdown(kpi("D*", f"{fmt_d(f(R['Dstar']))} m", "GDE_W = GDE_S"), unsafe_allow_html=True)
    cc[1].markdown(kpi("D_EC′", f"{fmt_d(f(R['Dec']))} m",
                       "Ks = 1" if ss.lang == "en" else "Ks 达到 1"), unsafe_allow_html=True)
    cc[2].markdown(kpi("D_Kw", f"{fmt_d(f(R['Dkw']))} m",
                       "Kw = 1" if ss.lang == "en" else "Kw 达到 1"), unsafe_allow_html=True)
    cc[3].markdown(kpi("dc · " + L("eco"), f"{dc:.2f} m", "hv + Dp"), unsafe_allow_html=True)

    # curves
    xmax = float(min(max(dc + 0.3, dopt + 1.5, 3.0), 6.0))
    D = np.linspace(0.0, xmax, 1201)
    S = om.state(P, D)
    yb = (BANDS[0.05][0], BANDS[0.05][1])
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        st.markdown(f'<div class="sec">{L("fig1")}</div>', unsafe_allow_html=True)
        fig = go.Figure()
        if np.isfinite(yb[0]):
            fig.add_vrect(x0=yb[0], x1=yb[1], fillcolor=BAND, line_width=0, layer="below")
        fig.add_trace(go.Scatter(x=D, y=S["Y"], name="Y/Ym", line=dict(color=YIELD, width=2.6),
                                 hovertemplate="%{y:.3f}"))
        fig.add_trace(go.Scatter(x=D, y=S["Ks"], name="Ks", line=dict(color=SALT, width=1.6),
                                 hovertemplate="%{y:.3f}"))
        fig.add_trace(go.Scatter(x=D, y=S["Kw"], name="Kw", line=dict(color=WATER, width=1.6, dash="dash"),
                                 hovertemplate="%{y:.3f}"))
        vline(fig, dopt, ACCENT, "solid", "D_opt")
        if dc < xmax:
            vline(fig, dc, MUTED, "dot", "dc")
        base_layout(fig, L("depth"), L("coef"))
        fig.update_yaxes(range=[0, 1.05])
        fig.update_xaxes(range=[0, xmax])
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with g2:
        st.markdown(f'<div class="sec">{L("fig2")}</div>', unsafe_allow_html=True)
        fig = go.Figure()
        if np.isfinite(yb[0]):
            fig.add_vrect(x0=yb[0], x1=yb[1], fillcolor=BAND, line_width=0, layer="below")
        fig.add_trace(go.Scatter(x=D, y=S["GDE_S"], name="GDE_S", line=dict(color=SALT, width=1.8),
                                 hovertemplate="%{y:.3f}"))
        fig.add_trace(go.Scatter(x=D, y=S["GDE_W"], name="GDE_W", line=dict(color=WATER, width=1.8, dash="dash"),
                                 hovertemplate="%{y:.3f}"))
        vline(fig, dopt, ACCENT, "solid", "D_opt")
        base_layout(fig, L("depth"), L("elas"))
        ymax_e = float(np.nanmax([np.nanmax(S["GDE_W"]), np.nanmax(np.where(D > max(dopt - 0.6, 0.3), S["GDE_S"], np.nan)), 0.5]))
        fig.update_yaxes(range=[0, min(ymax_e * 1.1, 3.0)])
        fig.update_xaxes(range=[0, xmax])
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown(f'<div class="cap">{L("fig_cap")}</div>', unsafe_allow_html=True)

    c1, _ = st.columns(2, gap="medium")
    with c1:
        st.markdown(f'<div class="sec">{L("bands")}</div>', unsafe_allow_html=True)
        rows = "".join(f"<tr><td>{int(x*100)}%</td><td>{fmt_range(*BANDS[x])}</td></tr>" for x in (0.01, 0.02, 0.05, 0.10))
        st.markdown(f'<table class="plain"><tr><th>{L("loss")}</th><th>{L("range")}</th></tr>'
                    f'{rows}</table>', unsafe_allow_html=True)
        out = dict(inputs=P, crop=om.crop_of(P), results={k: (None if not np.isfinite(f(R[k])) else round(f(R[k]), 4))
                                      for k in ("Dopt", "Dhi", "Dstar", "Dec", "Dkw", "dc", "Ks", "Kw", "Y",
                                                "GDE_S", "GDE_W", "M", "N", "Phi", "Psi", "t_salt")},
                   case=REGIME[reg][0][1],
                   yield_loss_bands={f"{int(x*100)}%": [round(v, 3) for v in BANDS[x]] for x in BANDS})
        st.write("")
        st.download_button(L("download"), json.dumps(out, ensure_ascii=False, indent=1),
                           file_name="optimal_groundwater_depth.json", mime="application/json")

# ---------------------------------------------------------------------------
# Tab 2 — parameter effects
# ---------------------------------------------------------------------------
with tab_sens:
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    with c1:
        sk = st.selectbox(L("sens_param"), SENS_KEYS, format_func=lambda k: pick(PSPEC[k][2]), key="sens_key_" + ss.lang)
    _, _, lab, unit, lo, hi, *_ = PSPEC[sk]
    cur = P[sk]
    span_lo, span_hi = max(lo, cur * 0.5), min(hi, cur * 1.5) if cur > 0 else hi
    if span_hi <= span_lo:
        span_lo, span_hi = lo, hi
    xs = np.linspace(span_lo, span_hi, 121)
    PP = dict(P)
    PP[sk] = xs
    RS = om.solve(PP)
    # 5 % band for each x
    Dg = np.arange(0.0, dc + 1e-9, 0.005)
    PPg = {k: (v[:, None] if np.ndim(v) else v) for k, v in PP.items()}
    Yg = om.state(PPg, Dg[None, :])["Y"]
    ok = Yg >= 0.95 * Yg.max(axis=1, keepdims=True) - 1e-12
    blo = Dg[ok.argmax(axis=1)]
    bhi = Dg[ok.shape[1] - 1 - ok[:, ::-1].argmax(axis=1)]
    xl = pick(lab) + ("" if unit == "–" else f" ({unit})")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[xs, xs[::-1]], y=np.r_[bhi, blo[::-1]], fill="toself", fillcolor=BAND,
                             line=dict(width=0), name=("减产 ≤ 5%" if ss.lang == "cn" else "Yield loss ≤ 5%"),
                             hoverinfo="skip"))
    cl = lambda a: np.where(np.isfinite(a) & (a <= dc + 1), np.broadcast_to(a, xs.shape), np.nan)
    fig.add_trace(go.Scatter(x=xs, y=cl(RS["Dstar"]), name="D*", line=dict(color=MUTED, width=1.2, dash="dash"),
                             hovertemplate="%{y:.2f}"))
    fig.add_trace(go.Scatter(x=xs, y=cl(RS["Dec"]), name="D_EC′", line=dict(color=SALT, width=1.2, dash="dot"),
                             hovertemplate="%{y:.2f}"))
    fig.add_trace(go.Scatter(x=xs, y=cl(RS["Dkw"]), name="D_Kw", line=dict(color=WATER, width=1.2, dash="dot"),
                             hovertemplate="%{y:.2f}"))
    fig.add_trace(go.Scatter(x=xs, y=np.broadcast_to(RS["Dopt"], xs.shape), name="D_opt", line=dict(color=YIELD, width=2.6),
                             hovertemplate="%{y:.2f}"))
    fig.add_trace(go.Scatter(x=[cur], y=[dopt], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=10, color=ACCENT, line=dict(color="white", width=2))))
    base_layout(fig, xl, L("depth"), height=400)
    fig.update_yaxes(range=[0, min(dc + 0.3, 6)])
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown(f'<div class="cap">{L("sens_cap")}</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="sec">{L("mc")}</div>', unsafe_allow_html=True)
    m1, m2, _ = st.columns([2, 1.3, 1.3], vertical_alignment="bottom")
    with m1:
        mode = st.radio(L("mc_mode"), ["paper", "rel"], horizontal=True, key="mc_mode_" + ss.lang,
                        format_func=lambda k: L("mc_paper") if k == "paper" else L("mc_rel"))
    with m2:
        rel = st.select_slider(L("mc_relw"), [0.05, 0.10, 0.15, 0.20, 0.30], value=0.10,
                               format_func=lambda v: f"±{int(v*100)}%", disabled=(mode == "paper"), key="mc_rel_" + ss.lang)
    nmc = om.PAPER_N.get(ss.preset, om.PAPER_N_OTHER)
    if mode == "paper" and ss.preset in om.DISTRICTS:
        rng_ = om.district_ranges(ss.preset)
        # centre the paper ranges on the current values if the user changed them
        cv = {k: om.current_value(P, k) for k in rng_}
        rng_ = {k: (max(lo_ - v + cv[k], 0.0), cv[k], hi_ - v + cv[k]) for k, (lo_, v, hi_) in rng_.items()}
    else:
        if mode == "paper":
            st.caption(L("mc_nopreset"))
            rel = 0.10
        rng_ = om.relative_ranges(P, rel)
    MC, COV = mc_run(tuple(sorted(P.items())), tuple(rng_.items()), nmc)
    SM = om.summary(MC)
    k1, k2 = st.columns([1, 2], gap="medium")
    with k1:
        st.markdown(kpi(L("mc_q"), f'{SM["mean"]:.2f} <small style="font-size:1rem;color:#4b5563">'
                                   f'({SM["p25"]:.2f}–{SM["p75"]:.2f})</small> m', L("mc_cap")), unsafe_allow_html=True)
        st.write("")
        grp = [("D*", SM["at_star"]), ("D_EC′", SM["at_ec"]), ("D_Kw", SM["at_kw"]), ("dc", SM["at_dc"])]
        rows = "".join(f"<tr><td>{lab}</td><td>{v:.0f}%</td></tr>" for i, (lab, v) in enumerate(grp)
                       if i < 3 or v >= 0.5)
        st.markdown(f'<table class="plain"><tr><th>{L("mc_share")}</th><th></th></tr>{rows}</table>',
                    unsafe_allow_html=True)
        st.write("")
        c5, c10 = (fmt_range(*om.round_out(*COV[x])) for x in (0.05, 0.10))
        st.markdown(f'<table class="plain"><tr><th>{L("mc_cov")}</th><th></th></tr>'
                    f'<tr><td>{L("mc_cov5")}</td><td class="nw">{c5} m</td></tr>'
                    f'<tr><td>{L("mc_cov10")}</td><td class="nw">{c10} m</td></tr></table>'
                    f'<div class="cap" style="margin-top:6px">{L("mc_cov_cap")}</div>', unsafe_allow_html=True)
    with k2:
        fig = go.Figure(go.Histogram(x=np.clip(MC["Dopt"], 0, dc), nbinsx=60, marker_color="#9db8d6",
                                     marker_line=dict(color="white", width=0.5), hovertemplate="%{x}<br>%{y}<extra></extra>"))
        lo5, hi5 = COV[0.05]
        if np.isfinite(lo5):
            fig.add_vrect(x0=lo5, x1=hi5, fillcolor=BAND, line_width=0)
        for v, d_ in zip((SM["p25"], SM["mean"], SM["p75"]), ("dot", "solid", "dot")):
            fig.add_vline(x=v, line=dict(color=ACCENT, width=1.3, dash=d_))
        base_layout(fig, L("depth"), L("count"), height=300)
        fig.update_layout(hovermode="closest", showlegend=False, bargap=0)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------------------
# Tab 3 — districts
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def district_table():
    out = {}
    for k in om.DISTRICTS:
        p = om.district_params(k)
        r = om.solve(p)
        out[k] = dict(dopt=float(r["Dopt"]), dhi=float(r["Dhi"]), reg=int(r["reg"]), dc=float(r["dc"]))
    return out


with tab_dist:
    st.markdown(f'<div class="cap">{L("dist_cap")}</div>', unsafe_allow_html=True)
    if ss.get("just_loaded"):
        st.toast(f'{L("loaded")}: {pick(DIST_NAME[ss.just_loaded])}')
        ss.just_loaded = None
    DT = district_table()
    keys = list(om.DISTRICTS)
    sel = ss.preset
    fig = go.Figure(go.Scattergeo(
        lat=[om.DISTRICTS[k]["lat"] for k in keys], lon=[om.DISTRICTS[k]["lon"] for k in keys],
        text=[pick(DIST_NAME[k]) for k in keys], customdata=keys, mode="markers+text",
        textposition=["top center", "bottom center", "top center", "bottom center", "top center"],
        textfont=dict(size=11, color=INK),
        marker=dict(size=[15 if k == sel else 11 for k in keys],
                    color=[ACCENT if k == sel else "#a0522d" for k in keys],
                    line=dict(color="white", width=1.5)),
        hovertemplate="%{text}<extra></extra>"))
    fig.update_geos(projection_type="natural earth", showcountries=True, countrycolor="#d9dde3",
                    showcoastlines=True, coastlinecolor="#b8c0ca", landcolor="#f3f4f6", showland=True,
                    showocean=True, oceancolor="#eaf1f8", showframe=False, lataxis_range=[10, 55],
                    lonaxis_range=[15, 125])
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      dragmode=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "scrollZoom": False})
    bcols = st.columns(len(keys), gap="small")
    for bc, k in zip(bcols, keys):
        bc.button(pick(DIST_SHORT[k]), key=f"load_{k}", on_click=pick_district, args=(k,), width="stretch",
                  type="primary" if k == sel else "secondary")

    hdr = (f'<tr><th>{L("col_d")}</th><th>Sg (mg/L)</th><th>dc (m)</th>'
           f'<th>D_opt (m)</th><th>{L("col_case")}</th><th>{L("col_rep")}</th></tr>')
    rows = ""
    for k in keys:
        d, t_ = om.DISTRICTS[k], DT[k]
        dv = f'{t_["dopt"]:.2f}'
        rep = d["reported"]
        rows += (f'<tr><td>{pick(DIST_NAME[k])}</td><td class="nw">{d["Sg"][0]}–{d["Sg"][2]}</td>'
                 f'<td>{t_["dc"]:.2f}</td><td class="nw"><b>{dv}</b></td><td>{pick(REGIME[t_["reg"]][0])}</td>'
                 f'<td class="nw">{rep["mean"]}<br><span style="color:#6b7280">{rep["p25"]}–{rep["p75"]}</span></td></tr>')
    st.markdown(f'<div style="overflow-x:auto"><table class="plain">{hdr}{rows}</table></div>',
                unsafe_allow_html=True)
    st.write("")
    for k in keys:
        st.markdown(f'<div class="cap"><b>{pick(DIST_NAME[k])}</b> — {pick(DIST_NOTE[k])}</div>',
                    unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tab 4 — method
# ---------------------------------------------------------------------------
METHOD_TXT = {
    "cn": """
**模型。** 以地下水埋深 *D* 为决策变量，在生态红线 *d*<sub>c</sub> 约束下最大化灌区作物年净收益。
产量采用 FAO 形式，由盐分系数 *K*<sub>s</sub>（根区年盐分平衡）与水分系数 *K*<sub>w</sub>（生育期水量平衡）共同决定，
二者都随潜水蒸发变化，上限为 1。

**适用范围。** 稳态、一维、年/季平均；单一作物（价格与面积不改变最优埋深）；不含渍害，未计排水、抽水与供水成本。
适用于地下水矿化度不随排水深度变化、以垂向水盐通量为主的内陆灌区，不适用于受海水入侵的滨海带或侧向地下水流显著的地区。
结果是灌区尺度、多年管理用的目标埋深，并非每块田每天都须达到的水位。
""",
    "en": """
**Model.** Groundwater depth *D* is chosen to maximize the annual net benefit of crop production, subject to the
ecological threshold *d*<sub>c</sub>. Yield follows the FAO form and depends on a salinity coefficient *K*<sub>s</sub>
(annual root-zone salt balance) and a water coefficient *K*<sub>w</sub> (growing-season water balance), both driven by
phreatic ET and capped at one.

**Scope.** Steady state, one-dimensional, annual and seasonal averages; one crop (price and area do not change the
optimal depth); no waterlogging; drainage, pumping and supply costs not included. Applies to inland districts where
groundwater salinity does not depend on the drainage depth and vertical water and salt fluxes dominate, not to coastal
zones with seawater intrusion or where lateral groundwater flow is significant. The result is a district-scale target
for multi-year management, not a level every field must meet every day.
""",
}
with tab_method:
    c1, _ = st.columns([3, 1])
    with c1:
        st.latex(r"D_{opt}=\min\left\{\max(D^*,D_{Kw}),\;D_{EC'},\;d_c\right\}")
        st.markdown('<div class="cap">' + (
            "D* 为两种埋深弹性相等处的埋深；D<sub>EC′</sub>、D<sub>Kw</sub> 分别为盐分系数、水分系数刚达到 1 时的埋深；"
            "d<sub>c</sub> 为生态红线。完整推导见论文。" if ss.lang == "cn" else
            "D*: depth where the two elasticities are equal; D<sub>EC′</sub>, D<sub>Kw</sub>: depths at which the "
            "salinity and water coefficients reach one; d<sub>c</sub>: ecological threshold. See the paper for the derivation."
        ) + '</div>', unsafe_allow_html=True)
        st.write("")
        st.markdown(METHOD_TXT[ss.lang], unsafe_allow_html=True)
    st.markdown('<div class="cap">Ma, Y., Zhu, T., Cai, X. Optimal Groundwater Depth in Arid Irrigation Areas: '
                'A Closed-form Solution. (under revision)</div>', unsafe_allow_html=True)

# footer
st.markdown("""
<div style="text-align:center; padding:1.6rem 0 0.6rem;">
  <img src="https://visitor-badge.laobi.icu/badge?page_id=yunluhaha.optimal-groundwater&left_color=%236b7280&right_color=%232b6cb0&left_text=%E8%AE%BF%E5%AE%A2%E6%95%B0"
       alt="visitors" style="height:20px; vertical-align:middle;"/>
</div>
""", unsafe_allow_html=True)
