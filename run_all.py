"""Reproduce every number, table and figure in the CUPRUM paper.

Usage:  python run_all.py            (writes to outputs/)
        python run_all.py --mc 200   (Monte Carlo draws; default 100)
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from copper.data import build_market, calibrate, observed_margin
from copper.model import solve_spe, smelter_tiers, arbitrage_gaps
from copper import scenarios as S

ap = argparse.ArgumentParser()
ap.add_argument("--mc", type=int, default=200)
args = ap.parse_args()

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Reference categorical palette (dataviz skill), fixed slot order; text in neutral inks.
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, MUTE = "#191919", "#666666", "#e6e6e6", "#bdbdbd"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.labelsize": 8.5, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": MUTE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2.0,
    "figure.dpi": 150, "savefig.dpi": 600, "legend.frameon": False, "axes.axisbelow": True,
})
LABEL = {"Central_Africa": "Central Africa", "Russia_Kaz": "Russia and Kazakhstan",
         "SE_Asia": "SE Asia and Taiwan", "RoW": "Rest of world"}
L = lambda k: LABEL.get(k, k)
R = {}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def write_csv(name, header, rows):
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


t0 = time.time()
# ------------------------------------------------------------------ calibrate both years
m25 = calibrate(build_market(), verbose=True)
m26 = calibrate(build_market(year=2026), verbose=True)
b25, b26 = solve_spe(m25), solve_spe(m26)
assert b25["status"] == b26["status"] == "Optimal"
R["calibration"] = dict(
    china_base_2025=m25.china_base, china_base_2026=m26.china_base,
    margin_target_2025=observed_margin(m25), margin_target_2026=observed_margin(m26),
    margin_model_2025=b25["margin"]["China"], margin_model_2026=b26["margin"]["China"],
    free_metal_2025=m25.free_metal(), free_metal_2026=m26.free_metal(),
    max_arbitrage_gap_2025=max(abs(v) for v in arbitrage_gaps(m25, b25).values()),
    max_quantity_error_2025=max(abs(b25["cons"][j] - m25.demand[j]["q"]) for j in m25.demand),
    summary_2025=S.summary(m25, b25), summary_2026=S.summary(m26, b26),
)

# ------------------------------------------------------------------ validation (2025)
imp = collections.defaultdict(float)
for (i, s), v in b25["conc_flows"].items():
    if s == "China" and i != "China":
        imp[i] += v
gross = {i: v / m25.mines[i]["grade"] for i, v in imp.items()}
G = sum(gross.values())
us_exp = sum(v for (i, s), v in b25["conc_flows"].items() if i == "USA" and s != "USA")
cn_refined = b25["smelt"]["China"] + b25["sxew"]["China"] + b25["secondary"]["China"]
cn_net_imp = b25["cons"]["China"] - cn_refined
chile_us = sum(v for (o, j), v in b25["cath_flows"].items() if o == "Chile" and j == "USA")
us_imp = sum(v for (o, j), v in b25["cath_flows"].items() if j == "USA" and o != "USA")
au_support_spot = b25["floor_support"]["Australia"]
bench_gap_25 = m25.margin_from_tc(m25.meta["observed_tc"]["benchmark_2025"]) - observed_margin(m25)
mtisa_aid_per_t = 394e6 / 3 / 225e3   # US$394m over three years; ~225 kt anode a year (GLEN-CRL, WOODMAC-MTISA)
VAL = [
    ("China copper concentrate imports, gross Mt", G / 1e3, 30.31, "GACC-2025"),
    ("Chile and Peru share of China's gross concentrate imports, %",
     100 * (gross.get("Chile", 0) + gross.get("Peru", 0)) / G, 100 * (9.64 + 7.42) / 30.37, "SMM-CONC-ORIGIN-2025"),
    ("US concentrate exports, kt Cu", us_exp, 340, "USGS-MCS26-CU"),
    ("US refined imports, kt Cu (observed includes stock build)", us_imp, 1700, "USGS-MCS26-CU"),
    ("Australia, support per tonne to hold 2025 output (model range, benchmark to spot terms), US$/t",
     f"{au_support_spot - bench_gap_25:.0f} to {au_support_spot:.0f}", mtisa_aid_per_t, "ARGUS-MTISA-2025"),
]
write_csv("table_validation", ["item", "model", "observed", "source"],
          [(a, b if isinstance(b, str) else round(b, 1), "" if c is None else round(c, 1), d) for a, b, c, d in VAL])
R["validation"] = [dict(item=a, model=b, observed=c, source=d) for a, b, c, d in VAL]
R["validation_flows"] = dict(china_conc_imports_kt_cu={k: v for k, v in imp.items()},
                             chile_to_us_cathode=chile_us)

# ------------------------------------------------------------------ backcast and wedge
bc = S.backcast_2026(m25)
wedge = S.implied_wedge(m25, m26)
R["backcast"] = {k: v for k, v in bc.items() if k not in ("result", "market", "kw")}
R["backcast"]["model_tc"] = (bc["model_margin"] - m26.free_metal()) / m26.meta["conc_tc_per_tcu_factor"]
R["wedge"] = wedge
dec = S.decompose_2026(m25)
fm_change = m26.free_metal() - m25.free_metal()
k = m26.meta["conc_tc_per_tcu_factor"]
obs_dm = observed_margin(m26) - observed_margin(m25)
R["decomposition"] = dict(
    steps_margin=dec, model_total_margin=sum(v for _, v in dec), observed_margin_change=obs_dm,
    residual_margin=obs_dm - sum(v for _, v in dec),
    tc_2025=m25.meta["observed_tc"]["spot_2025_avg"], tc_2026=m26.meta["observed_tc"]["spot_2026_avg"],
    tc_steps=[(lab, v / k) for lab, v in dec], tc_free_metal=-fm_change / k,
    tc_residual=(obs_dm - sum(v for _, v in dec)) / k)
R["blended_calibration"] = S.blended_calibration_residual(0.5)
R["alt_tc_2026"] = dict(tc=m26.meta["observed_tc"]["spot_2026_alt"],
                        residual=S.alt_tc_residual(m26.meta["observed_tc"]["spot_2026_alt"])["residual"])

# ------------------------------------------------------------------ support per tonne by region
sup_rows = []
bench_gap_26 = m26.margin_from_tc(m26.meta["observed_tc"]["benchmark_2026"]) - observed_margin(m26)
for s in m26.floor_q:
    s25, s26 = b25["floor_support"].get(s, 0.0), b26["floor_support"].get(s, 0.0)
    sup_rows.append((L(s), round(b26["smelt"][s]), round(m26.net_base(s)), round(s25), round(s26),
                     round(max(0.0, s26 - bench_gap_26)), round(s26 * b26["smelt"][s] / 1e3)))
write_csv("table_support", ["region", "output_2026_kt", "net_cost_level_2026", "support_2025_spot",
                            "support_2026_spot", "support_2026_benchmark_terms", "bill_2026_spot_musd"], sup_rows)
R["support"] = dict(rows=sup_rows, bench_gap_2025=bench_gap_25, bench_gap_2026=bench_gap_26)

# ------------------------------------------------------------------ scenarios on the 2026 base
sc = {}
sc["base_2026"] = S.summary(m26, b26)
cut = S.cspt_cut(m26, b26, 0.10)
sc["cspt_10"] = S.summary(m26, cut)
for rate in (0.15, 0.30):
    mt, t = S.us_tariff(m26, rate)
    sc[f"us_tariff_{int(rate*100)}"] = dict(S.summary(m26, t), welfare=S.tariff_welfare(m26, b26, mt, t))
    mt, t = S.us_tariff(m26, rate, domestic_share=0.25)
    sc[f"us_tariff_{int(rate*100)}_dsr"] = dict(S.summary(m26, t), welfare=S.tariff_welfare(m26, b26, mt, t))
ds = S.us_direct_support(m26, 600.0)
dsr = ds["result"]
ds_w = dict(consumer=dsr["consumer_surplus_musd"]["USA"] - b26["consumer_surplus_musd"]["USA"],
            smelters=dsr["smelter_surplus_musd"]["USA"] + ds["uniform_bill_musd"] - b26["smelter_surplus_musd"]["USA"],
            tariff_revenue=-ds["uniform_bill_musd"], us_smelt_change=dsr["smelt"]["USA"] - b26["smelt"]["USA"])
sc["us_direct_600"] = dict(S.summary(m26, dsr), payment_per_t=ds["payment_per_t"], welfare=ds_w,
                           uniform_bill_musd=ds["uniform_bill_musd"], min_transfer_musd=ds["min_transfer_musd"])
R["support_min_transfer_2026"] = {s: b26["min_transfer_musd"][s] for s in m26.floor_q}
R["mine_band_position_base"] = b26["mine_band_position"]
ex = S.allied_exit(m26)
sc["allied_exit"] = dict(S.summary(m26, ex), allied_by_region={s: ex["smelt"][s] for s in S.ALLIES})
y26 = build_market(year=2026)
grasberg_extra = 270.0   # PTFI guidance: ~1.6 bn lb a year in 2027-29 vs ~1.0 bn lb in 2026 (FCX-GRASBERG)
sc["grasberg_full"] = S.summary(m26, S.supply_shock(m26, extra_conc={"Indonesia": grasberg_extra}))
sc["cobre_panama"] = S.summary(m26, S.supply_shock(m26, extra_conc={"Peru": 330.0}))
sc["chile_minus5"] = S.summary(m26, S.supply_shock(m26, conc_avail={"Chile": 0.95}))
sc["acid_down_150"] = S.summary(m26, S.byproduct_shift(m26, -150.0, -50.0))
lob = S.lobito(m26, 120.0)
sc["lobito"] = dict(S.summary(m26, lob),
                    af_conc_netback_change=lob["conc_fob"]["Central_Africa"] - b26["conc_fob"]["Central_Africa"],
                    af_cathode_netback_change=lob["cath_origin"]["Central_Africa"] - b26["cath_origin"]["Central_Africa"])
R["scenarios"] = sc
db = S.dominant_buyer(m26, b26)
R["dominant_buyer"] = db

scen_rows = []
order = [("base_2026", "2026 baseline"), ("cspt_10", "China cuts concentrate-fed output 10%"),
         ("us_tariff_15", "US refined tariff 15%"), ("us_tariff_30", "US refined tariff 30%"),
         ("us_direct_600", "US direct payment to reach 600 kt of smelting"),
         ("allied_exit", "Allied smelters free to cut output"),
         ("grasberg_full", "Grasberg back to full rates (+270 kt)"),
         ("cobre_panama", "Cobre Panama restart (+330 kt)"),
         ("chile_minus5", "Chile concentrate output -5%"),
         ("acid_down_150", "By-product credits fall (ex-China -150, China -50 $/t)"),
         ("lobito", "Copperbelt overland cost 200 to 120 $/t")]
for k, lab in order:
    v = sc[k]
    scen_rows.append((lab, round(v["china_tc"], 1), round(v["china_margin"]), round(v["china_price"]),
                      round(v["us_premium"]), round(100 * v["china_share"], 1), round(v["allied_smelt"]),
                      round(v["us_smelt"]), round(v["refined_use"]), round(v["allied_support_bill_musd"])))
write_csv("table_scenarios", ["scenario", "tc_equiv_usd_dmt", "china_margin_usd_t", "china_price",
                              "us_premium", "china_smelt_share_pct", "allied_smelt_kt", "us_smelt_kt",
                              "world_use_kt", "allied_support_bill_musd"], scen_rows)

# ------------------------------------------------------------------ sensitivity and Monte Carlo
spread = S.spread_sensitivity()
R["spread_sensitivity"] = spread
t1 = time.time()
mc = S.monte_carlo(args.mc)
R["monte_carlo_seconds"] = time.time() - t1


def q(vals, p):
    v = sorted(vals)
    k = (len(v) - 1) * p
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


mcs = {}
for key in ("residual", "cspt_tc_change", "cspt_price_change", "t30_us_premium", "t30_us_smelt", "allied_bill", "band_max", "band_min"):
    vals = [r[key] for r in mc]
    mcs[key] = dict(p05=q(vals, 0.05), p50=q(vals, 0.5), p95=q(vals, 0.95))
R["monte_carlo"] = dict(n=len(mc), summary=mcs)
write_csv("monte_carlo_draws", list(mc[0].keys()), [list(r.values()) for r in mc])

# ------------------------------------------------------------------ table 1: calibration data
rows = []
for s, sm in m25.smelters.items():
    rows.append((L(s), m25.mines.get(s, {}).get("conc", ""), sm["out"], sm["cap"],
                 round(m25.net_base(s)), m25.sxew.get(s, ""), m25.secondary.get(s, ""),
                 m25.demand.get(s if s != "Other" else "RoW", {}).get("q", "")))
write_csv("table_calibration", ["region", "conc_kt", "smelt_kt", "cap_kt", "net_cost_level",
                                "sxew_kt", "secondary_kt", "use_kt"], rows)

# ================================================================== FIGURES
# Fig 1. Model structure
fig, ax = plt.subplots(figsize=(6.9, 2.6))
ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4)
boxes = [(0.2, 2.3, "Mines\n13 regions\nconcentrate supply"), (3.6, 2.3, "Smelters and refineries\n15 regions\ncapacity, net cost tiers"),
         (7.2, 2.3, "Refined demand\n8 regions"), (3.6, 0.1, "SX-EW cathode and\nsecondary refining")]
for x, yb, t in boxes:
    ax.add_patch(FancyBboxPatch((x, yb), 2.6, 1.4 if yb > 1 else 1.1, boxstyle="round,pad=0.05,rounding_size=0.12",
                                fc="white", ec=INK2, lw=1))
    ax.text(x + 1.3, yb + (0.7 if yb > 1 else 0.55), t, ha="center", va="center", fontsize=8, color=INK)
ax.annotate("", xy=(3.55, 3.0), xytext=(2.85, 3.0), arrowprops=dict(arrowstyle="-|>", color=C1, lw=1.6))
ax.annotate("", xy=(7.15, 3.0), xytext=(6.25, 3.0), arrowprops=dict(arrowstyle="-|>", color=C2, lw=1.6))
ax.annotate("", xy=(7.15, 2.45), xytext=(6.25, 0.7), arrowprops=dict(arrowstyle="-|>", color=C2, lw=1.6))
ax.text(3.22, 3.12, "freight", ha="center", va="bottom", fontsize=6.5, color=INK2)
ax.text(6.72, 3.12, "freight,\ntariffs", ha="center", va="bottom", fontsize=6.5, color=INK2)
ax.text(1.5, 1.2, "Smelter margin =\ncathode value − concentrate value\n= TC/RC + free metal", ha="center", va="center", fontsize=7, color=INK2)
save(fig, "Fig1")

# Fig 5. Allied support bill against the share of feed bought at benchmark terms
fig, ax = plt.subplots(figsize=(6.9, 3.0))
for m_, r_, col, ls, mk, lab in ((m25, b25, C1, "-", "o", "2025 (benchmark US$21.25/dmt)"),
                                 (m26, b26, C2, "--", "s", "2026 (benchmark US$0/dmt)")):
    pts = S.support_vs_benchmark_share(m_, r_)
    ax.plot([100 * a for a, _ in pts], [b / 1e3 for _, b in pts], color=col, ls=ls, marker=mk, ms=4, label=lab)
R["support_vs_benchmark_share"] = {2025: S.support_vs_benchmark_share(m25, b25), 2026: S.support_vs_benchmark_share(m26, b26)}
ax.set_xlabel("Share of allied smelters' feed bought at benchmark terms, %")
ax.set_ylabel("Support to hold output, US$ billion/yr")
ax.set_ylim(bottom=0)
ax.legend(loc="upper right")
save(fig, "Fig5")

# Fig 2. Decomposition of the change in the spot treatment charge, 2025 to 2026
D = R["decomposition"]
labels = ["2025 spot TC"] + [l for l, _ in D["tc_steps"]] + ["Higher copper price (free metal)", "Unexplained residual", "2026 spot TC"]
vals = [D["tc_2025"]] + [v for _, v in D["tc_steps"]] + [D["tc_free_metal"], D["tc_residual"], D["tc_2026"]]
fig, ax = plt.subplots(figsize=(6.9, 3.4))
level = 0.0
for k_, (lab, v) in enumerate(zip(labels, vals)):
    if k_ == 0 or k_ == len(vals) - 1:
        ax.bar(k_, v, color=INK2, width=0.6); level = v if k_ == 0 else level
        ax.text(k_, v - 6, f"{v:.0f}", ha="center", va="top", fontsize=7.5, color=INK)
    else:
        col = C2 if "residual" in lab else (C4 if "free metal" in lab else C1)
        hatch = "///" if "residual" in lab else None
        ax.bar(k_, v, bottom=level, color=col, width=0.6, hatch=hatch, edgecolor="white" if hatch else None)
        ax.text(k_, min(level, level + v) - 4, f"{v:+.1f}", ha="center", va="top", fontsize=7.5, color=INK)
        level += v
ax.axhline(0, color=MUTE, lw=0.8)
ax.set_xticks(range(len(labels)))
SHORT = {"2025 spot TC": "2025\nspot TC", "Smelting capacity and committed output": "Capacity,\ncommitted\noutput",
         "Mine, SX-EW and secondary supply": "Mine,\nSX-EW,\nsecondary", "Refined demand": "Refined\ndemand",
         "By-product credits": "By-\nproduct\ncredits", "Higher copper price (free metal)": "Copper\nprice (free\nmetal)",
         "Unexplained residual": "Unex-\nplained\nresidual", "2026 spot TC": "2026\nspot TC"}
ax.set_xticklabels([SHORT[l] for l in labels], fontsize=7)
ax.set_ylabel("Spot treatment charge, US$/dmt")
ax.set_ylim(min(vals + [D["tc_2026"]]) - 25, 10)
save(fig, "Fig2")

# Fig 3. Coordinated cuts
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.9))
cx = [100 * r["cut"] for r in db]
axs[0].plot(cx, [r["tc"] for r in db], color=C2, marker="o", ms=4)
axs[0].axhline(0, color=MUTE, lw=0.8)
axs[0].set_xlabel("Cut to Chinese output, %"); axs[0].set_ylabel("TC equivalent, US$/dmt")
axs[0].set_title("Spot treatment charge", fontsize=8.5)
axs[1].plot(cx, [r["china_smelter_change"] / 1e3 for r in db], color=C2, marker="o", ms=4, label="Chinese smelters")
axs[1].plot(cx, [(r["china_smelter_change"] + r["china_user_change"] + r["china_mines_change"] + r["china_refiners_change"]) / 1e3 for r in db],
            color=C1, marker="s", ms=4, ls="--", label="Smelters, users, mines and refiners")
axs[1].axhline(0, color=MUTE, lw=0.8)
axs[1].set_xlabel("Cut to Chinese output, %"); axs[1].set_ylabel("Change, US$ billion per year")
axs[1].set_title("Gains within China")
axs[1].legend(loc="center right", fontsize=7)
fig.tight_layout()
save(fig, "Fig3")

# Fig 4. US accounting of a tariff and of a direct payment
fig, ax = plt.subplots(figsize=(6.9, 3.1))
cases = [("us_tariff_15", "15% tariff"), ("us_tariff_30", "30% tariff"), ("us_direct_600", "Direct payment,\n600 kt, no tariff")]
comp = [("consumer", "US copper users", C1, None), ("smelters", "US smelters", C3, "..."),
        ("tariff_revenue", "Tariff revenue (+) or payment cost (−)", C4, "///")]
xs = list(range(len(cases)))
for k, (key, lab, col, hatch) in enumerate(comp):
    v = [sc[c]["welfare"][key] / 1e3 for c, _ in cases]
    ax.bar([x0 + (k - 1) * 0.22 for x0 in xs], v, width=0.2, color=col, label=lab, hatch=hatch, edgecolor="white" if hatch else None)
net = [sum(sc[c]["welfare"][k] for k in ("consumer", "smelters", "tariff_revenue")) / 1e3 for c, _ in cases]
R["us_net_welfare_bn"] = dict(zip([c for c, _ in cases], net))
ax.scatter([x0 + 0.38 for x0 in xs], net, color=INK, marker="D", s=22, label="Net", zorder=3)
for x0, n in zip(xs, net):
    ax.text(x0 + 0.45, n, f"net {n:.1f}", ha="left", va="center", fontsize=7.5, color=INK)
ax.axhline(0, color=MUTE, lw=0.8)
ax.set_xticks(xs); ax.set_xticklabels([l for _, l in cases])
ax.set_xlim(-0.5, len(cases) - 0.2)
ax.set_ylabel("Change vs 2026 baseline, US$ billion/yr")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7)
save(fig, "Fig4")

# Fig 6. Monte Carlo
fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.5))
for a, key, lab, col in ((axs[0], "residual", "Unexplained shift in China\nnet cost level, US$/t Cu", C2),
                         (axs[1], "cspt_tc_change", "TC change from a 10%\nChinese cut, US$/dmt", C2),
                         (axs[2], "allied_bill", "Support to hold allied output\nat spot terms, US$ million/yr", C1)):
    a.hist([r[key] for r in mc], bins=20, color=col, edgecolor="white", linewidth=0.6)
    a.set_xlabel(lab); a.set_yticks([])
    for side in ("left",):
        a.spines[side].set_visible(False)
axs[0].set_ylabel("Draws")
fig.tight_layout()
save(fig, "Fig6")

R["runtime_seconds"] = time.time() - t0
with open(OUT / "results.json", "w") as f:
    json.dump(R, f, indent=2, default=float)
print(f"done in {R['runtime_seconds']:.0f}s; outputs in {OUT}")
