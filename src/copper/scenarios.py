"""Backcast, policy scenarios, strategic buyer analysis and Monte Carlo for CUPRUM."""
from __future__ import annotations

import random

from .data import Market, build_market, calibrate, observed_margin, _load
from .model import solve_spe, solve_with_ad_valorem

ALLIES = ["Japan", "Korea", "Europe", "USA", "Canada", "Australia"]


# ----------------------------------------------------------------------------- helpers
def summary(mkt: Market, res: dict) -> dict:
    """Headline numbers used throughout the paper."""
    allied = sum(res["smelt"][s] for s in ALLIES)
    support = {s: res["floor_support"].get(s, 0.0) for s in mkt.floor_q}
    bill = sum(support[s] * res["smelt"][s] for s in ALLIES) / 1e3   # US$ million per year
    return dict(
        china_price=res["cath_delivered"]["China"],
        us_price=res["cath_delivered"]["USA"],
        us_premium=res["cath_delivered"]["USA"] - res["cath_delivered"]["China"],
        china_margin=res["margin"]["China"],
        china_tc=mkt.tc_equivalent(res["margin"]["China"]),
        china_smelt=res["smelt"]["China"],
        china_share=res["china_smelt_share"],
        allied_smelt=allied,
        allied_support_bill_musd=bill,
        conc_supply=sum(res["conc_supply"].values()),
        refined_use=sum(res["cons"].values()),
        us_smelt=res["smelt"]["USA"],
        us_use=res["cons"]["USA"],
        us_imports=sum(v for (o, j), v in res["cath_flows"].items() if j == "USA" and o != "USA"),
    )


def apply_2026(mkt: Market) -> tuple[Market, dict]:
    """Move a 2025-calibrated market to 2026 fundamentals without recalibrating.

    Returns the modified market and keyword arguments for solve_spe.
    """
    y = _load()["year_2026"]
    m = mkt.copy()
    for s, add in y["capacity_additions"].items():
        m.smelters[s]["cap"] += add
    for s, sm in m.smelters.items():
        if s == "China":
            m.china_base -= y["credit_change"]["China"]
        else:
            sm["credit"] += y["credit_change"]["others"]
    for s in m.floor_q:
        m.floor_q[s] *= y["floor_changes"].get(s, 1.0)
    m.sxew = {k: v * (1 + y["sxew_change"]) for k, v in m.sxew.items()}
    m.secondary = {k: v * (1 + y["secondary_change"]) for k, v in m.secondary.items()}
    kw = dict(conc_avail={i: 1 + y["conc_overrides"].get(i, y["conc_change"]) for i in m.mines},
              demand_scale={j: 1 + y["demand_change"] for j in m.demand})
    return m, kw


def backcast_2026(m25: Market) -> dict:
    """Run the 2025-calibrated model forward on 2026 fundamentals and compare the margin
    it predicts with the margin observed in 2026 spot treatment charges."""
    m, kw = apply_2026(m25)
    res = solve_spe(m, **kw)
    m6 = build_market(year=2026)
    obs = observed_margin(m6)
    return dict(model_margin=res["margin"]["China"], observed_margin=obs,
                model_margin_2025=solve_spe(m25)["margin"]["China"],
                observed_margin_2025=observed_margin(m25),
                gap=obs - res["margin"]["China"], result=res, market=m, kw=kw)


def implied_wedge(m25: Market, m26: Market) -> dict:
    """Decompose the change in the calibrated Chinese net-cost level, 2025 to 2026."""
    y = _load()["year_2026"]
    total = m26.china_base - m25.china_base
    credit = -y["credit_change"]["China"]
    return dict(base_2025=m25.china_base, base_2026=m26.china_base, total_change=total,
                credit_part=credit, residual=total - credit,
                residual_tc=(total - credit) / m26.meta["conc_tc_per_tcu_factor"])


# ----------------------------------------------------------------------------- scenarios
def cspt_cut(m26: Market, base: dict, cut: float = 0.10) -> dict:
    """Chinese smelters hold concentrate-fed output to (1 - cut) x baseline output."""
    m = m26.copy()
    m.smelter_cap_mult["China"] = (1 - cut) * base["smelt"]["China"] / m.smelters["China"]["cap"]
    return solve_spe(m)


def us_tariff(m26: Market, rate: float, domestic_share: float = 0.0) -> tuple[Market, dict]:
    m = m26.copy()
    if domestic_share:
        m.min_domestic_conc["USA"] = domestic_share
    res = solve_with_ad_valorem(m, {("*", "USA"): rate})
    m.tariff = res["tariff_applied"]
    return m, res


def tariff_welfare(m26: Market, base: dict, mt: Market, res: dict) -> dict:
    """US-side accounting of a refined copper tariff, US$ million per year."""
    rev = sum(mt.tariff.get((o, j), 0.0) * v for (o, j), v in res["cath_flows"].items() if j == "USA") / 1e3
    return dict(
        consumer=res["consumer_surplus_musd"]["USA"] - base["consumer_surplus_musd"]["USA"],
        smelters=res["smelter_surplus_musd"]["USA"] - base["smelter_surplus_musd"]["USA"],
        tariff_revenue=rev,
        us_smelt_change=res["smelt"]["USA"] - base["smelt"]["USA"],
    )


def allied_exit(m26: Market) -> dict:
    """Remove the output floors of allied custom smelters (Japan, Korea, Europe, USA,
    Canada, Australia), letting them shed volume when the margin is below their cost."""
    m = m26.copy()
    for s in ALLIES:
        m.floor_q.pop(s, None)
    return solve_spe(m)


def dominant_buyer(m26: Market, base: dict, cuts=None) -> list[dict]:
    """Grid over coordinated cuts to Chinese concentrate-fed output; report Chinese smelter
    surplus, Chinese consumer surplus, and the margin. A coordinated buyer would choose the
    cut that maximises its own surplus."""
    cuts = cuts or [0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    out = []
    for c in cuts:
        r = cspt_cut(m26, base, c) if c > 0 else base
        # first-order producer gains to Chinese mines and Chinese SX-EW and secondary refiners (US$ million)
        mines = (r["conc_fob"]["China"] - base["conc_fob"]["China"]) * 0.5 * (r["conc_supply"]["China"] + base["conc_supply"]["China"]) / 1e3
        refiners = (r["cath_origin"]["China"] - base["cath_origin"]["China"]) * 0.5 * (
            r["secondary"]["China"] + base["secondary"]["China"] + r["sxew"]["China"] + base["sxew"]["China"]) / 1e3
        out.append(dict(cut=c, margin=r["margin"]["China"], tc=m26.tc_equivalent(r["margin"]["China"]),
                        china_smelter_surplus=r["smelter_surplus_musd"]["China"],
                        china_consumer_surplus=r["consumer_surplus_musd"]["China"],
                        china_user_change=r["consumer_surplus_musd"]["China"] - base["consumer_surplus_musd"]["China"],
                        china_smelter_change=r["smelter_surplus_musd"]["China"] - base["smelter_surplus_musd"]["China"],
                        china_mines_change=mines, china_refiners_change=refiners,
                        absorbed={s: r["smelt"][s] - base["smelt"][s] for s in m26.smelters if s != "China"
                                  and abs(r["smelt"][s] - base["smelt"][s]) > 1},
                        world_price=r["cath_delivered"]["China"],
                        allied_support_bill=summary(m26, r)["allied_support_bill_musd"]))
    return out


def supply_shock(m26: Market, conc_avail=None, extra_conc=None) -> dict:
    return solve_spe(m26, conc_avail=conc_avail, extra_conc=extra_conc)


def byproduct_shift(m26: Market, delta_ex_china: float, delta_china: float = 0.0) -> dict:
    m = m26.copy()
    for s, sm in m.smelters.items():
        if s != "China":
            sm["credit"] += delta_ex_china
    m.china_base -= delta_china
    return solve_spe(m)


def lobito(m26: Market, overland_af: float = 120.0) -> dict:
    """Lower the Copperbelt overland cost (a rail corridor to the coast)."""
    from .data import build_freight
    m = m26.copy()
    build_freight(m, _load(), overland={"AF": overland_af})
    return solve_spe(m)


# ----------------------------------------------------------------------------- sensitivity
def spread_sensitivity(spreads=(75, 150, 250)) -> list[dict]:
    out = []
    for sp in spreads:
        m25 = build_market(); m25.params["smelting"]["spread"] = sp; m25 = calibrate(m25)
        m26 = build_market(year=2026); m26.params["smelting"]["spread"] = sp; m26 = calibrate(m26)
        b = solve_spe(m26)
        cut = cspt_cut(m26, b)
        bc = backcast_2026(m25)
        out.append(dict(spread=sp, residual=implied_wedge(m25, m26)["residual"],
                        backcast_margin=bc["model_margin"],
                        cspt_tc_change=m26.tc_equivalent(cut["margin"]["China"]) - m26.tc_equivalent(b["margin"]["China"])))
    return out


def monte_carlo(n: int = 100, seed: int = 7) -> list[dict]:
    """Joint uncertainty over elasticities, cost structure and freight.

    Each draw rebuilds and recalibrates both years, then reruns the 10% Chinese cut and
    the 30% US tariff.
    """
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        eps_d = rng.uniform(-0.35, -0.08)
        eps_s = rng.uniform(0.05, 0.50)
        tc_err = (rng.uniform(-15, 15), rng.uniform(-15, 15))   # US$/dmt error in observed spot averages
        cn_cap = rng.uniform(0.9, 1.1)                           # Chinese concentrate-fed capacity
        new_cost = rng.uniform(0.8, 1.3)                         # India and Indonesia cash costs
        spread = rng.uniform(75, 300)
        cost_mult = rng.uniform(0.8, 1.2)
        fr = rng.uniform(0.8, 1.25)
        af = rng.uniform(120, 300)
        dcredit = rng.uniform(0.5, 1.5)

        def prep(year):
            m = build_market(year=year, conc_mult=fr, cath_mult=fr, overland={"AF": af})
            for d in m.demand.values():
                d["elasticity"] = eps_d
            m.params["mine_supply"] = dict(m.params["mine_supply"], elasticity=eps_s)
            m.params["smelting"] = dict(m.params["smelting"], spread=spread)
            for s, sm in m.smelters.items():
                if s in ("India", "Indonesia"):
                    sm["cash"] *= new_cost
                elif s != "China":
                    sm["cash"] *= cost_mult
            m.smelters["China"]["cap"] *= cn_cap
            return m

        def tgt(m, k):
            return m.margin_from_tc(m.meta["observed_tc"][f"spot_{m.meta['calibration_year']}_avg"] + tc_err[k])

        m25 = prep(2025)
        m25 = calibrate(m25, target_margin=tgt(m25, 0))
        m26 = prep(2026)
        y = _load()["year_2026"]
        for s, sm in m26.smelters.items():   # scale the assumed 2026 credit change
            delta = y["credit_change"]["China"] if s == "China" else y["credit_change"]["others"]
            sm["credit"] += (dcredit - 1) * delta
        m26 = calibrate(m26, target_margin=tgt(m26, 1))
        b = solve_spe(m26)
        cut = cspt_cut(m26, b)
        _, t30 = us_tariff(m26, 0.30)
        resid = (m26.china_base - m25.china_base) + y["credit_change"]["China"] * dcredit
        rows.append(dict(eps_d=eps_d, eps_s=eps_s, spread=spread, cost_mult=cost_mult, freight=fr,
                         af=af, dcredit=dcredit, tc_err_2025=tc_err[0], tc_err_2026=tc_err[1],
                         cn_cap=cn_cap, new_cost=new_cost, residual=resid,
                         band_max=max(max(b["mine_band_position"].values()), max(cut["mine_band_position"].values())),
                         band_min=min(min(b["mine_band_position"].values()), min(cut["mine_band_position"].values())),
                         cspt_tc_change=m26.tc_equivalent(cut["margin"]["China"]) - m26.tc_equivalent(b["margin"]["China"]),
                         cspt_price_change=cut["cath_delivered"]["China"] - b["cath_delivered"]["China"],
                         t30_us_premium=t30["cath_delivered"]["USA"] - t30["cath_delivered"]["China"],
                         t30_us_smelt=t30["smelt"]["USA"],
                         allied_bill=summary(m26, b)["allied_support_bill_musd"]))
    return rows


# ----------------------------------------------------------------------------- additions after review
def us_direct_support(m26: Market, target: float) -> dict:
    """Hold US concentrate-fed output at `target` kt by an output floor, with no tariff.
    The floor dual is the uniform payment per tonne; min_transfer is the tier-by-tier minimum."""
    m = m26.copy()
    m.floor_q["USA"] = target
    r = solve_spe(m)
    return dict(result=r, payment_per_t=r["floor_support"]["USA"],
                uniform_bill_musd=r["floor_support"]["USA"] * r["smelt"]["USA"] / 1e3,
                min_transfer_musd=r["min_transfer_musd"]["USA"], us_smelt=r["smelt"]["USA"],
                us_price=r["cath_delivered"]["USA"])


def decompose_2026(m25: Market) -> list[tuple[str, float]]:
    """Sequential decomposition of the change in the China spot margin, 2025 to 2026, as
    implied by the 2025 calibration. Order: smelting capacity and committed output; mine,
    SX-EW and secondary supply; demand; by-product credits. Returns [(label, change in margin)]."""
    y = _load()["year_2026"]
    steps = []
    m = m25.copy()
    prev = solve_spe(m)["margin"]["China"]
    for s, add in y["capacity_additions"].items():
        m.smelters[s]["cap"] += add
    for s in m.floor_q:
        m.floor_q[s] *= y["floor_changes"].get(s, 1.0)
    r = solve_spe(m)["margin"]["China"]; steps.append(("Smelting capacity and committed output", r - prev)); prev = r
    conc = {i: 1 + y["conc_overrides"].get(i, y["conc_change"]) for i in m.mines}
    m.sxew = {k: v * (1 + y["sxew_change"]) for k, v in m.sxew.items()}
    m.secondary = {k: v * (1 + y["secondary_change"]) for k, v in m.secondary.items()}
    r = solve_spe(m, conc_avail=conc)["margin"]["China"]; steps.append(("Mine, SX-EW and secondary supply", r - prev)); prev = r
    dem = {j: 1 + y["demand_change"] for j in m.demand}
    r = solve_spe(m, conc_avail=conc, demand_scale=dem)["margin"]["China"]; steps.append(("Refined demand", r - prev)); prev = r
    m.china_base -= y["credit_change"]["China"]
    for s, sm in m.smelters.items():
        if s != "China":
            sm["credit"] += y["credit_change"]["others"]
    r = solve_spe(m, conc_avail=conc, demand_scale=dem)["margin"]["China"]; steps.append(("By-product credits", r - prev))
    return steps


def blended_calibration_residual(share_benchmark: float = 0.5) -> dict:
    """Residual when China's cost level is calibrated to a blend of benchmark and spot terms."""
    out = {}
    for yr in (2025, 2026):
        m = build_market(year=yr)
        tc = m.meta["observed_tc"]
        blend = share_benchmark * tc[f"benchmark_{yr}"] + (1 - share_benchmark) * tc[f"spot_{yr}_avg"]
        out[yr] = calibrate(m, target_margin=m.margin_from_tc(blend))
    y = _load()["year_2026"]
    total = out[2026].china_base - out[2025].china_base
    return dict(share_benchmark=share_benchmark, residual=total + y["credit_change"]["China"])


def alt_tc_residual(tc_2026: float) -> dict:
    m25 = calibrate(build_market())
    m26 = build_market(year=2026)
    m26 = calibrate(m26, target_margin=m26.margin_from_tc(tc_2026))
    return implied_wedge(m25, m26)


def support_vs_benchmark_share(m: Market, res: dict, shares=None) -> list[tuple[float, float]]:
    """Allied uniform support bill (US$ million) when a share of feed is bought at benchmark terms."""
    shares = shares or [i / 10 for i in range(11)]
    yr = m.meta["calibration_year"]
    gap = m.margin_from_tc(m.meta["observed_tc"][f"benchmark_{yr}"]) - observed_margin(m)
    out = []
    for th in shares:
        bill = sum(max(0.0, res["floor_support"].get(s, 0.0) - th * gap) * res["smelt"][s] for s in ALLIES) / 1e3
        out.append((th, bill))
    return out
