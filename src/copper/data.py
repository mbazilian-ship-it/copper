"""Load CUPRUM data, build freight, and calibrate the 2025 (or 2026) market.

All quantities are kt of contained copper per year; prices and costs are US$/t Cu.
"""
from __future__ import annotations

import copy
import pathlib
from dataclasses import dataclass, field

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "copper_data.yaml"


@dataclass
class Market:
    meta: dict
    mines: dict            # name -> dict(conc, grade, loc, access)
    sxew: dict             # origin region -> q
    secondary: dict        # origin region -> q
    smelters: dict         # name -> dict(out, cap, cash, credit, loc, floor)
    demand: dict           # name -> dict(q, loc, elasticity)
    params: dict           # supply / smelting / demand settings
    conc_freight: dict = field(default_factory=dict)     # (mine, smelter) -> US$/t Cu
    cath_freight: dict = field(default_factory=dict)     # (origin, demand) -> US$/t Cu
    tariff: dict = field(default_factory=dict)           # (origin, demand) -> US$/t Cu wedge
    blocked: set = field(default_factory=set)            # {(origin, demand)}
    china_base: float | None = None                      # calibrated net-cost level of Chinese smelting
    conc_netback: dict = field(default_factory=dict)     # mine -> calibrated FOB netback (US$/t Cu payable basis)
    sxew_netback: dict = field(default_factory=dict)
    sec_netback: dict = field(default_factory=dict)
    demand_price: dict = field(default_factory=dict)     # demand -> calibrated delivered price
    floor_q: dict = field(default_factory=dict)          # smelter -> committed minimum output
    min_domestic_conc: dict = field(default_factory=dict)  # mine -> minimum kt to own-region smelters
    smelter_cap_mult: dict = field(default_factory=dict)   # smelter -> cap multiplier (scenario use)
    china_wedge: float = 0.0                             # extra support to Chinese smelting (US$/t Cu)

    def copy(self) -> "Market":
        return copy.deepcopy(self)

    # convenience --------------------------------------------------------
    @property
    def lme(self) -> float:
        return self.meta["lme_price"]

    def net_base(self, s: str) -> float:
        """Net cost level (cash minus by-product credit) of smelter region s."""
        if s == "China" and self.china_base is not None:
            return self.china_base - self.china_wedge
        sm = self.smelters[s]
        return sm["cash"] - sm["credit"]

    def free_metal(self) -> float:
        return (1.0 - self.meta["payable_share"]) * self.lme

    def tc_equivalent(self, margin: float) -> float:
        """Smelter margin (cathode value less payable value) -> TC in $/dmt (RC = TC/10 c/lb)."""
        return (margin - self.free_metal()) / self.meta["conc_tc_per_tcu_factor"]

    def margin_from_tc(self, tc: float) -> float:
        return tc * self.meta["conc_tc_per_tcu_factor"] + self.free_metal()


def _load(path=DATA) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _dist(table: dict, a: str, b: str) -> float:
    if a == b:
        return 0.0
    if a in table and b in table[a]:
        return float(table[a][b])
    if b in table and a in table[b]:
        return float(table[b][a])
    raise KeyError(f"no distance {a}-{b}")


def build_freight(mkt: Market, raw: dict, conc_mult=1.0, cath_mult=1.0, overland=None) -> None:
    fr = raw["freight"]
    dist = raw["distances"]
    over = dict(fr["overland"])
    if overland:
        over.update(overland)
    port = fr["rail_equivalent_nm"]
    wet = 1.0 - fr["moisture"]

    def sea(a, b, fixed, per_nm):
        pa, pb = port.get(a, a), port.get(b, b)
        if pa == pb:
            return None
        return fixed + per_nm * _dist(dist, pa, pb)

    mkt.conc_freight = {}
    for i, m in mkt.mines.items():
        cu_per_wmt = m["grade"] * wet
        for s, sm in mkt.smelters.items():
            if m.get("access") and s not in m["access"]:
                continue
            if i == s:
                per_wmt = fr["local_conc"]
            else:
                d = sea(m["loc"], sm["loc"], fr["conc_fixed"], fr["conc_per_nm"])
                per_wmt = fr["local_conc"] if d is None else d
                per_wmt += over.get(m["loc"], 0.0) + over.get(sm["loc"], 0.0)
            mkt.conc_freight[(i, s)] = conc_mult * per_wmt / cu_per_wmt

    origins = sorted(set(mkt.smelters) | set(mkt.sxew) | set(mkt.secondary))
    loc = {o: mkt.smelters[o]["loc"] if o in mkt.smelters else mkt.mines[o]["loc"] for o in origins}
    mkt.cath_freight = {}
    for o in origins:
        for j, dm in mkt.demand.items():
            if (o, j) in mkt.blocked:
                continue
            if loc[o] == dm["loc"]:
                c = fr["local_cathode"]
            else:
                d = sea(loc[o], dm["loc"], fr["cathode_fixed"], fr["cathode_per_nm"])
                c = fr["local_cathode"] if d is None else d
                c += over.get(loc[o], 0.0) + over.get(dm["loc"], 0.0)
            mkt.cath_freight[(o, j)] = cath_mult * c


def build_market(path=DATA, year: int = 2025, **freight_kw) -> Market:
    raw = _load(path)
    meta = dict(raw["meta"])
    mines = {k: dict(v) for k, v in raw["mines"].items()}
    sxew = {k: float(v["q"]) for k, v in raw["sxew"].items()}
    sec = {k: float(v["q"]) for k, v in raw["secondary"].items()}
    smelters = {k: dict(v) for k, v in raw["smelters"].items()}
    demand = {k: dict(v, elasticity=raw["demand_elasticity"]) for k, v in raw["demand"].items()}
    params = dict(mine_supply=raw["mine_supply"], sxew_supply=raw["sxew_supply"],
                  secondary_supply=raw["secondary_supply"], smelting=raw["smelting"],
                  demand_qmax_mult=raw["demand_qmax_mult"])

    if year == 2026:
        y = raw["year_2026"]
        meta["lme_price"] = y["lme_price"]
        for i, m in mines.items():
            m["conc"] *= 1.0 + y["conc_overrides"].get(i, y["conc_change"])
        sxew = {k: v * (1 + y["sxew_change"]) for k, v in sxew.items()}
        sec = {k: v * (1 + y["secondary_change"]) for k, v in sec.items()}
        for s, add in y["capacity_additions"].items():
            smelters[s]["cap"] += add
        for s, sm in smelters.items():
            sm["credit"] += y["credit_change"]["China"] if s == "China" else y["credit_change"]["others"]
            sm["out"] *= y["floor_changes"].get(s, 1.0)
        # China's 2026 output: whatever concentrate is left after ex-China committed output
        total_conc = sum(m["conc"] for m in mines.values())
        smelters["China"]["out"] = total_conc - sum(sm["out"] for s, sm in smelters.items() if s != "China")
        # demand: 2025 use grown by observed 2026 usage growth; RoW closes the balance below
        for d in demand.values():
            d["q"] *= 1 + y["demand_change"]
        meta["calibration_year"] = 2026

    # RoW demand is the residual that closes the refined balance in the calibration year
    supply = sum(m["conc"] for m in mines.values()) + sum(sxew.values()) + sum(sec.values())
    demand["RoW"]["q"] += supply - sum(d["q"] for d in demand.values())

    mkt = Market(meta=meta, mines=mines, sxew=sxew, secondary=sec, smelters=smelters,
                 demand=demand, params=params,
                 blocked={tuple(p) for p in raw.get("blocked_cathode", [])})
    mkt.china_base = raw["smelting"]["china_base_init"] - 0.0
    mkt.floor_q = {s: sm["out"] * params["smelting"]["floor_share"]
                   for s, sm in smelters.items() if sm["floor"]}
    build_freight(mkt, raw, **freight_kw)
    return mkt


def observed_margin(mkt: Market, kind: str = "spot") -> float:
    """Observed smelter margin (US$/t Cu) for the calibration year from the TC data."""
    tc = mkt.meta["observed_tc"]
    yr = mkt.meta["calibration_year"]
    key = f"{kind}_{yr}_avg" if kind == "spot" else f"benchmark_{yr}"
    return mkt.margin_from_tc(tc[key])


def calibrate(mkt: Market | None = None, target_margin: float | None = None,
              verbose: bool = False, tol: float = 0.5) -> Market:
    """Calibrate China's net-cost level, then anchor every supply and demand curve.

    Step 1. With every quantity fixed at its observed level, find the level of the
            Chinese smelting cost curve at which the Chinese smelter margin (cathode
            value less concentrate value, both delivered to China) equals the observed
            spot margin.
    Step 2. Read concentrate netbacks, SX-EW and secondary netbacks, and delivered
            demand prices from the duals of the fixed-quantity problem, with the
            China cathode price pinned to the LME average.
    """
    from .model import solve_fixed

    mkt = (mkt or build_market()).copy()
    target = observed_margin(mkt) if target_margin is None else target_margin

    lo, hi = -1500.0, 1500.0
    for _ in range(60):
        mkt.china_base = 0.5 * (lo + hi)
        res = solve_fixed(mkt)
        m = res["margin"]["China"]
        if abs(m - target) < tol:
            break
        if m > target:
            hi = mkt.china_base
        else:
            lo = mkt.china_base
    res = solve_fixed(mkt)
    mkt.conc_netback = dict(res["conc_fob"])
    mkt.sxew_netback = {o: res["cath_origin"][o] for o in mkt.sxew}
    mkt.sec_netback = {o: res["cath_origin"][o] for o in mkt.secondary}
    mkt.demand_price = dict(res["cath_delivered"])
    if verbose:
        print(f"[calibrate {mkt.meta['calibration_year']}] China net-cost level {mkt.china_base:.1f} "
              f"US$/t Cu; China margin {res['margin']['China']:.1f} (target {target:.1f}); "
              f"TC-equivalent {mkt.tc_equivalent(res['margin']['China']):.1f} $/dmt")
    return mkt
