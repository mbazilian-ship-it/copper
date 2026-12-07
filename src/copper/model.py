"""The CUPRUM two-stage spatial equilibrium linear program.

Stage 1 moves copper concentrate from mines to smelters. Stage 2 moves cathode from
smelters, SX-EW plants and secondary refineries to demand regions. Smelting is a
capacity-constrained activity with a stepped net cost (cash cost less by-product
credits). Following Samuelson (1952) and Takayama and Judge (1964), the program
minimises supply, freight and processing cost less the area under the demand curves,
so prices are the duals of the node balances:

    u_i  free-on-board concentrate value at mine i
    w_s  delivered concentrate value at smelter s
    o_r  cathode value at origin r
    v_j  delivered cathode price in demand region j

On every active link, w_s = u_i + concentrate freight, o_r = w_s + marginal net
processing cost (plus capacity rent, less any support needed to hold a committed
floor), and v_j = o_r + cathode freight + tariff. The smelter margin o_s - w_s is the
model's treatment and refining charge plus free metal, per tonne of copper.

Units: kt Cu per year and US$ per t Cu.
"""
from __future__ import annotations

import pulp

from .data import Market


def _n(*parts) -> str:
    return "_".join(str(p) for p in parts).replace(" ", "_").replace(".", "").replace("-", "m")


def _solver():
    return pulp.PULP_CBC_CMD(msg=0)


def staircase_supply(q: float, price: float, elasticity: float, band: float, steps: int,
                     infra_share: float):
    """Stepped supply around (q, price): an inframarginal block plus a sloped band.

    Returns [(width, cost)]. The anchor q sits in the middle of the middle step.
    """
    out = []
    lo = q * (1 - band)
    if lo > 0:
        out.append((lo, infra_share * price))
    w = 2 * band * q / steps
    slope = price / (elasticity * q)
    mid = (steps - 1) / 2
    for k in range(steps):
        out.append((w, price + (k - mid) * w * slope))
    return out


def staircase_demand(q: float, price: float, elasticity: float, fine_band: float = 0.08,
                     fine_step: float = 0.0002, coarse_step: float = 0.01, qmax_mult: float = 1.6):
    """Discretise the linear inverse demand p(Q) = P[1 + (Q/Q0 - 1)/e].

    Steps are fine (fine_step x Q0 wide) within +/- fine_band of the anchor Q0, where
    all scenario outcomes fall, and coarse outside it. The anchor sits at the midpoint
    of a fine step, so the anchor price is reproduced exactly. Returns [(width, wtp)].
    """
    slope = price / (abs(elasticity) * q)
    wf, wc = fine_step * q, coarse_step * q
    nf = int(fine_band / fine_step)
    start = q - (nf + 0.5) * wf
    edges = []
    x = 0.0
    while x + wc <= start:
        edges.append((x, wc)); x += wc
    if start - x > 1e-9:
        edges.append((x, start - x)); x = start
    for _ in range(2 * nf + 1):
        edges.append((x, wf)); x += wf
    while x + wc <= qmax_mult * q:
        edges.append((x, wc)); x += wc
    out = []
    for x0, w in edges:
        wtp = price + slope * (q - (x0 + w / 2))
        if wtp <= 0:
            break
        out.append((w, wtp))
    return out


def smelter_tiers(mkt: Market, s: str):
    """[(width, net cost)] for smelter region s."""
    sp = mkt.params["smelting"]
    n, spread = sp["tiers"], sp["spread"]
    cap = mkt.smelters[s]["cap"] * mkt.smelter_cap_mult.get(s, 1.0)
    base = mkt.net_base(s)
    w = cap / n
    return [(w, base - spread + spread * (2 * k + 1) / n) for k in range(n)]


def _build(mkt: Market, fixed: bool, conc_avail=None, demand_scale=None, extra_conc=None):
    conc_avail = conc_avail or {}
    demand_scale = demand_scale or {}
    extra_conc = extra_conc or {}
    p = mkt.params
    prob = pulp.LpProblem("cuprum", pulp.LpMinimize)
    obj = []

    # --- supply of concentrate ------------------------------------------------
    g, gsteps = {}, {}
    for i, m in mkt.mines.items():
        q = m["conc"] * conc_avail.get(i, 1.0) + extra_conc.get(i, 0.0)
        if fixed:
            g[(i, 0)] = pulp.LpVariable(_n("g", i, 0), q, q)
            gsteps[i] = [(q, 0.0)]
        else:
            ms = p["mine_supply"]
            st = staircase_supply(m["conc"], mkt.conc_netback[i], ms["elasticity"], ms["band"],
                                  ms["steps"], ms["inframarginal_cost_share"])
            a = conc_avail.get(i, 1.0)
            st = [(w * a, c) for w, c in st]
            if extra_conc.get(i):
                st.append((extra_conc[i], 0.45 * mkt.conc_netback[i]))
            gsteps[i] = st
            for k, (w, c) in enumerate(st):
                g[(i, k)] = pulp.LpVariable(_n("g", i, k), 0, w)
                obj.append(c * g[(i, k)])

    # --- concentrate shipments ------------------------------------------------
    xc = {k: pulp.LpVariable(_n("xc", *k), 0) for k in mkt.conc_freight}
    obj += [mkt.conc_freight[k] * v for k, v in xc.items()]

    # --- smelting -------------------------------------------------------------
    z, ztiers = {}, {}
    for s in mkt.smelters:
        ztiers[s] = smelter_tiers(mkt, s)
        for k, (w, c) in enumerate(ztiers[s]):
            z[(s, k)] = pulp.LpVariable(_n("z", s, k), 0, w)
            obj.append(c * z[(s, k)])

    # --- SX-EW and secondary --------------------------------------------------
    e, h = {}, {}
    for kind, src, store, prm, nb in (("e", mkt.sxew, e, p["sxew_supply"], mkt.sxew_netback),
                                      ("h", mkt.secondary, h, p["secondary_supply"], mkt.sec_netback)):
        for r, q in src.items():
            if fixed:
                store[(r, 0)] = pulp.LpVariable(_n(kind, r, 0), q, q)
            else:
                for k, (w, c) in enumerate(staircase_supply(q, nb[r], prm["elasticity"], prm["band"],
                                                            prm["steps"], 0.45)):
                    store[(r, k)] = pulp.LpVariable(_n(kind, r, k), 0, w)
                    obj.append(c * store[(r, k)])

    # --- cathode shipments ----------------------------------------------------
    y = {k: pulp.LpVariable(_n("y", *k), 0) for k in mkt.cath_freight}
    obj += [(mkt.cath_freight[k] + mkt.tariff.get(k, 0.0)) * v for k, v in y.items()]

    # --- demand ---------------------------------------------------------------
    d, dsteps = {}, {}
    for j, dm in mkt.demand.items():
        q = dm["q"] * demand_scale.get(j, 1.0)
        if fixed:
            d[(j, 0)] = pulp.LpVariable(_n("d", j, 0), q, q)
            dsteps[j] = [(q, 0.0)]
        else:
            dsteps[j] = staircase_demand(q, mkt.demand_price[j], dm["elasticity"],
                                         qmax_mult=p["demand_qmax_mult"])
            for k, (w, wtp) in enumerate(dsteps[j]):
                d[(j, k)] = pulp.LpVariable(_n("d", j, k), 0, w)
                obj.append(-wtp * d[(j, k)])

    prob += pulp.lpSum(obj)

    # --- balances -------------------------------------------------------------
    for i in mkt.mines:
        prob += (pulp.lpSum(v for (a, k), v in g.items() if a == i)
                 - pulp.lpSum(v for (a, s), v in xc.items() if a == i) == 0), _n("mine", i)
    for s in mkt.smelters:
        prob += (pulp.lpSum(v for (a, b), v in xc.items() if b == s)
                 - pulp.lpSum(z[(s, k)] for k in range(len(ztiers[s]))) == 0), _n("smelt", s)
    origins = sorted(set(mkt.smelters) | set(mkt.sxew) | set(mkt.secondary))
    for r in origins:
        prod = pulp.lpSum(v for (a, k), v in z.items() if a == r)
        prod += pulp.lpSum(v for (a, k), v in e.items() if a == r)
        prod += pulp.lpSum(v for (a, k), v in h.items() if a == r)
        prob += (prod - pulp.lpSum(v for (a, b), v in y.items() if a == r) == 0), _n("orig", r)
    for j in mkt.demand:
        prob += (pulp.lpSum(v for (a, b), v in y.items() if b == j)
                 - pulp.lpSum(v for (a, k), v in d.items() if a == j) == 0), _n("dem", j)

    # --- policy and commitment constraints -------------------------------------
    for s, f in mkt.floor_q.items():
        cap = mkt.smelters[s]["cap"] * mkt.smelter_cap_mult.get(s, 1.0)
        prob += (pulp.lpSum(z[(s, k)] for k in range(len(ztiers[s]))) >= min(f, cap)), _n("floor", s)
    for i, share in mkt.min_domestic_conc.items():
        if (i, i) in xc:
            prob += (xc[(i, i)] >= share * pulp.lpSum(v for (a, k), v in g.items() if a == i)), _n("dom", i)

    return prob, dict(g=g, xc=xc, z=z, e=e, h=h, y=y, d=d, ztiers=ztiers, gsteps=gsteps,
                      dsteps=dsteps, origins=origins)


def _collect(mkt: Market, prob, V, shift: float = 0.0) -> dict:
    val = lambda v: v.value() or 0.0
    C = prob.constraints
    pi = lambda name: C[name].pi
    res = dict(status=pulp.LpStatus[prob.status])
    res["conc_fob"] = {i: pi(_n("mine", i)) + shift for i in mkt.mines}
    res["conc_delivered"] = {s: pi(_n("smelt", s)) + shift for s in mkt.smelters}
    res["cath_origin"] = {r: pi(_n("orig", r)) + shift for r in V["origins"]}
    res["cath_delivered"] = {j: pi(_n("dem", j)) + shift for j in mkt.demand}
    res["margin"] = {s: res["cath_origin"][s] - res["conc_delivered"][s] for s in mkt.smelters}
    res["tc_eq"] = {s: mkt.tc_equivalent(m) for s, m in res["margin"].items()}
    res["floor_support"] = {s: C[_n("floor", s)].pi for s in mkt.floor_q if _n("floor", s) in C}
    res["conc_supply"] = {i: sum(val(v) for (a, k), v in V["g"].items() if a == i) for i in mkt.mines}
    res["conc_flows"] = {k: val(v) for k, v in V["xc"].items() if val(v) > 1e-6}
    res["smelt"] = {s: sum(val(V["z"][(s, k)]) for k in range(len(V["ztiers"][s]))) for s in mkt.smelters}
    res["sxew"] = {r: sum(val(v) for (a, k), v in V["e"].items() if a == r) for r in mkt.sxew}
    res["secondary"] = {r: sum(val(v) for (a, k), v in V["h"].items() if a == r) for r in mkt.secondary}
    res["cath_flows"] = {k: val(v) for k, v in V["y"].items() if val(v) > 1e-6}
    res["cons"] = {j: sum(val(v) for (a, k), v in V["d"].items() if a == j) for j in mkt.demand}
    tot = sum(res["smelt"].values())
    res["china_smelt_share"] = res["smelt"]["China"] / tot if tot else 0.0
    # smelter operating surplus: margin x output less tier costs
    surplus = {}
    for s in mkt.smelters:
        rev = res["margin"][s] * res["smelt"][s]
        cost = sum(c * val(V["z"][(s, k)]) for k, (_, c) in enumerate(V["ztiers"][s]))
        surplus[s] = (rev - cost) / 1e3   # US$ million (kt x $/t / 1e3)
    res["smelter_surplus_musd"] = surplus
    # minimum transfer that keeps every operating tier at break-even at the spot margin (US$ million)
    res["min_transfer_musd"] = {s: sum(max(0.0, c - res["margin"][s]) * val(V["z"][(s, k)])
                                       for k, (_, c) in enumerate(V["ztiers"][s])) / 1e3 for s in mkt.smelters}
    # share of each mine's supply band in use: 0 = bottom edge, 1 = top edge (band edges flag truncation)
    edge = {}
    for i in mkt.mines:
        st = V["gsteps"][i]
        if len(st) > 2:
            band = st[1:]
            used = sum(val(V["g"][(i, k)]) for k in range(1, len(st)))
            edge[i] = used / sum(w for w, _ in band) if band else 0.0
    res["mine_band_position"] = edge
    res["objective"] = pulp.value(prob.objective)
    return res


def solve_fixed(mkt: Market) -> dict:
    """Least-cost routing of observed quantities; prices normalised to LME in China."""
    prob, V = _build(mkt, fixed=True)
    prob.solve(_solver())
    if pulp.LpStatus[prob.status] != "Optimal":
        raise RuntimeError(f"calibration LP not optimal: {pulp.LpStatus[prob.status]}")
    raw = prob.constraints[_n("dem", mkt.meta["price_anchor_region"])].pi
    return _collect(mkt, prob, V, shift=mkt.lme - raw)


def solve_spe(mkt: Market, conc_avail=None, demand_scale=None, extra_conc=None) -> dict:
    """Solve the spatial price equilibrium with price-responsive supply and demand."""
    prob, V = _build(mkt, fixed=False, conc_avail=conc_avail, demand_scale=demand_scale,
                     extra_conc=extra_conc)
    prob.solve(_solver())
    res = _collect(mkt, prob, V)
    # consumer surplus by region (US$ million), relative to zero consumption
    cs = {}
    for j in mkt.demand:
        tot = 0.0
        for k, (w, wtp) in enumerate(V["dsteps"][j]):
            q = V["d"][(j, k)].value() or 0.0
            tot += (wtp - res["cath_delivered"][j]) * q
        cs[j] = tot / 1e3
    res["consumer_surplus_musd"] = cs
    return res


def solve_with_ad_valorem(mkt: Market, rate: dict, iters: int = 4, **kw) -> dict:
    """Apply ad valorem tariffs {(origin, dest) or ('*', dest): rate} by fixed-point iteration
    on the origin cathode price (customs value approximated by the origin price)."""
    m = mkt.copy()
    res = solve_spe(m, **kw)
    for _ in range(iters):
        m.tariff = {}
        for (o, j) in m.cath_freight:
            r = rate.get((o, j), rate.get(("*", j), 0.0))
            if r and o != j:
                m.tariff[(o, j)] = r * res["cath_origin"][o]
        res = solve_spe(m, **kw)
    res["tariff_applied"] = dict(m.tariff)
    return res


def arbitrage_gaps(mkt: Market, res: dict) -> dict:
    """Delivered minus (origin + freight + tariff) on active cathode links; zero at equilibrium."""
    return {(o, j): res["cath_delivered"][j] - res["cath_origin"][o]
            - mkt.cath_freight[(o, j)] - mkt.tariff.get((o, j), 0.0)
            for (o, j) in res["cath_flows"]}
