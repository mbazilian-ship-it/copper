"""Basic checks: run with  python -m pytest -q  from the repository root."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from copper.data import build_market, calibrate, observed_margin
from copper.model import arbitrage_gaps, solve_spe
from copper import scenarios as S


def test_2025_calibration_reproduces_observed_market():
    mkt = calibrate(build_market())
    res = solve_spe(mkt)
    assert res["status"] == "Optimal"
    assert abs(res["cath_delivered"]["China"] - mkt.lme) < 1.0
    assert abs(res["margin"]["China"] - observed_margin(mkt)) < 2.0
    for j, d in mkt.demand.items():
        assert abs(res["cons"][j] - d["q"]) < 0.005 * d["q"]
    for s, sm in mkt.smelters.items():
        assert abs(res["smelt"][s] - sm["out"]) < 0.01 * sm["out"] + 5


def test_spatial_arbitrage_holds_on_active_links():
    mkt = calibrate(build_market())
    res = solve_spe(mkt)
    assert max(abs(g) for g in arbitrage_gaps(mkt, res).values()) < 1e-6


def test_2026_calibration_hits_observed_spot_margin():
    mkt = calibrate(build_market(year=2026))
    res = solve_spe(mkt)
    assert abs(res["margin"]["China"] - observed_margin(mkt)) < 2.0


def test_chinese_cut_raises_treatment_charge():
    mkt = calibrate(build_market(year=2026))
    base = solve_spe(mkt)
    cut = S.cspt_cut(mkt, base, 0.10)
    assert cut["margin"]["China"] > base["margin"]["China"]


def test_us_tariff_opens_premium_close_to_rate():
    mkt = calibrate(build_market(year=2026))
    _, res = S.us_tariff(mkt, 0.15)
    prem = res["cath_delivered"]["USA"] - res["cath_delivered"]["China"]
    assert 0.12 * mkt.lme < prem < 0.18 * mkt.lme
