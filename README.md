# CUPRUM: a two-stage spatial equilibrium model of copper concentrate and refined copper trade

CUPRUM is a Samuelson-Takayama-Judge spatial price equilibrium model of world copper, calibrated to calendar 2025 and updated to 2026. Stage one moves copper concentrate from 13 mining regions to 15 smelting regions. Stage two moves cathode from those smelters, and from SX-EW plants and secondary refineries, to 8 demand regions. Smelting carries a capacity limit and a stepped net cost (cash conversion cost less by-product credits). Prices come out as the duals of a welfare-maximising linear program, so the smelter margin, which is the treatment and refining charge plus free metal, is determined inside the model.

The model is built to ask who captures the processing rent when smelting capacity outruns mine supply, what that implies for smelters in the United States and allied countries, and how Chinese output discipline and US tariffs change the answer.

This repository holds the code and data that reproduce every number, table and figure in the accompanying paper.

## Run it in Google Colab

Open `notebooks/CUPRUM_walkthrough.ipynb` from this repository in Colab (File > Open notebook > GitHub, then paste the repository URL). Run the cells in order. The first cell clones the repository and installs the requirements.

## Run it locally

```bash
pip install -r requirements.txt
python run_all.py            # writes outputs/results.json, CSV tables and Figures 1-6 with 200 Monte Carlo draws (about 13 minutes)
python run_all.py --mc 20    # quicker, with a smaller Monte Carlo
python -m pytest -q          # checks calibration, arbitrage and scenario signs
```

PuLP 4 changed its variable API, so `requirements.txt` pins `pulp<4`. The bundled CBC solver is used.

## Layout

| Path | Contents |
|---|---|
| `data/copper_data.yaml` | All market data: mine, SX-EW and secondary supply; smelter output, capacity, costs and credits; demand; freight and distances; the 2026 update. Every value carries a source tag. |
| `data/sources.md` | Full citations, confidence ratings and notes on derived and assumed values |
| `src/copper/data.py` | Loading, freight construction, calibration |
| `src/copper/model.py` | The linear program, the ad valorem tariff loop and the arbitrage check |
| `src/copper/scenarios.py` | Backcast, policy and supply scenarios, coordinated-cut analysis, sensitivity and Monte Carlo |
| `run_all.py` | Reproduces all outputs |
| `notebooks/CUPRUM_walkthrough.ipynb` | Step-by-step Colab notebook |
| `tests/test_model.py` | Calibration, arbitrage and scenario checks |

## Calibration in one paragraph

Mine, SX-EW, secondary and demand quantities are set to 2025 values from the USGS *Mineral Commodity Summaries 2026* and the ICSG *World Copper Factbook 2026*. With every quantity fixed, the program routes concentrate and cathode at least cost, and the level of the Chinese smelting cost curve is chosen so that the margin at Chinese smelters equals the margin implied by the 2025 spot treatment charge (about -US$40/dmt). Concentrate netbacks and delivered prices are read from the duals with the China cathode price pinned to the 2025 LME average of US$9,947/t. Every supply and demand curve is then anchored at its observed quantity and the price the model implies for it. Smelters outside China are held at or above their 2025 output, standing in for term contracts, integration with mines and state support; the dual of that floor is the support per tonne each one needs. The same procedure is repeated for 2026 (SMM spot TC average about -US$136/dmt, LME about US$13,200/t). See `data/sources.md` for what is observed and what is assumed.

## Figures

| File | Content |
|---|---|
| `Fig1` | Model structure |
| `Fig2` | Decomposition of the 2025 to 2026 change in the spot treatment charge |
| `Fig3` | Coordinated Chinese output cuts: spot TC and gains within China |
| `Fig4` | US accounts for 15% and 30% refined tariffs and a direct payment for 600 kt |
| `Fig5` | Allied support bill against the share of feed bought at benchmark terms |
| `Fig6` | Monte Carlo distributions |

## Licence

Code: MIT (see `LICENSE`). Data files cite their original publishers, whose terms apply to the underlying figures.
