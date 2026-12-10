# Public grocery store agent-based model

- **[Interactive simulation](https://havensguide.github.io/PublicGroceryABM/)**: explore every scenario on a map of each site
- **[How the model works](https://havensguide.github.io/PublicGroceryABM/explainer.html)**: a visual walk-through of the math, with numbers you can change
- **[Policy brief (PDF)](The%20Public%20Grocery%20Store%20Is%20Not%20Enough%20Policy%20Brief%20and%20Agent-Based%20Model%20Documentation.pdf)**: the findings, methods and policy recommendations
- **[Notebook](notebooks/model_notebook.py)**: a marimo notebook that runs the model live ([how to run it](#notebook))

An agent-based model of New York City's two announced municipal grocery sites entering their local grocery markets:

- **The Peninsula**, Hunts Point, Bronx (20,000 sq ft)
- **La Marqueta**, East Harlem, Manhattan (9,000 sq ft)

It asks what a city store selling a core basket of groceries 30% below local prices does for nearby households, for rival stores' prices and sales, and for the city's budget, and what a larger network of public stores would do.

The accompanying policy brief, *The Public Grocery Store Is Not Enough*, is in this repo as a PDF and its LaTeX source.

**Open `index.html` to explore the results.** It's self-contained, so it works when opened straight from disk. It has a map of the real tracts and stores, plus controls for site, discount, store capacity, how much shoppers mind travel and model version.

## How the model works

- **Households:** each census tract within 2 km of a site is split into five income groups around its median household income (ACS 2023). Each group divides its monthly core basket among nearby stores and an outside option (bodegas, online, farther stores) using a nested-logit choice. Shoppers weigh price, travel time and store size. In the **base model**, every household weighs a dollar the same way, and the money value of travel time is proportional to income (as in USDOT value-of-time guidance), so who uses the city store *emerges* from the value of time rather than being assumed. The **stronger sorting** version (the model's earlier form) instead assumes price sensitivity rises with the inverse square root of income.
- **Store closures and SNAP (optional experiments):** `exit_exp.py` gives each private store a fixed cost so that it just earns a chosen net margin before the city store opens, and closes stores that fail to cover it for six months; `snap_exp.py` splits each household group into SNAP and non-SNAP households from tract SNAP rates and gives SNAP households a deeper discount at the city store.
- **Travel:** door-to-door times over real networks (`network.py`). Walking follows Census TIGER/Line street centerlines at 4.8 km/h, with expressways and ramps removed so they act as barriers. Transit uses the MTA's GTFS schedules for the subway and Bronx and Manhattan buses on a weekday from 10 am to 2 pm. A ride costs the walk to the stop, half the headway (capped at 20 min), a 2-minute boarding penalty, the scheduled ride and the walk from the stop, plus 2 minutes each way through subway stations; transfers are allowed. Each trip takes the fastest route. The older straight-line estimate (4.8 km/h over 1.3× straight-line distance, or a generic transit trip) is kept as a second travel-time method for comparison.
- **Private stores:** every licensed food store of 2,000–80,000 sq ft within 3 km. Each month, each store moves 40% of the way toward its profit-maximizing price, given everyone else's prices.
- **City store:** each month it prices the basket a fixed % below the demand-weighted price of private stores within 1.5 km. Its capacity comes from floor space. When demand exceeds capacity, a congestion cost (lines, stock-outs) rises until demand fits.
- **Model versions:** `network` = base model on street and transit times (main results); `legacy` = stronger sorting; `straight` = base model with straight-line travel times.
- **Calibration:** for each of three travel-aversion settings and each model version, three parameters are fitted so the model matches a 15% supermarket price-cost margin, a 35% outside share and an average trip of 15, 9 or 5 minutes. Two checks are reported but not targeted: the rival response to a Walmart-style entrant (Basker & Noel 2009), and the income gap in prices paid (Broda, Leibtag & Weinstein 2009).
- **Robustness:** `robust.py` recalibrates and re-runs the headline findings under 22 one-at-a-time assumption changes and 120 random combinations; `robust_summary.py` turns them into the table shown on the page and in the brief.
- **Household benefit:** compensating variation from the choice model, split into the direct effect and the spillover from rivals' price changes.

## Files

| File | What it is |
|---|---|
| `model.py` | The model: households, demand, store pricing, the city store, simulation |
| `prep.py` | Builds `sites.json` (tracts and stores around each site) from the raw data |
| `snap.py` | Adds each tract's SNAP participation rate (ACS 2023 5-year, table B22003) to `sites.json` |
| `geo.py` | Builds `geo.json` (shoreline-clipped tract outlines for the map) |
| `network.py` | Builds `travel.json`: walking and transit travel times from each tract to each store |
| `calibrate.py` | Fits the three model versions and writes `params.json` |
| `run.py` | Runs all 360 scenarios (2 sites × 5 discounts × 4 capacities × 3 travel settings × 3 model versions) and writes `data.json` |
| `scale.py` | Network experiment: 1–8 public stores per study area at 0–30% discounts; `python scale.py base` writes `scale.json`, `python scale.py legacy` writes `scale_legacy.json` |
| `exit_exp.py` | Store-exit experiment: private stores close when they stop covering fixed costs (net margins 1.7%, 4%, 6.5%); single store and Hunts Point networks over 48 months; writes `exit.json` (about 15 minutes) |
| `snap_exp.py` | SNAP-targeted discounts: a posted discount for everyone plus a deeper one for SNAP households; writes `snap.json` |
| `robust.py` | Robustness analysis; `python robust.py oat` and `python robust.py mc 120` write `robust_oat.json` and `robust_mc.json` |
| `robust_summary.py` | Summarizes the robustness runs |
| `build_page.py` | Embeds `data.json`, `exit.json` and `snap.json` into `page_template.html` to make `index.html` |
| `maps.py` | Draws the brief's map figures: household benefit by tract and price change by private store, base model and stronger sorting. `fig_maps.pdf` shows both sites at one discount; `fig_maps_discount.pdf` shows Hunts Point at 0%, 20% and 40%; `python maps.py [discount] [capacity] [travel]`, default `0.30 1 middle` |
| `page_template.html` | The page's source, without the data |
| `data.json` | All scenario results, plus site, tract and store data |
| `index.html` | The interactive results page (built, self-contained) |

## Reproducing

Python 3 with `pip install -r requirements.txt`. Download the raw data into `data/` (not committed):

- `stores.csv`: NYS Retail Food Stores, https://data.ny.gov/api/views/9a8c-vfzj/rows.csv?accessType=DOWNLOAD
- `gaz_tracts_36.txt`: https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2023_Gazetteer/2023_gaz_tracts_36.txt
- `acs_b19013.dat` and `acs_b11001.dat`: https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/data/5YRData/acsdt5y2023-b19013.dat (and the same URL ending in `-b11001.dat`; `acs_b22003.dat`, SNAP receipt, ends in `-b22003.dat`)
- `tl_2023_36_tract.zip`: https://www2.census.gov/geo/tiger/TIGER2023/TRACT/tl_2023_36_tract.zip
- `cb_2023_36_tract_500k.zip`: https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_36_tract_500k.zip
- `tl_2023_36005_roads.zip`, `tl_2023_36061_roads.zip`, `tl_2023_36081_roads.zip`: https://www2.census.gov/geo/tiger/TIGER2023/ROADS/
- `gtfs/gtfs_subway.zip`, `gtfs/gtfs_bx.zip`, `gtfs/gtfs_m.zip`: https://rrgtfsfeeds.s3.amazonaws.com/gtfs_subway.zip (and `gtfs_bx.zip`, `gtfs_m.zip`). The MTA updates these feeds; `network.py` picks the first ordinary Wednesday they all cover, so rebuilding later gives slightly different times.

Then run, from the repo folder:

```
python prep.py
python snap.py          # adds tract SNAP shares (needs data/acs_b22003.dat)
python geo.py
python network.py
python calibrate.py     # optional: params.json is already included; takes several minutes
python robust.py oat   # robustness runs (about 4 min); then: python robust.py mc 120 (about 10 min)
python run.py
python scale.py base   # optional: public network experiment (about 2.5 minutes each)
python scale.py legacy
python exit_exp.py      # store closures
python snap_exp.py      # SNAP-targeted discounts
python build_page.py
python maps.py         # map figures for the brief
```

`sites.json`, `geo.json`, `travel.json` and `params.json` are committed, so you can skip straight to `run.py` without downloading anything.

## data.json layout

- `meta`: fitted parameters for each model version and travel setting, the robustness summary, assumptions, network settings, and the lists of discounts, capacities, travel settings and methods.
- `sites`: for each site, its location and size, its tracts (households, median income, outline), its stores (name, location, sq ft, distance) and `tt`, each tract's minutes to the city store (`best` and `walk` on the networks, `straight` for the estimate).
- `runs`: 360 scenarios keyed `site|discount|capacity|travel|version`, for example `hunts_point|0.30|1|middle|network`. Version is `network` (base model), `legacy` (stronger sorting) or `straight` (base model, straight-line travel). Capacity is a multiple of planned capacity (`0.5`, `1`, `2`) or `none` for no limit. Each run contains:
  - `tot`: headline numbers
  - `q`: results by income fifth
  - `series`: monthly rival prices by distance band
  - `dp` and `dq`: per-store price and sales changes, in the same order as `sites[...].stores`
  - `tcv` and `tpub`: per-tract benefit and city-store share, in the same order as `sites[...].tracts`

Changes are in percent; dollar figures are per month.

## Assumptions and limits

Assumptions are constants at the top of `model.py` and `calibrate.py`, each with a comment. To test sensitivity, change one and re-run `calibrate.py`, `run.py` and `build_page.py`.

Main limits:

- Travel times are for a weekday midday trip out from each tract's central point; they ignore evening and weekend service, crowding, carrying bags and the trip home.
- Rivals respond only through ordinary price competition, not price matching on staples or chain-wide pricing.
- Whether a deep discount raises or lowers nearby private prices depends on how much more price-sensitive lower-income households are, which public data cannot pin down; see the robustness section of the brief.
- Rationing by congestion is pessimistic compared with per-customer limits or a lottery.
- Store sizes come from licensing records and contain some errors.

These are model results under stated assumptions, not forecasts.

## Sources

- NYS Department of Agriculture and Markets, Retail Food Stores (data.ny.gov)
- US Census Bureau: ACS 2023 5-year (B11001, B19013), 2023 Gazetteer, TIGER/Line tracts and roads, and cartographic boundary files
- MTA New York City Transit GTFS schedules (subway, Bronx buses, Manhattan buses), December 2026
- NYC Mayor's Office announcements of La Marqueta, The Peninsula and the 30% discount (2026)
- FTC, *Feeding America in a Time of Crisis* (2024)
- Basker & Noel (2009), *Journal of Economics & Management Strategy*; Arcidiacono, Ellickson, Mela & Singleton (2020), *AEJ: Applied*; Courtemanche & Carden (2014), *Southern Economic Journal*
- Broda, Leibtag & Weinstein (2009), *Journal of Economic Perspectives*; Aguiar & Hurst (2007), *American Economic Review* (income gradient of prices paid)
- US DOT, *Revised Departmental Guidance on Valuation of Travel Time* (2016); Layard, Mayraz & Nickell (2008), *Journal of Public Economics*

## Website

`site/` is a ready-to-host website: `index.html` is a short essay for general readers with figures (drawn by `site_figs.py`), and `simulation.html` and `explainer.html` are copies of the two interactive pages (made by `build_site.py`, which also points their links at each other). The three pages link to each other by relative address, so the folder works on any static host. `vercel.json` tells Vercel to serve `site/` with no build step: import the repository in Vercel and it deploys on every push.

```
python site_figs.py    # figures for the essay
python build_site.py   # copy the two interactive pages into site/
```

## Notebook

`notebooks/model_notebook.py` is a [marimo](https://marimo.io) notebook that imports `model.py` and `scale.py` and runs them live:

1. **Run the model:** one city store at either site, with every scenario control, including a deeper discount for SNAP households and private store closures. It shows the summary figures, a map of benefit by tract and price change by store, price paths by distance and benefit by income fifth.
2. **The equations, live:** pick a census tract and income fifth, and the notebook works through that household's utilities, choice shares, its grocer's best-response markup and its benefit, in its own numbers.
3. **Networks and closures:** one to eight public stores around Hunts Point, with and without closures at a chosen margin.

```
pip install -r requirements.txt
marimo edit notebooks/model_notebook.py   # edit and explore
marimo run notebooks/model_notebook.py    # use it as an app, code hidden
```

## Model explainer

`explainer.html` is a self-contained interactive explainer of how the model works: travel times on the street and transit network, household agents, nested-logit choice and its link to kernel density estimation, best-response pricing, capacity rationing and welfare. A one-street toy town runs the same equations as `model.py` in the browser, and annotated formulas have numbers you can drag. Open it in any browser; it loads KaTeX and a web font from public CDNs for the equations.
