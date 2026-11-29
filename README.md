# Public grocery store agent-based model

An agent-based model of New York City's two announced municipal grocery sites entering their local grocery markets:

- **The Peninsula**, Hunts Point, Bronx (20,000 sq ft)
- **La Marqueta**, East Harlem, Manhattan (9,000 sq ft)

It asks what a city store selling a core basket of groceries 30% below local prices does for nearby households, for rival stores' prices and sales, and for the city's budget.

**Open `index.html` to explore the results.** It's self-contained, so it works when opened straight from disk. It has a map of the real tracts and stores, plus controls for site, discount, store capacity and how much shoppers mind travel.

## How the model works

- **Households:** each census tract within 2 km of a site is split into five income groups around its median household income (ACS 2023). Each group divides its monthly core basket among nearby stores and an outside option (bodegas, online, farther stores) using a nested-logit choice. Shoppers weigh price, round-trip travel time and store size, and lower-income households are more price-sensitive.
- **Travel:** the faster of walking (4.8 km/h over 1.3× straight-line distance) and a generic transit trip. There's no street or transit network yet.
- **Private stores:** every licensed food store of 2,000–80,000 sq ft within 3 km. Each month, each store moves 40% of the way toward its profit-maximizing price, given everyone else's prices.
- **City store:** each month it prices the basket a fixed % below the demand-weighted price of private stores within 1.5 km. Its capacity comes from floor space. When demand exceeds capacity, a congestion cost (lines, stock-outs) rises until demand fits.
- **Calibration:** for each of three travel-aversion settings, three parameters are fitted so the model matches a 15% supermarket price-cost margin, a 35% outside share and an average trip of 15, 9 or 5 minutes. The rival response to a Walmart-style entrant is reported as a check against Basker & Noel (2009).
- **Household benefit:** compensating variation from the choice model, split into the direct effect and the spillover from rivals' price changes.

## Files

| File | What it is |
|---|---|
| `model.py` | The model: households, demand, store pricing, the city store, simulation |
| `prep.py` | Builds `sites.json` (tracts and stores around each site) from the raw data |
| `geo.py` | Builds `geo.json` (shoreline-clipped tract outlines for the map) |
| `calibrate.py` | Fits the parameters and writes `params.json` |
| `run.py` | Runs all 120 scenarios and writes `data.json` |
| `build_page.py` | Embeds `data.json` into `page_template.html` to make `index.html` |
| `data.json` | All scenario results, plus site, tract and store data |
| `index.html` | The interactive results page (built, self-contained) |

## Reproducing

Python 3 with `pip install -r requirements.txt`. Download the raw data into `data/` (not committed):

- `stores.csv`: NYS Retail Food Stores, https://data.ny.gov/api/views/9a8c-vfzj/rows.csv?accessType=DOWNLOAD
- `gaz_tracts_36.txt`: https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2023_Gazetteer/2023_gaz_tracts_36.txt
- `acs_b19013.dat` and `acs_b11001.dat`: https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/data/5YRData/acsdt5y2023-b19013.dat (and the same URL ending in `-b11001.dat`)
- `tl_2023_36_tract.zip`: https://www2.census.gov/geo/tiger/TIGER2023/TRACT/tl_2023_36_tract.zip
- `cb_2023_36_tract_500k.zip`: https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_36_tract_500k.zip

Then run, from the repo folder:

```
python prep.py
python geo.py
python calibrate.py     # optional: params.json is already included; takes several minutes
python run.py
python build_page.py
```

`sites.json`, `geo.json` and `params.json` are committed, so you can skip straight to `run.py` without downloading anything.

## data.json layout

- `meta`: fitted parameters for each travel setting, assumptions, and the discount, capacity and travel settings.
- `sites`: for each site, its location and size, its tracts (households, median income, outline) and its stores (name, location, sq ft, distance).
- `runs`: 120 scenarios keyed `site|discount|capacity|travel`, for example `hunts_point|0.30|1|middle`. Capacity is a multiple of planned capacity (`0.5`, `1`, `2`) or `none` for no limit. Each run contains:
  - `tot`: headline numbers
  - `q`: results by income fifth
  - `series`: monthly rival prices by distance band
  - `dp` and `dq`: per-store price and sales changes, in the same order as `sites[...].stores`
  - `tcv` and `tpub`: per-tract benefit and city-store share, in the same order as `sites[...].tracts`

Changes are in percent; dollar figures are per month.

## Assumptions and limits

Assumptions are constants at the top of `model.py` and `calibrate.py`, each with a comment. To test sensitivity, change one and re-run `calibrate.py`, `run.py` and `build_page.py`.

Main limits:

- Travel times are approximations, with no street or transit network.
- Rivals respond only through ordinary price competition, not price matching on staples or chain-wide pricing.
- Rationing by congestion is pessimistic compared with per-customer limits or a lottery.
- Store sizes come from licensing records and contain some errors.

These are model results under stated assumptions, not forecasts.

## Sources

- NYS Department of Agriculture and Markets, Retail Food Stores (data.ny.gov)
- US Census Bureau: ACS 2023 5-year (B11001, B19013), 2023 Gazetteer, TIGER/Line and cartographic boundary files
- NYC Mayor's Office announcements of La Marqueta, The Peninsula and the 30% discount (2026)
- FTC, *Feeding America in a Time of Crisis* (2024)
- Basker & Noel (2009), *Journal of Economics & Management Strategy*; Arcidiacono, Ellickson, Mela & Singleton (2020), *AEJ: Applied*; Courtemanche & Carden (2012)
