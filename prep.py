"""Build the study-area datasets for the two announced municipal grocery sites.

Inputs (in ../data):
  stores.csv            NYS Dept. of Agriculture & Markets, Retail Food Stores (data.ny.gov 9a8c-vfzj)
  gaz_tracts_36.txt     Census 2023 Gazetteer, tract internal points
  acs_b19013.dat        ACS 2023 5-year, median household income (B19013)
  acs_b11001.dat        ACS 2023 5-year, households (B11001)
  tl_2023_36_tract.zip  TIGER/Line 2023 tract boundaries
Output: sites.json
"""
import json, math, re
import numpy as np, pandas as pd, shapefile

D = 'data/'
SITES = {
    'hunts_point': dict(name='The Peninsula, Hunts Point', lat=40.8157, lon=-73.8870, sqft=20000,
                        note='Former Spofford Juvenile Center site; 20,000 sq ft; opening 2027'),
    'east_harlem': dict(name='La Marqueta, East Harlem', lat=40.7970, lon=-73.9440, sqft=9000,
                        note='Under the Park Ave viaduct, 111th-116th St; 9,000 sq ft; opening by 2029'),
}
HH_RADIUS_KM, STORE_RADIUS_KM = 2.0, 3.0
MIN_STORE_SQFT, MAX_STORE_SQFT = 2000, 80000
EXCLUDE = re.compile(r'CVS|DUANE READE|WALGREEN|RITE AID|DOLLAR|7-ELEVEN|PHARM|DRUG|GNC|WINE|LIQUOR|'
                     r'VITAMIN|NUTRITION|CANDY|SMOKE|TOBACCO|PETCO|PET |GAS|MOBIL|SHELL|EXXON|BP |SUNOCO|'
                     r'STAPLES|BED BATH|TJ MAXX|MARSHALLS|BURLINGTON|HOME DEPOT|LOWE|CHURCH|THEATER|STADIUM|'
                     r'FRESH DIRECT|FRESHDIRECT|CONVIVE|MADISON SQUARE|YANKEE|HOSPITAL|UNIVERSITY|COLLEGE|SCHOOL|HUDSON NEWS|NEWS', re.I)

def hav(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))

# ---- tracts
g = pd.read_csv(D + 'gaz_tracts_36.txt', sep='\t', dtype={'GEOID': str})
g.columns = [c.strip() for c in g.columns]
g = g[g.GEOID.str[:5].isin(['36005', '36061'])]
inc = pd.read_csv(D + 'acs_b19013.dat', sep='|', dtype=str, usecols=['GEO_ID', 'B19013_E001'])
hh = pd.read_csv(D + 'acs_b11001.dat', sep='|', dtype=str, usecols=['GEO_ID', 'B11001_E001'])
for d in (inc, hh):
    d['GEOID'] = d.GEO_ID.str.replace('1400000US', '', regex=False)
t = g.merge(inc[['GEOID', 'B19013_E001']], on='GEOID').merge(hh[['GEOID', 'B11001_E001']], on='GEOID')
t['income'] = pd.to_numeric(t.B19013_E001, errors='coerce')
t.loc[t.income < 0, 'income'] = np.nan          # ACS suppression codes
t['households'] = pd.to_numeric(t.B11001_E001, errors='coerce').fillna(0)
t = t.rename(columns={'INTPTLAT': 'lat', 'INTPTLONG': 'lon'})

# ---- tract polygons (simplified for the map)
r = shapefile.Reader(D + 'tl_2023_36_tract.zip')
polys = {}
for sr in r.iterShapeRecords():
    rec = sr.record.as_dict()
    if rec['COUNTYFP'] not in ('005', '061'):
        continue
    pts, parts = sr.shape.points, list(sr.shape.parts) + [len(sr.shape.points)]
    rings = []
    for a, b in zip(parts[:-1], parts[1:]):
        ring = pts[a:b]
        step = max(1, len(ring) // 60)
        ring = ring[::step] + [ring[-1]]
        if len(ring) >= 4:
            rings.append([[round(x, 5), round(y, 5)] for x, y in ring])
    polys[rec['GEOID']] = rings

# ---- stores
s = pd.read_csv(D + 'stores.csv', dtype=str)
s = s[s.County.isin(['BRONX', 'NEW YORK']) & (s['Operation Type'] == 'Store')]
s = s[~s['Establishment Type'].str.contains('D|H|K', na=False)]      # warehouses, wholesalers, vehicles
s['sqft'] = pd.to_numeric(s['Square Footage'], errors='coerce')
s = s[(s.sqft >= MIN_STORE_SQFT) & (s.sqft <= MAX_STORE_SQFT)]
s['name'] = s['DBA Name'].fillna(s['Entity Name']).str.strip()
s = s[~s.name.str.contains(EXCLUDE)]
xy = s.Georeference.str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float)
s['lon'], s['lat'] = xy[0], xy[1]
s = s.dropna(subset=['lat'])
s = s.drop_duplicates(subset=['lat', 'lon', 'name'])

out = {}
for key, site in SITES.items():
    tt = t.assign(d=hav(site['lat'], site['lon'], t.lat.values, t.lon.values))
    tt = tt[(tt.d <= HH_RADIUS_KM) & (tt.households > 0)].copy()
    area_median = float(np.average(tt.income.dropna(), weights=tt.households[tt.income.notna()]))
    tt['imputed'] = tt.income.isna()
    tt['income'] = tt.income.fillna(area_median)
    ss = s.assign(d=hav(site['lat'], site['lon'], s.lat.values, s.lon.values))
    ss = ss[ss.d <= STORE_RADIUS_KM].copy()
    out[key] = dict(
        site=site,
        tracts=[dict(id=r.GEOID, lat=r.lat, lon=r.lon, hh=int(r.households), income=float(r.income),
                     imputed=bool(r.imputed), d=round(float(r.d), 3), poly=polys.get(r.GEOID, []))
                for r in tt.itertuples()],
        stores=[dict(id=r._2, name=r.name.title(), lat=r.lat, lon=r.lon, sqft=float(r.sqft),
                     d=round(float(r.d), 3)) for r in ss.itertuples()],
    )
    print(f"{key}: {len(tt)} tracts, {int(tt.households.sum()):,} households, "
          f"median income ${area_median:,.0f}, {tt.imputed.sum()} imputed; {len(ss)} stores "
          f"({(ss.sqft >= 7500).sum()} supermarkets >=7,500 sq ft)")

json.dump(out, open('sites.json', 'w'))
