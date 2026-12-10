"""Add each tract's SNAP share to sites.json.

Input (in data/): acs_b22003.dat, ACS 2023 5-year table B22003 (receipt of food stamps/SNAP in the past
12 months, households): B22003_E001 households, B22003_E002 households that received SNAP.
Source: https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/data/5YRData/acsdt5y2023-b22003.dat
Writes tract['snap'] (share of households, 0-1) into sites.json; tracts without data get the site's
household-weighted average.
"""
import json
import numpy as np
import pandas as pd

S = json.load(open('sites.json'))
d = pd.read_csv('data/acs_b22003.dat', sep='|', dtype=str, usecols=['GEO_ID', 'B22003_E001', 'B22003_E002'])
d = d[d.GEO_ID.str.startswith('1400000US36')]
d['GEOID'] = d.GEO_ID.str[-11:]
tot = pd.to_numeric(d.B22003_E001, errors='coerce'); rec = pd.to_numeric(d.B22003_E002, errors='coerce')
share = dict(zip(d.GEOID, np.where(tot > 0, rec / tot, np.nan)))

for key, sd in S.items():
    vals = [share.get(str(t['id'])) for t in sd['tracts']]
    hh = np.array([t['hh'] for t in sd['tracts']], float)
    ok = np.array([v is not None and np.isfinite(v) for v in vals])
    avg = float(np.average([v for v, k in zip(vals, ok) if k], weights=hh[ok]))
    for t, v, k in zip(sd['tracts'], vals, ok):
        t['snap'] = round(float(v), 4) if k else round(avg, 4)
    print(key, f'{ok.sum()}/{len(ok)} tracts matched; household-weighted SNAP share {avg:.1%}')

json.dump(S, open('sites.json', 'w'))
