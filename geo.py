"""Shoreline-clipped tract polygons (Census cartographic boundary file) for the map:
study tracts plus context tracts within 3.5 km of each site, in the Bronx, Manhattan and Queens."""
import json, numpy as np, shapefile
from model import hav
S = json.load(open('sites.json'))
r = shapefile.Reader('data/cb_2023_36_tract_500k.zip')
shapes = []
for sr in r.iterShapeRecords():
    rec = sr.record.as_dict()
    if rec['COUNTYFP'] not in ('005', '061', '081') or rec['ALAND'] == 0:
        continue
    pts, parts = sr.shape.points, list(sr.shape.parts) + [len(sr.shape.points)]
    rings = []
    for a, b in zip(parts[:-1], parts[1:]):
        ring = pts[a:b]
        if len(ring) < 4: continue
        step = max(1, len(ring) // 40)
        ring = ring[::step] + [ring[-1]]
        rings.append([[round(x, 5), round(y, 5)] for x, y in ring])
    xs = np.array([p[0] for rg in rings for p in rg]); ys = np.array([p[1] for rg in rings for p in rg])
    shapes.append((rec['GEOID'], rings, float(ys.mean()), float(xs.mean())))
out = {}
for k, sd in S.items():
    lat, lon = sd['site']['lat'], sd['site']['lon']
    study = {t['id'] for t in sd['tracts']}
    poly, ctx = {}, []
    for gid, rings, cy, cx in shapes:
        if gid in study: poly[gid] = rings
        elif hav(lat, lon, cy, cx) <= 3.6: ctx.append(rings)
    out[k] = dict(poly=poly, ctx=ctx)
    print(k, len(poly), 'study polys of', len(study), '| context', len(ctx))
json.dump(out, open('geo.json', 'w'), separators=(',', ':'))
