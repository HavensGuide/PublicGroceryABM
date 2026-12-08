"""Door-to-door travel times from each census tract to each store, over real networks.

Walking: Census TIGER/Line 2023 street centerlines (Bronx, Manhattan, Queens), minus limited-access
highways (MTFCC S1100) and ramps (S1630), which pedestrians cannot use, so expressways become barriers
crossable only where streets pass over or under them.
Transit: MTA New York City Transit GTFS (subway, Bronx buses, Manhattan buses), weekday 10:00-14:00.
Each route-direction pattern is a chain of stops with median in-vehicle times; boarding costs half the
headway of that route-direction at that stop (capped) plus a boarding penalty; transfers happen by walking.
A shortest-path search over the combined walk + transit graph gives the faster of walking and transit,
including any transfers.

Inputs (../data): tl_2023_36{005,061,081}_roads.zip, gtfs/gtfs_{subway,bx,m}.zip, plus sites.json.
Output: travel.json
"""
import datetime as dt
import io, json, zipfile
import numpy as np
import pandas as pd
import shapefile
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree

D = 'data/'
WALK_KMH = 4.8
SNAP_DETOUR = 1.3            # straight-line leg from a tract point or store to the nearest street
BBOX = (40.745, 40.885, -74.000, -73.800)   # lat0, lat1, lon0, lon1 around both sites
EXCLUDE_MTFCC = {'S1100', 'S1630'}           # limited-access highways, ramps
WINDOW = (10 * 3600, 14 * 3600)              # weekday midday
WAIT_CAP_MIN = 20.0
BOARD_PENALTY_MIN = 2.0                      # boarding / fare / uncertainty
STATION_ACCESS_MIN = 2.0                     # street to subway platform, each way
LIMIT_MIN = 120.0
LAT0 = 40.81
KX, KY = 111.320 * np.cos(np.radians(LAT0)), 110.574   # km per degree


def xy(lat, lon):
    return np.c_[np.asarray(lon) * KX, np.asarray(lat) * KY]


def in_bbox(lat, lon):
    return (lat >= BBOX[0]) & (lat <= BBOX[1]) & (lon >= BBOX[2]) & (lon <= BBOX[3])


# ---------------------------------------------------------------- walking graph
def walk_graph():
    ids, rows, cols, w = {}, [], [], []
    def nid(p):
        k = (round(p[0], 6), round(p[1], 6))
        if k not in ids:
            ids[k] = len(ids)
        return ids[k]
    kept = dropped = 0
    for c in ('005', '061', '081'):
        r = shapefile.Reader(D + f'tl_2023_36{c}_roads.zip')
        for sr in r.iterShapeRecords():
            if sr.record['MTFCC'] in EXCLUDE_MTFCC:
                dropped += 1; continue
            pts = sr.shape.points
            a = np.array(pts)
            if not in_bbox(a[:, 1], a[:, 0]).any():
                continue
            kept += 1
            for p, q in zip(pts[:-1], pts[1:]):
                i, j = nid(p), nid(q)
                if i == j: continue
                d = np.hypot((p[0] - q[0]) * KX, (p[1] - q[1]) * KY)
                rows += [i, j]; cols += [j, i]; w += [d / WALK_KMH * 60] * 2
    coords = np.array(list(ids.keys()))           # lon, lat
    n = len(coords)
    G = coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()
    nc, lab = connected_components(G, directed=False)
    big = np.bincount(lab).argmax()
    print(f'walk graph: {n:,} nodes, {len(w)//2:,} edges from {kept:,} street features '
          f'({dropped:,} highway/ramp features excluded); largest component {np.mean(lab == big):.1%}')
    return coords, rows, cols, w, lab == big


# ---------------------------------------------------------------- transit
def read_feed(name):
    z = zipfile.ZipFile(D + f'gtfs/gtfs_{name}.zip')
    rd = lambda f, **k: pd.read_csv(z.open(f), dtype=str, **k)
    return {f[:-4]: rd(f) for f in ('stops.txt', 'trips.txt', 'calendar.txt', 'routes.txt')} | \
           {'calendar_dates': rd('calendar_dates.txt') if 'calendar_dates.txt' in z.namelist() else None,
            'stop_times': rd('stop_times.txt', usecols=['trip_id', 'stop_id', 'stop_sequence',
                                                        'arrival_time', 'departure_time'])}


def services_on(feed, day):
    ymd, wd = day.strftime('%Y%m%d'), day.strftime('%A').lower()
    c = feed['calendar']
    on = set(c[(c[wd] == '1') & (c.start_date <= ymd) & (c.end_date >= ymd)].service_id)
    cd = feed['calendar_dates']
    if cd is not None:
        cd = cd[cd.date == ymd]
        on |= set(cd[cd.exception_type == '1'].service_id)
        on -= set(cd[cd.exception_type == '2'].service_id)
    return on


def pick_day(feeds):
    """First non-holiday Wednesday on which every feed runs weekday service."""
    start = max(pd.to_datetime(f['calendar'].start_date.min()) for f in feeds.values()).date()
    end = min(pd.to_datetime(f['calendar'].end_date.max()) for f in feeds.values()).date()
    today = dt.date.today()
    day = max(start, today)
    while day <= end:
        if day.weekday() == 2 and all(len(services_on(f, day)) > 0 for f in feeds.values()):
            return day
        day += dt.timedelta(days=1)
    raise RuntimeError('no common weekday')


def secs(s):
    h, m, x = s.str.split(':', expand=True).astype(int).T.values
    return h * 3600 + m * 60 + x


def transit_patterns():
    feeds = {k: read_feed(k) for k in ('subway', 'bx', 'm')}
    day = pick_day(feeds)
    stops_all, pats = [], []
    for k, f in feeds.items():
        pref = 'S:' if k == 'subway' else 'B:'
        trips = f['trips'][f['trips'].service_id.isin(services_on(f, day))]
        st = f['stop_times'][f['stop_times'].trip_id.isin(set(trips.trip_id))].copy()
        st['t'] = secs(st.departure_time.fillna(st.arrival_time))
        st['seq'] = st.stop_sequence.astype(int)
        st = st.sort_values(['trip_id', 'seq'])
        st['stop'] = pref + st.stop_id
        st = st.merge(trips[['trip_id', 'route_id', 'direction_id']], on='trip_id')
        # trips that run during the window
        span = st.groupby('trip_id').t.agg(['min', 'max'])
        active = span[(span['max'] >= WINDOW[0]) & (span['min'] <= WINDOW[1])].index
        st = st[st.trip_id.isin(active)]
        # stop events in the window, per route-direction and stop -> headway
        ev = st[(st.t >= WINDOW[0]) & (st.t < WINDOW[1])]
        freq = ev.groupby(['route_id', 'direction_id', 'stop']).size()
        head = (WINDOW[1] - WINDOW[0]) / 60 / freq
        # patterns
        seqs = st.groupby('trip_id').stop.apply(tuple)
        meta = st.groupby('trip_id')[['route_id', 'direction_id']].first()
        meta['seq'] = seqs
        for (route, dirn, seq), g in meta.groupby(['route_id', 'direction_id', 'seq']):
            sub = st[st.trip_id.isin(g.index)]
            tt = sub.groupby('trip_id').t.apply(lambda x: np.diff(x.values))
            dts = np.median(np.vstack(tt.values), axis=0) / 60
            hw = [float(head.get((route, dirn, s), np.inf)) for s in seq]
            pats.append(dict(mode=k, route=route, stops=list(seq), dt=np.maximum(dts, 0.2).tolist(), hw=hw))
        s = f['stops'][['stop_id', 'stop_lat', 'stop_lon']].copy()
        s['stop'] = pref + s.stop_id
        stops_all.append(s)
    stops = pd.concat(stops_all).drop_duplicates('stop').set_index('stop')
    stops[['stop_lat', 'stop_lon']] = stops[['stop_lat', 'stop_lon']].astype(float)
    print(f'transit: service day {day}, {len(pats):,} route patterns '
          f'({sum(p["mode"] == "subway" for p in pats)} subway)')
    return stops, pats, day


# ---------------------------------------------------------------- combined graph
def build():
    coords, rows, cols, w, main = walk_graph()
    keep = np.where(main)[0]
    tree = cKDTree(xy(coords[keep, 1], coords[keep, 0]))
    n_walk = len(coords)
    def snap(lat, lon):
        d, i = tree.query(xy(lat, lon))
        return keep[i], d * SNAP_DETOUR / WALK_KMH * 60

    stops, pats, day = transit_patterns()
    stops = stops[in_bbox(stops.stop_lat.values, stops.stop_lon.values)]
    used = sorted({s for p in pats for s in p['stops'] if s in stops.index})
    sidx = {s: n_walk + i for i, s in enumerate(used)}
    node, acc = snap(stops.loc[used, 'stop_lat'].values, stops.loc[used, 'stop_lon'].values)
    R, C, W = list(rows), list(cols), list(w)
    for s, nd, a in zip(used, node, acc):
        extra = STATION_ACCESS_MIN if s.startswith('S:') else 0.0
        R += [nd, sidx[s]]; C += [sidx[s], nd]; W += [a + extra, a + extra]
    nxt = n_walk + len(used)
    n_ride = 0
    for p in pats:
        seq = p['stops']
        # split into runs of consecutive in-bbox stops
        for i in range(len(seq)):
            s = seq[i]
            if s not in sidx: continue
            hw = p['hw'][i]
            ride = nxt; nxt += 1
            if np.isfinite(hw):                      # can board here (it runs in the window)
                R.append(sidx[s]); C.append(ride); W.append(min(hw / 2, WAIT_CAP_MIN) + BOARD_PENALTY_MIN)
            R.append(ride); C.append(sidx[s]); W.append(1e-3)   # alight
            if i > 0 and seq[i - 1] in sidx:
                R.append(ride - 1); C.append(ride); W.append(p['dt'][i - 1])
            n_ride += 1
    n = nxt
    G = coo_matrix((W, (R, C)), shape=(n, n)).tocsr()
    Gw = coo_matrix((w, (rows, cols)), shape=(n_walk, n_walk)).tocsr()
    print(f'combined graph: {n:,} nodes ({len(used):,} stops, {n_ride:,} ride nodes)')
    return G, Gw, snap, day, stops.loc[used], node


def main():
    S = json.load(open('sites.json'))
    G, Gw, snap, day, stops, stop_nodes = build()
    out = dict(meta=dict(service_day=str(day), window='10:00-14:00', walk_kmh=WALK_KMH,
                         wait_cap_min=WAIT_CAP_MIN, board_penalty_min=BOARD_PENALTY_MIN,
                         station_access_min=STATION_ACCESS_MIN, excluded=sorted(EXCLUDE_MTFCC)))
    for k, sd in S.items():
        tlat = np.array([t['lat'] for t in sd['tracts']]); tlon = np.array([t['lon'] for t in sd['tracts']])
        dlat = np.array([s['lat'] for s in sd['stores']] + [sd['site']['lat']])
        dlon = np.array([s['lon'] for s in sd['stores']] + [sd['site']['lon']])
        on, oa = snap(tlat, tlon); dn, da = snap(dlat, dlon)
        uo, inv = np.unique(on, return_inverse=True)
        best = dijkstra(G, directed=True, indices=uo, limit=LIMIT_MIN)[inv][:, dn]
        walk = dijkstra(Gw, directed=False, indices=uo, limit=LIMIT_MIN)[inv][:, dn]
        best = np.minimum(np.where(np.isfinite(best), best, LIMIT_MIN) + oa[:, None] + da[None, :], LIMIT_MIN)
        walk = np.minimum(np.where(np.isfinite(walk), walk, LIMIT_MIN) + oa[:, None] + da[None, :], LIMIT_MIN)
        best = np.minimum(best, walk)
        out[k] = dict(best=np.round(best, 2).tolist(), walk=np.round(walk, 2).tolist())
        pub_b, pub_w = best[:, -1], walk[:, -1]
        print(f'{k}: to city store, walk median {np.median(pub_w):.1f} min, best median {np.median(pub_b):.1f} min; '
              f'transit faster for {np.mean(best < walk - 0.01):.0%} of tract-store pairs')
    json.dump(out, open('travel.json', 'w'), separators=(',', ':'))


if __name__ == '__main__':
    main()
