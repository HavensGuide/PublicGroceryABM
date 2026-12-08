"""Public grocery network experiment: what happens to private prices as the number of public stores grows?

Starting from the announced site, extra public stores (20,000 sq ft each, the Peninsula's size and
capacity) are placed one at a time at the tract centre that most reduces households' travel time to
their nearest public store (greedy p-median), using the street + transit travel times of network.py.
Every public store prices the core basket a fixed % below the local typical price, each month, and is
rationed by its own congestion cost when full. Private stores best-respond monthly as in model.py.

Usage: python scale.py [base|legacy]. Output: scale.json (base) or scale_legacy.json.
"""
import json
import numpy as np
from scipy.sparse.csgraph import dijkstra
import model as M
from model import Market, baseline
import network as N

SITES = json.load(open('sites.json'))
TT = json.load(open('travel.json'))
import sys
VERSION = sys.argv[1] if len(sys.argv) > 1 else 'base'          # 'base' or 'legacy'
PARAMS = json.load(open('params.json'))[VERSION]['middle']
OUT = 'scale.json' if VERSION == 'base' else f'scale_{VERSION}.json'
K_LIST = [1, 2, 3, 4, 6, 8]
DISCOUNTS = [0.0, 0.10, 0.20, 0.30]
PUB_SQFT = 20000


def tract_to_points(G, Gw, snap, sd, lats, lons):
    tlat = np.array([t['lat'] for t in sd['tracts']]); tlon = np.array([t['lon'] for t in sd['tracts']])
    on, oa = snap(tlat, tlon); dn, da = snap(np.asarray(lats), np.asarray(lons))
    uo, inv = np.unique(on, return_inverse=True)
    b = dijkstra(G, directed=True, indices=uo, limit=N.LIMIT_MIN)[inv][:, dn]
    w = dijkstra(Gw, directed=False, indices=uo, limit=N.LIMIT_MIN)[inv][:, dn]
    f = lambda x: np.minimum(np.where(np.isfinite(x), x, N.LIMIT_MIN) + oa[:, None] + da[None, :], N.LIMIT_MIN)
    return np.minimum(f(b), f(w))


def place(sd, cand_tt, first_tt, kmax):
    """Greedy p-median: tract-centre candidates, first store fixed at the announced site."""
    hh = np.array([t['hh'] for t in sd['tracts']], float)
    best = first_tt.copy(); chosen = []
    for _ in range(kmax - 1):
        gain = [(hh * np.minimum(best, cand_tt[:, c])).sum() for c in range(cand_tt.shape[1])]
        c = int(np.argmin(gain)); chosen.append(c); best = np.minimum(best, cand_tt[:, c])
    return chosen


class NetMarket(Market):
    """Market with several public stores at the end of the store list."""
    def __init__(self, sd, params, extra_tt, extra_d):
        super().__init__(sd, params)
        k = extra_tt.shape[1]
        self.P = 1 + k                                        # number of public stores
        self.tmin = np.hstack([self.tmin, np.repeat(extra_tt, 5, axis=0)])
        self.sqft = np.r_[self.sqft[:self.J], [PUB_SQFT] * self.P]
        self.store_d = np.r_[self.store_d, extra_d]
        self.cost = 1.0 + M.SIZE_COST_K * np.maximum(0, np.log(20000 / self.sqft))
        self.cap_each = PUB_SQFT * self.sales_sqft / 12 / M.BASKET_DOLLARS


def run(mkt, discount):
    J, P = mkt.J, mkt.P
    n = J + P
    open0 = np.r_[np.ones(J, bool), np.zeros(P, bool)]
    p0 = mkt.equilibrium(open0)
    s0, _, ls0 = mkt.shares(p0, open0)
    q0 = (mkt.w[:, None] * s0).sum(0)
    scale = M.BASKET_DOLLARS / float(np.average(p0[:J], weights=q0[:J]))
    open1 = np.ones(n, bool)
    prices, q, lam = p0.copy(), q0.copy(), np.zeros(n)
    pub = np.arange(J, n)
    for month in range(M.MONTHS):
        prices[pub] = (1 - discount) * mkt.typical_price(prices, q)
        for _ in range(4):                                   # per-store congestion, a few passes
            for j in pub:
                def qj(l):
                    e = -lam.copy(); e[j] = -l
                    return float((mkt.w * mkt.shares(prices, open1, e)[0][:, j]).sum())
                if qj(0.0) > mkt.cap_each:
                    lo, hi = 0.0, 1.0
                    while qj(hi) > mkt.cap_each: hi *= 2
                    for _ in range(30):
                        mid = (lo + hi) / 2
                        lo, hi = (mid, hi) if qj(mid) > mkt.cap_each else (lo, mid)
                    lam[j] = hi
                else:
                    lam[j] = 0.0
        br, q, s = mkt.best_response(prices, open1, -lam)
        prices[:J] += M.ADJUST * (br[:J] - prices[:J])
    s1, a1, ls1 = mkt.shares(prices, open1, -lam)
    q1 = (mkt.w[:, None] * s1).sum(0)
    a = a1[:, 0]
    cv = (ls1 - ls0) / a * scale
    _, _, lsp = mkt.shares(prices, open0)
    spill = (lsp - ls0) / a * scale
    dp = (prices[:J] / p0[:J] - 1) * 100
    dq = (q1[:J] / q0[:J] - 1) * 100
    subsidy = float(sum(q1[j] * max(0.0, mkt.cost[j] - prices[j]) * scale for j in pub))
    rent = P * PUB_SQFT * M.RENT_TAX_PER_SQFT_YR / 12
    w = mkt.w
    return dict(
        pub_share=round(100 * q1[pub].sum() / w.sum(), 1),               # % of all core-basket spending
        pub_share_stores=round(100 * q1[pub].sum() / q1.sum(), 1),       # % of spending at stores
        rival_all=round(float(np.average(dp, weights=q0[:J])), 2),
        rival_near=round(float(np.average(dp[mkt.store_d[:J] <= 1.0], weights=q0[:J][mkt.store_d[:J] <= 1.0])), 2),
        cut=int((dp < -0.05).sum()), raised=int((dp > 0.05).sum()),
        at_risk=int((dq <= -15).sum()), rivals=int(J),
        cv=round(float(np.average(cv, weights=w)), 2), spill=round(float(np.average(spill, weights=w)), 2),
        cost=round(subsidy + rent), ratio=round(float((w * cv).sum()) / (subsidy + rent), 2),
        full=int(sum(lam[j] > 0 for j in pub)), queue=round(float(np.mean(lam[pub]) / PARAMS['alpha'] * scale), 1))


if __name__ == '__main__':
    G, Gw, snap, *_ = N.build()
    params = {k: PARAMS[k] for k in ('alpha', 'beta', 'rho', 'delta0', 'theta', 'gamma', 'phi')}
    params['spec'] = 'empirical' if PARAMS['spec'] == 'calibrated' else 'legacy'
    out = {}
    for key, sd in SITES.items():
        cl = [t['lat'] for t in sd['tracts']]; cn = [t['lon'] for t in sd['tracts']]
        cand = tract_to_points(G, Gw, snap, sd, cl, cn)
        first = np.asarray(TT[key]['best'])[:, -1]
        chosen = place(sd, cand, first, max(K_LIST))
        out[key] = dict(locations=[dict(lat=cl[c], lon=cn[c]) for c in chosen], runs={})
        base = dict(sd, tmin=TT[key]['best'])
        for k in K_LIST:
            idx = chosen[:k - 1]
            ex_tt = cand[:, idx] if idx else np.zeros((len(sd['tracts']), 0))
            ex_d = [float(M.hav(sd['site']['lat'], sd['site']['lon'], cl[c], cn[c])) for c in idx]
            mkt = NetMarket(base, params, ex_tt, np.array(ex_d))
            for d in DISCOUNTS:
                r = run(mkt, d)
                out[key]['runs'][f'{k}|{d:.2f}'] = r
                print(key, k, d, r)
    json.dump(out, open(OUT, 'w'), indent=1)
