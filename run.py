"""Run the scenario grid and write data.json for the interactive page."""
import json, math
import numpy as np
import model as M
from model import Market, simulate, baseline

SITES = json.load(open('sites.json'))
PARAMS = json.load(open('params.json'))
GEO = json.load(open('geo.json'))     # shoreline-clipped polygons (geo.py)
TT = json.load(open('travel.json'))   # street + transit travel times (network.py)
MODES = ['network', 'straight', 'legacy']    # base model on street+transit times; base on straight-line; stronger sorting
PKEY = dict(network='base', straight='straight', legacy='legacy')
DISCOUNTS = [0.0, 0.10, 0.20, 0.30, 0.40]
CAPS = {'0.5': 0.5, '1': 1.0, '2': 2.0, 'none': math.inf}
TRAVEL = ['low', 'middle', 'high']
r1 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 1)


def wq(values, weights, q):
    o = np.argsort(values); c = np.cumsum(weights[o]) / weights.sum()
    return values[o][np.searchsorted(c, q)]


out = dict(meta=dict(
    params=PARAMS, discounts=DISCOUNTS, caps=list(CAPS), travel=TRAVEL, modes=MODES, network=TT['meta'],
    assumptions=dict(basket_dollars=M.BASKET_DOLLARS, sales_per_sqft_yr=M.SALES_PER_SQFT_YR,
                     rent_tax_per_sqft_yr=M.RENT_TAX_PER_SQFT_YR,
                     income_sigma=M.INCOME_SIGMA, p_out=M.P_OUT, eta=M.ETA, months=M.MONTHS, adjust=M.ADJUST,
                     walk_kmh=M.WALK_KMH, detour=M.DETOUR, transit_access_min=M.TRANSIT_ACCESS_MIN,
                     transit_kmh=M.TRANSIT_KMH, local_ref_km=M.LOCAL_REF_KM, size_cost_k=M.SIZE_COST_K)),
    sites={}, runs={})
out['meta']['robust'] = __import__('robust_summary').summary()

for skey, sd in SITES.items():
    out['sites'][skey] = dict(
        site=sd['site'],
        ctx=GEO[skey]['ctx'],
        tracts=[dict(id=t['id'], hh=t['hh'], income=round(t['income']), d=t['d'], poly=GEO[skey]['poly'][t['id']])
                for t in sd['tracts']],
        stores=[dict(n=s['name'], lat=round(s['lat'], 5), lon=round(s['lon'], 5), sqft=int(s['sqft']), d=s['d'])
                for s in sd['stores']])
    # minutes from each tract to the city store, by method
    straight_mkt = Market(sd, dict(alpha=1, beta=1, rho=1, delta0=0, theta=0))
    out['sites'][skey]['tt'] = dict(
        best=[round(x[-1], 1) for x in TT[skey]['best']],
        walk=[round(x[-1], 1) for x in TT[skey]['walk']],
        straight=[round(float(x), 1) for x in straight_mkt.tmin[::5, -1]])
    for mode, tv in [(m, t) for m in MODES for t in TRAVEL]:
        P = PARAMS[PKEY[mode]][tv]
        sdm = dict(sd, tmin=TT[skey]['best'] if mode != 'straight' else None)
        mkt = Market(sdm, dict(alpha=P['alpha'], beta=P['beta'], rho=P['rho'], delta0=P['delta0'], theta=P['theta'],
                               spec='empirical' if P['spec'] == 'calibrated' else 'legacy', gamma=P['gamma'], phi=P['phi']))
        J = mkt.J
        cuts = [wq(mkt.income, mkt.w, q) for q in (0.2, 0.4, 0.6, 0.8)]
        quint = np.searchsorted(cuts, mkt.income)
        ntr = len(sd['tracts'])
        for disc in DISCOUNTS:
            for ck, cm in CAPS.items():
                r = simulate(mkt, disc, cm)
                w = mkt.w
                dp = (r['p1'][:J] / r['p0'][:J] - 1) * 100
                dq = (r['q1'][:J] / r['q0'][:J] - 1) * 100
                tract_cv = np.bincount(mkt.agent_tract, weights=w * r['cv_total'], minlength=ntr) / \
                           np.bincount(mkt.agent_tract, weights=w, minlength=ntr)
                tract_pub = np.bincount(mkt.agent_tract, weights=w * r['pub_share_agent'], minlength=ntr) / \
                            np.bincount(mkt.agent_tract, weights=w, minlength=ntr)
                qs = []
                for k in range(5):
                    m = quint == k
                    qs.append(dict(direct=r1(np.average(r['cv_direct'][m], weights=w[m])),
                                   spill=r1(np.average(r['cv_spill'][m], weights=w[m])),
                                   pub=r1(100 * np.average(r['pub_share_agent'][m], weights=w[m]))))
                near = mkt.store_d[:J] <= 1.0
                last = r['series'][-1]
                a_ref = P['alpha']
                tot = dict(
                    households=int(w.sum()),
                    cv_avg=r1(np.average(r['cv_total'], weights=w)),
                    cv_spill_avg=r1(np.average(r['cv_spill'], weights=w)),
                    savings_month=round(float((w * r['cv_total']).sum())),
                    spill_month=round(float((w * r['cv_spill']).sum())),
                    subsidy_month=round(last['subsidy']),
                    rent_waived_month=round(sd['site']['sqft'] * M.RENT_TAX_PER_SQFT_YR / 12),
                    baskets=round(float(r['q1'][J])),
                    capacity=None if not np.isfinite(r['cap']) else round(float(r['cap'])),
                    util=r1(100 * last['util']) if last['util'] is not None else None,
                    queue_dollars=r1(r['queue'] / a_ref * r['scale']),
                    rival_near=r1(np.average(dp[near], weights=r['q0'][:J][near])) if near.any() else None,
                    rival_all=r1(np.average(dp, weights=r['q0'][:J])),
                    at_risk=int((dq <= -15).sum()),
                    pub_price_dollars=round(float(r['p1'][J] * r['scale']), 2))
                key = f"{skey}|{disc:.2f}|{ck}|{tv}|{mode}"
                out['runs'][key] = dict(
                    tot=tot, q=qs,
                    series=[dict(b=[r1(s['bands'][b]) for b in ('0-0.5', '0.5-1', '1-2', '2-3')],
                                 u=r1(100 * s['util']) if s['util'] is not None else None,
                                 sub=round(s['subsidy'])) for s in r['series']],
                    dp=[r1(x) for x in dp], dq=[r1(x) for x in dq],
                    tcv=[r1(x) for x in tract_cv], tpub=[r1(100 * x) for x in tract_pub])
        print(skey, mode, tv, 'done')

json.dump(out, open('data.json', 'w'), separators=(',', ':'))
import os; print(os.path.getsize('data.json') / 1e6, 'MB')
