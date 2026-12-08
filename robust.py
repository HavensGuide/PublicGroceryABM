"""Robustness and sensitivity analysis.

Each variant changes one or more assumptions, is recalibrated to the margin and outside-share targets,
and is then re-run to recompute the brief's headline findings. Two preference specifications:

  legacy     price sensitivity ~ income^-0.5 (assumed), travel aversion fitted to a trip-length target,
             the same for every household
  empirical  price sensitivity from the marginal utility of income (elasticity gamma, Layard et al. 2008),
             travel cost from the value of time (vot_share x hourly income, USDOT guidance) x trips/month;
             no trip-length target: average trip length is an output

Usage:  python robust.py oat      one-at-a-time variants  -> robust_oat.json
        python robust.py mc N     N joint random draws    -> robust_mc.json
"""
import json, math, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
import model as M
from model import Market, simulate, baseline, walmart_check, beta_from_vot

SITES = json.load(open('sites.json'))
TT = json.load(open('travel.json'))
DISCOUNTS = [0.0, 0.10, 0.20, 0.30, 0.40]

BASE = dict(spec='calibrated', gamma=0.0, phi=1.0, vot_share=M.VOT_SHARE, trips=M.TRIPS_PER_MONTH,
            rho=0.6, theta=0.5, sigma=M.INCOME_SIGMA, sales_sqft=M.SALES_PER_SQFT_YR,
            margin=0.15, outside=0.35, y_floor=M.Y_FLOOR, travel_target=9.0)

# one-at-a-time ranges: (low, high), plus extra stress values for gamma
OAT = dict(
    gamma=[0.25, 0.5, 1.26],                 # income gradient of price sensitivity: 1.26 = Layard et al.
    phi=[0.5, 0.0],                          # value of time ~ income^phi; phi = 0 with gamma = 0: no sorting
    travel_target=[5.0, 15.0],               # average one-way trip to the chosen store (minutes)
    rho=[0.4, 0.8],
    theta=[0.25, 1.0],
    sigma=[0.6, 1.0],
    sales_sqft=[500, 1000],
    margin=[0.10, 0.20],
    outside=[0.25, 0.45],
)
MC_RANGES = dict(gamma=(0.0, 0.75), phi=(0.5, 1.0), travel_target=(5.0, 15.0), rho=(0.4, 0.8), theta=(0.25, 1.0),
                 sigma=(0.6, 1.0), sales_sqft=(500, 1000), margin=(0.10, 0.20), outside=(0.25, 0.45))


def site_data(key, travel='network'):
    return dict(SITES[key], tmin=TT[key]['best'] if travel == 'network' else None)


def mparams(v, alpha, beta, delta0):
    return dict(alpha=alpha, beta=beta, delta0=delta0, rho=v['rho'], theta=v['theta'],
                spec='empirical' if v['spec'] in ('empirical', 'calibrated') else 'legacy', phi=v.get('phi', 1.0),
                gamma=v['gamma'], sigma=v['sigma'], sales_sqft=v['sales_sqft'], y_floor=v['y_floor'])


def solve_beta(v, alpha, delta0, beta=None):
    """Empirical spec: beta follows from alpha and the value of time, at the baseline average price."""
    if v['spec'] != 'empirical':
        return beta
    pbar = 1.2
    for _ in range(3):
        b = beta_from_vot(alpha, pbar, v['vot_share'], v['trips'])
        num = den = 0.0
        for key in SITES:
            mkt = Market(site_data(key, v.get('travel', 'network')), mparams(v, alpha, b, delta0))
            _, p0, _, q0, _ = baseline(mkt)
            num += (p0[:mkt.J] * q0[:mkt.J]).sum(); den += q0[:mkt.J].sum()
        new = num / den
        if abs(new - pbar) < 1e-4:
            break
        pbar = new
    return beta_from_vot(alpha, pbar, v['vot_share'], v['trips'])


def moments(v, alpha, beta, delta0, walmart=False):
    mn = md = on = od = tn = td = 0.0
    wm = []
    for key in SITES:
        mkt = Market(site_data(key, v.get('travel', 'network')), mparams(v, alpha, beta, delta0))
        _, p0, s0, q0, _ = baseline(mkt)
        J = mkt.J
        big = mkt.sqft[:J] >= 7500
        mg = (p0[:J] - mkt.cost[:J]) / p0[:J]
        mn += (mg[big] * q0[:J][big]).sum(); md += q0[:J][big].sum()
        on += mkt.w.sum() - q0[:J].sum(); od += mkt.w.sum()
        ws = mkt.w[:, None] * s0[:, :J]
        tn += (ws * mkt.tmin[:, :J]).sum(); td += ws.sum()
        if walmart:
            wm.append(walmart_check(mkt))
    out = dict(margin=mn / md, outside=on / od, travel=tn / td)
    if walmart:
        out['walmart'] = float(np.mean(wm))
    return out


def calibrate(v):
    if v['spec'] == 'calibrated':
        # empirical shape: price sensitivity ~ income^-gamma, money value of travel time ~ income^phi
        # (phi = 1: value of time a fixed share of hourly income, USDOT); fitted: alpha, beta level and
        # delta0 to margin, outside share and average trip length
        def resid(x):
            m = moments(v, *x)
            return [(m['margin'] - v['margin']) / 0.005, (m['outside'] - v['outside']) / 0.005,
                    (m['travel'] - v['travel_target']) / 0.1]
        r = least_squares(resid, x0=[3.5, 0.2, 0.0], bounds=([0.2, 0.0, -40], [80, 5, 20]), diff_step=1e-3)
        a, b, d0 = r.x
        m = moments(v, a, b, d0, walmart=True)
        m['slope'] = price_income_slope(v, a, b, d0)
        return dict(alpha=float(a), beta=float(b), delta0=float(d0), achieved=m)
    if v['spec'] == 'empirical':
        def resid(x):
            a, d0 = x
            m = moments(v, a, solve_beta(v, a, d0), d0)
            return [(m['margin'] - v['margin']) / 0.005, (m['outside'] - v['outside']) / 0.005]
        r = least_squares(resid, x0=[3.5, 0.0], bounds=([0.2, -40], [80, 20]), diff_step=1e-3)
        a, d0 = r.x; b = solve_beta(v, a, d0)
    else:
        def resid(x):
            m = moments(v, *x)
            return [(m['margin'] - v['margin']) / 0.005, (m['outside'] - v['outside']) / 0.005,
                    (m['travel'] - v['travel_target']) / 0.1]
        r = least_squares(resid, x0=[3.5, 0.15, 0.0], bounds=([0.2, 0.0, -40], [80, 5, 20]), diff_step=1e-3)
        a, b, d0 = r.x
    m = moments(v, a, b, d0, walmart=True)
    m['slope'] = price_income_slope(v, a, b, d0)
    return dict(alpha=float(a), beta=float(b), delta0=float(d0), achieved=m)


def wq(values, weights, q):
    o = np.argsort(values); c = np.cumsum(weights[o]) / weights.sum()
    return values[o][np.searchsorted(c, q)]


def zero_cross(xs, ys):
    for i in range(1, len(xs)):
        if ys[i - 1] < 0 <= ys[i]:
            return xs[i - 1] + (xs[i] - xs[i - 1]) * (-ys[i - 1]) / (ys[i] - ys[i - 1])
    return None if ys[0] < 0 else 0.0


def site_metrics(v, cal, key):
    mkt = Market(site_data(key, v.get('travel', 'network')), mparams(v, cal['alpha'], cal['beta'], cal['delta0']))
    J, w = mkt.J, mkt.w
    cuts = [wq(mkt.income, w, q) for q in (0.2, 0.4, 0.6, 0.8)]
    low = np.searchsorted(cuts, mkt.income) == 0
    near = mkt.store_d[:J] <= 1.0
    rows = []
    for d in DISCOUNTS:
        r = simulate(mkt, d, 1.0)
        dp = (r['p1'][:J] / r['p0'][:J] - 1) * 100
        rent = mkt.site['sqft'] * M.RENT_TAX_PER_SQFT_YR / 12
        cost = r['series'][-1]['subsidy'] + rent
        rows.append(dict(d=d, rival_near=float(np.average(dp[near], weights=r['q0'][:J][near])),
                         rival_all=float(np.average(dp, weights=r['q0'][:J])),
                         cv=float(np.average(r['cv_total'], weights=w)),
                         cv_low=float(np.average(r['cv_total'][low], weights=w[low])),
                         ratio=float((w * r['cv_total']).sum() / cost), served=float(r['q1'][J]),
                         util=float(r['q1'][J] / r['cap'])))
    unc = simulate(mkt, 0.30, math.inf)
    xs = [r['d'] * 100 for r in rows]
    return dict(rows=rows, demand_ratio_30=float(unc['q1'][J] / mkt.cap_base),
                crossover=zero_cross(xs, [r['rival_near'] for r in rows]),
                best_discount=float(xs[int(np.argmax([r['ratio'] for r in rows]))]))


NET = None


def network_metrics(v, cal):
    """Hunts Point, 8 public stores at 0/10/30% (locations from scale.py's greedy placement)."""
    import scale as S
    key = 'hunts_point'
    sd = site_data(key, v.get('travel', 'network'))
    ex_tt, ex_d = NET
    p = mparams(v, cal['alpha'], cal['beta'], cal['delta0'])
    mkt = S.NetMarket(sd, p, ex_tt, ex_d)
    S.PARAMS = dict(alpha=cal['alpha'])
    return {f'{d:.2f}': S.run(mkt, d)['rival_all'] for d in (0.0, 0.10, 0.30)}


def init_net():
    global NET
    z = np.load('net_hp8.npz')
    NET = (z['tt'], z['d'])


def evaluate(job):
    name, v, with_net = job
    t = time.time()
    try:
        cal = calibrate(v)
        res = dict(name=name, v=v, cal=cal, sites={k: site_metrics(v, cal, k) for k in SITES})
        if with_net:
            res['net8'] = network_metrics(v, cal)
    except Exception as e:                      # keep going; report the failure
        res = dict(name=name, v=v, error=repr(e))
    res['secs'] = round(time.time() - t, 1)
    print(name, res.get('error', ''), res['secs'], 's', flush=True)
    return res


def prepare_network():
    """Cache travel times from Hunts Point tracts to the 7 extra network store locations."""
    import network as N, scale as S
    sc = json.load(open('scale_legacy.json'))['hunts_point']['locations']
    G, Gw, snap, *_ = N.build()
    sd = SITES['hunts_point']
    tt = S.tract_to_points(G, Gw, snap, sd, [x['lat'] for x in sc], [x['lon'] for x in sc])
    d = [float(M.hav(sd['site']['lat'], sd['site']['lon'], x['lat'], x['lon'])) for x in sc]
    np.savez('net_hp8.npz', tt=tt, d=np.array(d))


def price_income_slope(v, alpha, beta, delta0):
    """Emergent moment: weighted regression of log(price paid at the chosen store) on log(income),
    pooled over both sites with a site intercept, at baseline (no public store)."""
    X, Y, Wt = [], [], []
    for i, key in enumerate(SITES):
        mkt = Market(site_data(key, v.get('travel', 'network')), mparams(v, alpha, beta, delta0))
        _, p0, s0, q0, _ = baseline(mkt)
        J = mkt.J
        s = s0[:, :J]
        paid = (s * p0[None, :J]).sum(1) / s.sum(1)
        X.append(np.c_[np.log(mkt.income), np.full(len(paid), i == 0), np.full(len(paid), i == 1)])
        Y.append(np.log(paid)); Wt.append(mkt.w * s.sum(1))
    X, Y, Wt = np.vstack(X), np.concatenate(Y), np.concatenate(Wt)
    sw = np.sqrt(Wt)
    coef = np.linalg.lstsq(X * sw[:, None], Y * sw, rcond=None)[0]
    return float(coef[0])


if __name__ == '__main__':
    mode = sys.argv[1]
    import os
    if not os.path.exists('net_hp8.npz'):
        prepare_network()
    if mode == 'oat':
        jobs = [('base', dict(BASE), True), ('legacy model', dict(BASE, spec='legacy'), True),
                ('value of time only (USDOT, no trip target)', dict(BASE, spec='empirical', gamma=M.GAMMA), True)]
        for k, vals in OAT.items():
            for x in vals:
                jobs.append((f'{k}={x}', dict(BASE, **{k: x}), True))
        out_file = 'robust_oat.json'
    else:
        n = int(sys.argv[2]); rng = np.random.default_rng(20261208)
        jobs = []
        for i in range(n):
            v = dict(BASE)
            for k, (lo, hi) in MC_RANGES.items():
                v[k] = float(rng.uniform(lo, hi))
            jobs.append((f'draw {i}', v, True))
        out_file = 'robust_mc.json'
    with Pool(2, initializer=init_net) as pool:
        res = pool.map(evaluate, jobs, chunksize=1)
    json.dump(res, open(out_file, 'w'), indent=1)

