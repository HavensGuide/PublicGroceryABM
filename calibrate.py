"""Calibrate the model, pooled over both sites, for three travel-aversion settings and both
travel-time methods (network: streets + transit from network.py; straight: straight-line estimate).

Fixed:  theta = 0.5 (log store-size preference), rho = 0.6 (nesting: stores are closer substitutes
        for each other than for the outside option).
Fitted per setting, to three targets:
  alpha  -> demand-weighted supermarket price-cost margin (p - mc)/p = 15%: FTC profit of 6-7% of costs
            plus occupancy and overhead, which a markup over marginal cost must also cover
  delta0 -> outside-option share of core-basket spending = 35%   (bodegas, online, farther stores)
  beta   -> average one-way trip to the chosen store = 15 / 9 / 5 minutes (low / middle / high aversion)
Then reported, not targeted: the rival price response to a discounter priced 10% below local prices,
for comparison with Basker & Noel (2009), who found 1-1.2% across US cities.
"""
import json
import numpy as np
from scipy.optimize import least_squares
from model import Market, baseline, walmart_check

SITES = json.load(open('sites.json'))
TRAVEL = json.load(open('travel.json'))
MODES = ('network', 'straight')


def site_data(key, mode):
    """Site data with travel times: 'network' uses travel.json (streets + transit), 'straight' the old estimate."""
    sd = dict(SITES[key])
    sd['tmin'] = TRAVEL[key]['best'] if mode == 'network' else None
    return sd
THETA, RHO = 0.5, 0.6
LEVELS = dict(low=15.0, middle=9.0, high=5.0)
TARGETS = dict(margin=0.15, outside=0.35)


def moments(alpha, beta, delta0, with_walmart=False, mode='network'):
    params = dict(alpha=alpha, beta=beta, rho=RHO, delta0=delta0, theta=THETA)
    mn = md = on = od = tn = td = 0.0
    wm = []
    for key in SITES:
        mkt = Market(site_data(key, mode), params)
        _, p0, s0, q0, _ = baseline(mkt)
        J = mkt.J
        big = mkt.sqft[:J] >= 7500
        mg = (p0[:J] - mkt.cost[:J]) / p0[:J]
        mn += (mg[big] * q0[:J][big]).sum(); md += q0[:J][big].sum()
        on += mkt.w.sum() - q0[:J].sum(); od += mkt.w.sum()
        ws = mkt.w[:, None] * s0[:, :J]
        tn += (ws * mkt.tmin[:, :J]).sum(); td += ws.sum()
        if with_walmart:
            wm.append(walmart_check(mkt))
    out = dict(margin=mn / md, outside=on / od, travel=tn / td)
    if with_walmart:
        out['walmart_rival_change'] = float(np.mean(wm)); out['walmart_by_site'] = wm
    return out


def fit(travel_target, mode):
    def resid(x):
        m = moments(*x, mode=mode)
        return [(m['margin'] - TARGETS['margin']) / 0.005, (m['outside'] - TARGETS['outside']) / 0.005,
                (m['travel'] - travel_target) / 0.1]
    r = least_squares(resid, x0=[2.0, 0.1, -1.5], bounds=([0.2, 0.0, -40], [80, 5.0, 20]), diff_step=1e-3)
    m = moments(*r.x, with_walmart=True, mode=mode)
    return dict(alpha=float(r.x[0]), beta=float(r.x[1]), delta0=float(r.x[2]), rho=RHO, theta=THETA,
                travel_target=travel_target, achieved=m)


if __name__ == '__main__':
    res = {mode: {k: fit(v, mode) for k, v in LEVELS.items()} for mode in MODES}
    print(json.dumps(res, indent=1))
    json.dump(res, open('params.json', 'w'), indent=1)
