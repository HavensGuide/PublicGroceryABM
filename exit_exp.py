"""Store-exit experiment: what changes when private stores can close?

Each private store's fixed cost is its pre-opening variable profit minus a net margin times its revenue, so
every store just earns that net margin before the city store opens. A store that fails to cover its fixed
cost for 6 consecutive months closes (at most one a month, the one furthest under water); runs last
48 months so closures can finish. Net margins: 1.7% (FMI food-retail average), 4%, and 6.5% (the FTC's
2021-2023 grocery figure the calibration uses). Middle travel aversion.

Single store: both sites x base / stronger sorting x 5 discounts x planned / unlimited capacity.
Network: Hunts Point, 1-8 public stores (locations from scale.py, net_hp8.npz) x 4 discounts.
Output: exit.json
"""
import json, math
import numpy as np
import model as M
import robust as Rb
import scale as S

PARAMS = json.load(open('params.json'))
SITES = json.load(open('sites.json'))
TT = json.load(open('travel.json'))
NETS = [None, 0.017, 0.04, 0.065]
MODES = {'base': 'base', 'legacy': 'legacy'}
DISC = [0.0, 0.10, 0.20, 0.30, 0.40]
CAPS = {'1': 1.0, 'none': math.inf}
MONTHS = 48
r2 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 2)


def mparams(mode):
    P = PARAMS[mode]['middle']
    return dict(alpha=P['alpha'], beta=P['beta'], rho=P['rho'], delta0=P['delta0'], theta=P['theta'],
                spec='empirical' if P['spec'] == 'calibrated' else 'legacy', gamma=P['gamma'], phi=P['phi'])


def single(mkt, disc, cap, net, a_ref, rent):
    r = M.simulate(mkt, disc, cap, exit_net=net, months=MONTHS)
    J, w = mkt.J, mkt.w
    alive = r['open'][:J]
    dp = (r['p1'][:J] / r['p0'][:J] - 1) * 100
    near = (mkt.store_d[:J] <= 1.0) & alive
    nearest = np.argmin(mkt.tmin[:, :J], axis=1)
    p0, q0, p1, q1 = r['p0'][:J], r['q0'][:J], r['p1'][:J], r['q1'][:J]
    sub = r['series'][-1]['subsidy']
    cv = float((w * r['cv_total']).sum())
    return dict(
        closed=len(r['closed']), closed_near=int((~alive & (mkt.store_d[:J] <= 1.0)).sum()),
        first=r['closed'][0][0] if r['closed'] else None,
        lost_nearest=r2(100 * w[~alive[nearest]].sum() / w.sum()),
        rival_near=r2(np.average(dp[near], weights=q0[near])) if near.any() else None,
        rival_all=r2(np.average(dp[alive], weights=q0[alive])),
        paid=r2(((p1 * q1).sum() / q1.sum()) / ((p0 * q0).sum() / q0.sum()) * 100 - 100),
        cv=r2(np.average(r['cv_total'], weights=w)), spill=r2(np.average(r['cv_spill'], weights=w)),
        util=r2(100 * r['series'][-1]['util']) if r['series'][-1]['util'] is not None else None,
        cost=round(sub + rent), ratio=r2(cv / (sub + rent)),
        stores=[j for _, j in r['closed']])


if __name__ == '__main__':
    out = dict(meta=dict(nets=NETS, months=MONTHS, persist=6, discounts=DISC, caps=list(CAPS)), single={}, network={})
    for mode, pk in MODES.items():
        mp = mparams(pk)
        for key, sd in SITES.items():
            mkt = M.Market(dict(sd, tmin=TT[key]['best']), mp)
            rent = sd['site']['sqft'] * M.RENT_TAX_PER_SQFT_YR / 12
            for d in DISC:
                for ck, cm in CAPS.items():
                    for net in NETS:
                        k = f"{key}|{d:.2f}|{ck}|{net}|{mode}"
                        out['single'][k] = single(mkt, d, cm, net, mp['alpha'], rent)
            print(mode, key, 'single done', flush=True)
        # network, Hunts Point
        Rb.init_net(); ex_tt, ex_d = Rb.NET
        S.PARAMS = dict(alpha=mp['alpha'])
        sd = dict(SITES['hunts_point'], tmin=TT['hunts_point']['best'])
        for k in S.K_LIST:
            nm = S.NetMarket(sd, mp, ex_tt[:, :k - 1], ex_d[:k - 1])
            for d in S.DISCOUNTS:
                for net in NETS:
                    out['network'][f"{k}|{d:.2f}|{net}|{mode}"] = S.run(nm, d, exit_net=net, months=MONTHS)
        print(mode, 'network done', flush=True)
    json.dump(out, open('exit.json', 'w'), indent=0, default=float)
