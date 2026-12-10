"""SNAP-targeted discount experiment.

Households receiving SNAP (ACS B22003 tract shares, added by snap.py, filled from each tract's lowest income
fifth upward) can get a deeper discount at the city store than other shoppers, as EBT incentive programs such
as Double Up Food Bucks do at the register. Designs: a posted discount D for everyone and a total discount
D_snap >= D for SNAP households. Planned capacity, middle travel aversion, base model and stronger sorting.
Output: snap.json
"""
import json
import numpy as np
import model as M

PARAMS = json.load(open('params.json'))
SITES = json.load(open('sites.json'))
TT = json.load(open('travel.json'))
POSTED = [0.0, 0.10, 0.20, 0.30]
SNAP_TOTAL = [0.10, 0.20, 0.30, 0.40]
r2 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 2)


def mparams(mode):
    P = PARAMS[mode]['middle']
    return dict(alpha=P['alpha'], beta=P['beta'], rho=P['rho'], delta0=P['delta0'], theta=P['theta'],
                spec='empirical' if P['spec'] == 'calibrated' else 'legacy', gamma=P['gamma'], phi=P['phi'],
                snap_split=True)


def avg(x, w, m):
    return r2(np.average(x[m], weights=w[m])) if m.any() else None


if __name__ == '__main__':
    out = dict(meta=dict(posted=POSTED, snap_total=SNAP_TOTAL, months=M.MONTHS), runs={}, sites={})
    for mode in ('base', 'legacy'):
        mp = mparams(mode)
        for key, sd in SITES.items():
            mkt = M.Market(dict(sd, tmin=TT[key]['best']), mp)
            w, J = mkt.w, mkt.J
            out['sites'][key] = dict(snap_share=r2(100 * w[mkt.snap].sum() / w.sum()))
            rent = sd['site']['sqft'] * M.RENT_TAX_PER_SQFT_YR / 12
            designs = [(d, d) for d in POSTED + [0.40]] + [(d, s) for d in POSTED for s in SNAP_TOTAL if s > d]
            for d, ds in designs:
                extra = 1 - (1 - ds) / (1 - d)
                r = M.simulate(mkt, d, 1.0, snap_extra=extra)
                s1 = r['pub_share_agent']
                cv = r['cv_total']
                sub = r['series'][-1]['subsidy']
                near = mkt.store_d[:J] <= 1.0
                dp = (r['p1'][:J] / r['p0'][:J] - 1) * 100
                tot_cv = float((w * cv).sum())
                q_pub = float((w * s1).sum())
                # demand with no queue, as a share of capacity
                bonus_d = mkt.p['alpha'] * mkt.alpha_rel * r['p1'][J] * mkt.snap * extra
                mkt.pub_bonus = bonus_d if extra else None
                s_noq, _, _ = mkt.shares(r['p1'], np.ones(J + 1, bool))
                mkt.pub_bonus = None
                want = float((w * s_noq[:, J]).sum())
                out['runs'][f"{key}|{d:.2f}|{ds:.2f}|{mode}"] = dict(
                    cv=r2(np.average(cv, weights=w)),
                    cv_snap=avg(cv, w, mkt.snap), cv_other=avg(cv, w, ~mkt.snap),
                    cv_q1=avg(cv, w, mkt.agent_quint == 0), cv_q5=avg(cv, w, mkt.agent_quint == 4),
                    snap_baskets=r2(100 * float((w * s1)[mkt.snap].sum()) / q_pub) if q_pub > 0 else None,
                    util=r2(100 * q_pub / r['cap']), want=r2(100 * want / r['cap']),
                    queue=r2(r['queue'] / mkt.p['alpha'] * r['scale']),
                    subsidy=round(sub), cost=round(sub + rent), ratio=r2(tot_cv / (sub + rent)),
                    rival_near=r2(np.average(dp[near], weights=r['q0'][:J][near])))
            print(mode, key, 'done', flush=True)
    json.dump(out, open('snap.json', 'w'), indent=0)
