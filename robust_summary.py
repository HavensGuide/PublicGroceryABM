"""Summarise robust_oat.json and robust_mc.json into the headline robustness table (used by run.py and the brief)."""
import json
import numpy as np


def _row(s, d):
    return [x for x in s['rows'] if abs(x['d'] - d) < 1e-9][0]


def summary():
    mc = [r for r in json.load(open('robust_mc.json')) if 'error' not in r]
    oat = [r for r in json.load(open('robust_oat.json')) if 'error' not in r]
    def stats(R):
        hp = [r['sites']['hunts_point'] for r in R]; eh = [r['sites']['east_harlem'] for r in R]
        f = lambda xs: round(100 * float(np.mean(xs)))
        return dict(
            n=len(R),
            demand_over_cap_hp=f([h['demand_ratio_30'] > 1 for h in hp]),
            demand_over_cap_eh=f([e['demand_ratio_30'] > 1 for e in eh]),
            best_hp_10_20=f([h['best_discount'] in (10.0, 20.0) for h in hp]),
            best_eh_10=f([e['best_discount'] == 10.0 for e in eh]),
            beats_20_30=f([_row(h, .2)['ratio'] > _row(h, .3)['ratio'] for h in hp]),
            small_lowers=f([_row(h, .1)['rival_near'] < 0 for h in hp]),
            deep_raises=f([_row(h, .3)['rival_near'] > 0 for h in hp]),
            hp30_median=round(float(np.median([_row(h, .3)['rival_near'] for h in hp])), 2),
            hp30_lo=round(float(np.min([_row(h, .3)['rival_near'] for h in hp])), 2),
            hp30_hi=round(float(np.max([_row(h, .3)['rival_near'] for h in hp])), 2),
            net0_lowers=f([r['net8']['0.00'] < 0 for r in R]),
            net10_lowers=f([r['net8']['0.10'] < 0 for r in R]),
            net30_lowers=f([r['net8']['0.30'] < 0 for r in R]))
    plaus = [r for r in mc if r['cal']['achieved']['slope'] <= 0.0165]
    return dict(mc=stats(mc), mc_plausible=stats(plaus), oat=stats(oat[:1] + oat[3:]))


if __name__ == '__main__':
    print(json.dumps(summary(), indent=1))
