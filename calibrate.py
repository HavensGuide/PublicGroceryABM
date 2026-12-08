"""Calibrate the three model versions shown on the page and in the brief, for three travel-aversion
settings each, pooled over both sites. Calibration machinery is shared with robust.py.

  base      emergent sorting: every household weighs a dollar the same (gamma = 0); the money value of
            travel time is proportional to income (phi = 1, as in USDOT value-of-time guidance), so
            sorting arises because time costs higher earners more. Street and transit travel times.
  straight  the base model with the straight-line travel-time estimate.
  legacy    the earlier model: price sensitivity ~ income^-0.5 by assumption, one travel weight for all.
            Street and transit travel times. Shown as the 'stronger sorting' case.

Fitted for each: alpha (15% supermarket price-cost margin), delta0 (35% outside share) and the travel
weight (average one-way trip of 15 / 9 / 5 minutes for low / middle / high travel aversion).
Reported, not targeted: the rival price response to a Walmart-style entrant, and the income gradient
of prices paid (compare: about 0.011 per log income for identical goods, roughly a third of it from
store choice; Broda, Leibtag & Weinstein 2009).
"""
import json
import robust as R

LEVELS = dict(low=15.0, middle=9.0, high=5.0)
VERSIONS = dict(
    base=dict(R.BASE, spec='calibrated', gamma=0.0, phi=1.0, travel='network'),
    straight=dict(R.BASE, spec='calibrated', gamma=0.0, phi=1.0, travel='straight'),
    legacy=dict(R.BASE, spec='legacy', travel='network'),
)

if __name__ == '__main__':
    out = {}
    for name, v in VERSIONS.items():
        out[name] = {}
        for lev, target in LEVELS.items():
            vv = dict(v, travel_target=target)
            cal = R.calibrate(vv)
            out[name][lev] = dict(cal, travel_target=target, spec=vv['spec'], gamma=vv['gamma'], phi=vv['phi'],
                                  rho=vv['rho'], theta=vv['theta'], travel=vv['travel'],
                                  achieved={k: float(x) for k, x in cal['achieved'].items()})
            a = out[name][lev]['achieved']
            print(name, lev, {k: round(x, 4) for k, x in a.items()}, flush=True)
    json.dump(out, open('params.json', 'w'), indent=1)
