import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Public grocery model notebook")


@app.cell(hide_code=True)
def _():
    import json, os, sys
    from pathlib import Path
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, LogNorm
    import marimo as mo

    # the model's scripts read their data files from the repository root
    ROOT = Path(__file__).resolve().parent.parent
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import model as M
    import scale as S

    SITES = json.load(open("sites.json"))
    PARAMS = json.load(open("params.json"))
    TT = json.load(open("travel.json"))
    GEO = json.load(open("geo.json"))
    _z = np.load("net_hp8.npz")
    NET_TT, NET_D = _z["tt"], _z["d"]
    TEAL, BROWN, PLUM, INK, CAR = "#1d6d93", "#a8551b", "#6d3b9e", "#13242e", "#c1121f"
    return (BoundaryNorm, BROWN, CAR, GEO, INK, LinearSegmentedColormap, ListedColormap, LogNorm, M, NET_D,
            NET_TT, PARAMS, PLUM, PolyCollection, S, SITES, TEAL, TT, mo, np, plt)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The public grocery model, live

    This notebook runs the agent-based model behind *The Public Grocery Store Is Not Enough* on the two
    announced sites, The Peninsula in Hunts Point and La Marqueta in East Harlem. Every number comes from
    `model.py` and `scale.py` in this repository, so it always matches the code. Move a control and every
    cell that depends on it re-runs.

    It has three parts:

    1. **Run the model**: one city store, with every scenario control, including a deeper discount for SNAP
       households and private store closures.
    2. **The equations, live**: one real household agent, with each formula worked out in its own numbers.
    3. **Networks and closures**: one to eight public stores around Hunts Point, with and without closures.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## 1. Run the model""")
    return


@app.cell(hide_code=True)
def _(mo):
    site = mo.ui.dropdown({"Hunts Point (The Peninsula)": "hunts_point", "East Harlem (La Marqueta)": "east_harlem"},
                          value="Hunts Point (The Peninsula)", label="Site")
    version = mo.ui.radio({"Base model": "base", "Stronger sorting": "legacy"}, value="Base model", label="Model version")
    travel = mo.ui.radio({"Little": "low", "Some": "middle", "A lot": "high"}, value="Some",
                         label="How much shoppers mind travel")
    disc = mo.ui.slider(0, 40, step=5, value=30, label="Discount for everyone (%)", show_value=True)
    snap_total = mo.ui.slider(0, 50, step=5, value=0, label="Discount for SNAP households (%)", show_value=True)
    cap = mo.ui.dropdown({"Half": 0.5, "As planned": 1.0, "Double": 2.0, "No limit": float("inf")},
                         value="As planned", label="Store capacity")
    margin = mo.ui.dropdown({"No closures": None, "6.5% (FTC)": 0.065, "4%": 0.04, "1.7% (FMI 2024)": 0.017},
                            value="No closures", label="Private stores close at net margin")
    mo.vstack([mo.hstack([site, cap, margin], justify="start", gap=2),
               mo.hstack([version, travel], justify="start", gap=4),
               mo.hstack([disc, snap_total], justify="start", gap=2),
               mo.md("<small>The SNAP discount applies only if it is deeper than the discount for everyone. "
                     "With closures, runs last 48 months instead of 24 so closures can finish.</small>")])
    return cap, disc, margin, site, snap_total, travel, version


@app.cell(hide_code=True)
def _(M, PARAMS, SITES, TT, mo):
    @mo.cache
    def get_market(site_key, ver, tv, snap):
        P = PARAMS[ver][tv]
        mp = dict(alpha=P["alpha"], beta=P["beta"], rho=P["rho"], delta0=P["delta0"], theta=P["theta"],
                  spec="empirical" if P["spec"] == "calibrated" else "legacy", gamma=P["gamma"], phi=P["phi"],
                  snap_split=snap)
        return M.Market(dict(SITES[site_key], tmin=TT[site_key]["best"]), mp)

    @mo.cache
    def run_sim(site_key, ver, tv, d, cap_mult, d_snap, net):
        snap = d_snap > d
        mkt = get_market(site_key, ver, tv, snap)
        extra = 1 - (1 - d_snap) / (1 - d) if snap else 0.0
        r = M.simulate(mkt, d, cap_mult, snap_extra=extra, exit_net=net, months=48 if net else M.MONTHS)
        return mkt, r
    return get_market, run_sim


@app.cell(hide_code=True)
def _(cap, disc, margin, run_sim, site, snap_total, travel, version):
    mkt, R = run_sim(site.value, version.value, travel.value, disc.value / 100, cap.value,
                     max(disc.value, snap_total.value) / 100, margin.value)
    return R, mkt


@app.cell(hide_code=True)
def _(M, R, mkt, mo, np):
    _J, _w = mkt.J, mkt.w
    _alive = R["open"][:_J]
    _dp = (R["p1"][:_J] / R["p0"][:_J] - 1) * 100
    _near = (mkt.store_d[:_J] <= 1.0) & _alive
    _last = R["series"][-1]
    _rent = mkt.site["sqft"] * M.RENT_TAX_PER_SQFT_YR / 12
    _cost = _last["subsidy"] + _rent
    _cv = float(np.average(R["cv_total"], weights=_w))
    _tot = float((_w * R["cv_total"]).sum())
    _queue = R["queue"] / mkt.p["alpha"] * R["scale"]
    _stats = [
        mo.stat(f"{R['q1'][_J]:,.0f}", label="City store baskets a month",
                caption=f"capacity {R['cap']:,.0f}" if np.isfinite(R["cap"]) else "no capacity limit"),
        mo.stat(f"${_queue:.2f}", label="Queue cost per basket", caption="middle-income household"),
        mo.stat(f"{np.average(_dp[_near], weights=R['q0'][:_J][_near]):+.2f}%" if _near.any() else "–",
                label="Private prices within 1 km", caption="sales-weighted, stores still open"),
        mo.stat(f"${_cv:.2f}", label="Benefit per household a month",
                caption="spillover " + (lambda v: ("−$" if v < 0 else "$") + f"{abs(v):.2f}")(np.average(R["cv_spill"], weights=_w))),
        mo.stat(f"${_tot / _cost:.2f}", label="Benefit per public dollar", caption=f"cost ${_cost:,.0f} a month"),
        mo.stat(f"{len(R['closed'])}", label="Private stores closed", caption=f"of {_J}"),
    ]
    mo.hstack(_stats, wrap=True, gap=1)
    return


@app.cell(hide_code=True)
def _(BoundaryNorm, BROWN, GEO, INK, LinearSegmentedColormap, ListedColormap, LogNorm, PolyCollection, R, TEAL,
      mkt, np, plt, site):
    def _proj(lat0, lon0):
        kx = 111.32 * np.cos(np.radians(lat0))
        return lambda lon, lat: ((np.asarray(lon) - lon0) * kx, (np.asarray(lat) - lat0) * 110.57)

    def _rings(poly):
        out = []
        for r in poly:
            out.extend([r] if r and isinstance(r[0][0], (int, float)) else r)
        return out

    _sd = GEO[site.value]
    _P = _proj(mkt.site["lat"], mkt.site["lon"])
    _J = mkt.J
    _fig, _ax = plt.subplots(figsize=(7, 6.4))
    _ax.add_collection(PolyCollection([np.column_stack(_P(*np.array(r).T)) for p in _sd["ctx"] for r in _rings(p)],
                                      facecolor="#eeeeec", edgecolor="white", linewidth=0.4))
    _ntr = int(mkt.agent_tract.max()) + 1
    _tcv = np.bincount(mkt.agent_tract, weights=mkt.w * R["cv_total"], minlength=_ntr) / \
        np.bincount(mkt.agent_tract, weights=mkt.w, minlength=_ntr)
    import json as _json
    _tracts = _json.load(open("sites.json"))[site.value]["tracts"]
    _polys, _vals = [], []
    for _t, _v in zip(_tracts, _tcv):
        for _r in _rings(_sd["poly"][_t["id"]]):
            _polys.append(np.column_stack(_P(*np.array(_r).T))); _vals.append(max(_v, 0.1))
    _ben = LinearSegmentedColormap.from_list("b", plt.get_cmap("Purples")(np.linspace(0.06, 0.8, 256)))
    _pc = PolyCollection(_polys, array=np.array(_vals), cmap=_ben, norm=LogNorm(0.1, 50), edgecolor="white", linewidth=0.4)
    _ax.add_collection(_pc)
    _stores = _json.load(open("sites.json"))[site.value]["stores"]
    _sx, _sy = _P([s["lon"] for s in _stores], [s["lat"] for s in _stores])
    _dp = (R["p1"][:_J] / R["p0"][:_J] - 1) * 100
    _alive = R["open"][:_J]
    _ramp = LinearSegmentedColormap.from_list("cr", [TEAL, "#ffffff", BROWN])
    _cm = ListedColormap([_ramp(x) for x in (0.14, 0.33, 0.5, 0.67, 0.86)])
    _cm.set_under(_ramp(0.0)); _cm.set_over(_ramp(1.0))
    _norm = BoundaryNorm([-1, -0.25, -0.05, 0.05, 0.25, 1], _cm.N)
    _size = (1.2 + np.sqrt(mkt.sqft[:_J]) / 45) ** 2
    _sc = _ax.scatter(_sx[_alive], _sy[_alive], s=_size[_alive], c=_dp[_alive], cmap=_cm, norm=_norm,
                      edgecolors=INK, linewidths=0.4, zorder=3)
    if (~_alive).any():
        _ax.scatter(_sx[~_alive], _sy[~_alive], s=40, marker="x", color=INK, linewidths=1.4, zorder=4, label="closed")
        _ax.legend(loc="lower left", frameon=False, fontsize=8)
    _t = np.linspace(0, 2 * np.pi, 200)
    _ax.plot(np.cos(_t), np.sin(_t), ls=(0, (3, 2)), lw=0.7, color=INK)
    _ax.scatter([0], [0], marker="*", s=180, color=INK, edgecolors="white", zorder=5)
    _ax.set_xlim(-3.1, 3.1); _ax.set_ylim(-3.1, 3.1); _ax.set_aspect("equal"); _ax.set_xticks([]); _ax.set_yticks([])
    _fig.colorbar(_pc, ax=_ax, fraction=0.035, pad=0.01, label="Household benefit ($ a month, log scale)")
    _fig.colorbar(_sc, ax=_ax, fraction=0.035, pad=0.06, extend="both", label="Private price change (%)")
    _ax.set_title("Benefit by tract and price change by private store (star: city store; ring: 1 km)", fontsize=9, loc="left")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(R, mkt, np, plt):
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    _labs = {"0-0.5": "under 0.5 km", "0.5-1": "0.5–1 km", "1-2": "1–2 km", "2-3": "2–3 km"}
    for _b, _c in zip(_labs, ["#0b4f8a", "#3d7fb6", "#8fb3d1", "#c9d6e2"]):
        _y = [s["bands"][_b] for s in R["series"]]
        if all(v is not None for v in _y):
            _a1.plot(range(1, len(_y) + 1), _y, color=_c, lw=2, label=_labs[_b])
    _a1.axhline(0, color="#13242e", lw=0.8)
    _a1.set_xlabel("Month after opening"); _a1.set_ylabel("Private price change (%)")
    _a1.set_title("Private prices by distance from the city store", fontsize=10, loc="left")
    _a1.legend(frameon=False, fontsize=8)
    # benefit by area-wide income fifth
    _o = np.argsort(mkt.income); _c = np.cumsum(mkt.w[_o]) / mkt.w.sum()
    _cuts = [mkt.income[_o][np.searchsorted(_c, q)] for q in (0.2, 0.4, 0.6, 0.8)]
    _qf = np.searchsorted(_cuts, mkt.income)
    _d = [np.average(R["cv_direct"][_qf == k], weights=mkt.w[_qf == k]) for k in range(5)]
    _s = [np.average(R["cv_spill"][_qf == k], weights=mkt.w[_qf == k]) for k in range(5)]
    _x = np.arange(5)
    _a2.bar(_x, _d, color="#c1121f", label="direct, from the city store")
    _a2.bar(_x, _s, bottom=[max(0, v) for v in _d], color="#0b4f8a", label="spillover, from private prices")
    _a2.axhline(0, color="#13242e", lw=0.8)
    _a2.set_xticks(_x, ["Lowest", "Second", "Middle", "Fourth", "Highest"]); _a2.set_ylabel("$ per household a month")
    _a2.set_title("Benefit by income fifth across the area", fontsize=10, loc="left")
    _a2.legend(frameon=False, fontsize=8)
    for _a in (_a1, _a2):
        _a.spines[["top", "right"]].set_visible(False)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(R, mkt, mo, np):
    _snap = mkt.snap
    _out = None
    if _snap.any():
        _w, _cv = mkt.w, R["cv_total"]
        _q = getattr(mkt, "agent_quint", np.arange(len(_w)) % 5)
        _pub = (_w * R["pub_share_agent"])
        _out = mo.callout(mo.md(
            f"**SNAP targeting is on.** SNAP households ({100 * _w[_snap].sum() / _w.sum():.0f}% of households) gain "
            f"**\\${np.average(_cv[_snap], weights=_w[_snap]):.2f}** a month and other households "
            f"**\\${np.average(_cv[~_snap], weights=_w[~_snap]):.2f}**; the lowest income fifth within each tract gains "
            f"**\\${np.average(_cv[_q == 0], weights=_w[_q == 0]):.2f}**. SNAP households buy "
            f"**{100 * _pub[_snap].sum() / _pub.sum():.0f}%** of the city store's baskets."), kind="info")
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The equations, live

    Pick a census tract and an income fifth. The cells below work through the model's formulas for that one
    household agent, using the prices at the end of the run above (with no SNAP split, so every agent is one
    tract fifth). Colours match the terms: **price**, **travel**, **store size**.
    """)
    return


@app.cell(hide_code=True)
def _(SITES, mo, site):
    _tr = sorted(enumerate(SITES[site.value]["tracts"]), key=lambda x: x[1]["d"])
    _opts = {f"Tract {t['id'][-6:]} · median ${t['income'] / 1000:.0f}k · {t['d']:.1f} km away": i for i, t in _tr}
    tract = mo.ui.dropdown(_opts, value=next(iter(_opts)), label="Tract (nearest first)")
    fifth = mo.ui.radio({"Lowest": 0, "Second": 1, "Middle": 2, "Fourth": 3, "Highest": 4}, value="Lowest",
                        label="Income fifth within the tract", inline=True)
    mo.hstack([tract, fifth], justify="start", gap=2)
    return fifth, tract


@app.cell(hide_code=True)
def _(cap, disc, fifth, margin, run_sim, site, tract, travel, version):
    emkt, ER = run_sim(site.value, version.value, travel.value, disc.value / 100, cap.value, disc.value / 100, margin.value)
    agent = tract.value * 5 + fifth.value
    return ER, agent, emkt


@app.cell(hide_code=True)
def _(ER, SITES, agent, emkt, mo, np, site):
    _m, _i, _J = emkt, agent, emkt.J
    _p, _lam = ER["p1"], ER["queue"]
    _a = _m.p["alpha"] * _m.alpha_rel[_i]
    _b = _m.p["beta"] * _m.beta_rel[_i]
    _th, _rho = _m.p["theta"], _m.p["rho"]
    _t = _m.tmin[_i]
    _size = _th * np.log(_m.sqft / 1e4)
    _V = -_a * _p - _b * _t + _size
    _V[_J] -= _lam
    _V = np.where(ER["open"], _V, -np.inf)
    _s, _, _ls = _m.shares(_p, ER["open"], np.r_[np.zeros(_J), -_lam])
    _si = _s[_i]
    _names = [st["name"].title()[:28] for st in SITES[site.value]["stores"]] + ["City store"]
    _top = np.argsort(-_si)[:6]
    _k = _top[0]
    _scale = ER["scale"]
    _y = _m.income[_i]
    _rows = "\n    ".join(
        f"| {_names[j]} | {_t[j]:.0f} | \\${_p[j] * _scale:.0f} | {-_a * _p[j]:.2f} | {-_b * _t[j]:.2f} | {_size[j]:+.2f} | "
        f"{_V[j]:.2f} | {100 * _si[j]:.0f}% |" for j in _top)
    _pin = _si.sum()
    mo.md(rf"""
    **This household**: income about **\${_y / 1000:.0f}k**, price weight $\alpha_i = {_a:.2f}$ per price-index
    point, travel weight $\beta_i = {_b:.3f}$ per minute. A minute each way on every trip this month is worth about
    **\${_b / _a * _scale:.0f}** off the basket to it.

    $$V_{{ij}} = -\textcolor{{#0b4f8a}}{{\alpha_i\,p_j}} \;-\; \textcolor{{#a8551b}}{{\beta_i\,t_{{ij}}}} \;+\; \textcolor{{#6d3b9e}}{{\theta\ln(\text{{size}}_j/10\text{{k}})}}$$

    For its most-used option, {_names[_k]}:

    $$V = -\textcolor{{#0b4f8a}}{{{_a:.2f}\times{_p[_k]:.3f}}} - \textcolor{{#a8551b}}{{{_b:.3f}\times{_t[_k]:.1f}}} {'+' if _size[_k] >= 0 else '-'} \textcolor{{#6d3b9e}}{{{abs(_size[_k]):.2f}}}{r" - \lambda" if _k == _J and _lam > 0 else ""} = {_V[_k]:.2f}$$

    | Store | Minutes | Basket | <span style="color:#0b4f8a">Price term</span> | <span style="color:#a8551b">Travel term</span> | <span style="color:#6d3b9e">Size term</span> | $V$ | Share |
    |---|---:|---:|---:|---:|---:|---:|---:|
    {_rows}

    Shares come from the nested logit: within the store nest $s_{{ij|\text{{nest}}}} = e^{{V_{{ij}}/\rho}} / \sum_k e^{{V_{{ik}}/\rho}}$
    with $\rho = {_rho}$, times the probability of shopping at a store at all, here **{100 * _pin:.0f}%**
    (the rest goes to the outside option: bodegas, online, farther stores).
    """)
    return


@app.cell(hide_code=True)
def _(ER, SITES, agent, emkt, mo, np, site):
    _m, _J = emkt, emkt.J
    _p, _lam, _rho = ER["p1"], ER["queue"], emkt.p["rho"]
    _ex = np.r_[np.zeros(_J), -_lam]
    _s, _a, _, _sc = _m.shares(_p, ER["open"], _ex, cond=True)
    _priv = np.where(ER["open"][:_J], _s[agent, :_J], -1)
    _j = int(np.argmax(_priv))
    _br = (1 / _rho - (1 - _rho) / _rho * _sc[:, _j] - _s[:, _j])
    _q = float((_m.w * _s[:, _j]).sum())
    _dq = float((_m.w * _a[:, 0] * _s[:, _j] * _br).sum())
    _avg = _dq / max(1e-12, float((_m.w * _a[:, 0] * _s[:, _j]).sum()))
    _name = SITES[site.value]["stores"][_j]["name"].title()
    _mk = _q / _dq
    mo.md(rf"""
    ### Why this household matters to its grocer's price

    Its most-used private store is **{_name}**. That store's best-response price is

    $$p_j = c_j + \frac{{Q_j}}{{-\partial Q_j/\partial p_j}} = {_m.cost[_j]:.3f} + \frac{{{_q:,.0f}}}{{{_dq:,.0f}}} = {_m.cost[_j] + _mk:.3f}
    \quad\text{{(markup {100 * _mk / _m.cost[_j]:.0f}\% over cost)}}$$

    where each customer contributes $w_i\,\alpha_i\,s_{{ij}}\big[\tfrac{{1}}{{\rho}} - \tfrac{{1-\rho}}{{\rho}}\textcolor{{#c1121f}}{{s_{{ij|\text{{nest}}}}}} - s_{{ij}}\big]$
    to the denominator. The bracket is that customer's price responsiveness. For this household it is
    **{_br[agent]:.2f}**; the average across the store's customers is **{_avg:.2f}**.
    {"This household is about as responsive as the store's typical customer." if abs(_br[agent] / _avg - 1) < 0.05 else
     ("This household is more **captive** than the store's typical customer, so it lets the store charge more."
      if _br[agent] < _avg else "This household is more **footloose** than the store's typical customer, so it pushes the store's price down.")}
    """)
    return


@app.cell(hide_code=True)
def _(ER, agent, emkt, mo):
    _a = emkt.p["alpha"] * emkt.alpha_rel[agent]
    _cv = ER["cv_total"][agent]
    _sp = ER["cv_spill"][agent]
    mo.md(rf"""
    ### What the city store is worth to this household

    The benefit is the change in the logsum, a smooth version of "the best option available", converted to dollars:

    $$CV_i = \frac{{\text{{logsum}}_i^{{\text{{after}}}} - \text{{logsum}}_i^{{\text{{before}}}}}}{{\alpha_i}}\times\frac{{\$300}}{{\bar p}}
    = \frac{{{_cv / ER["scale"] * _a:.4f}}}{{{_a:.2f}}}\times{ER["scale"]:.0f} = \textbf{{\${_cv:.2f}}}\text{{ a month}}$$

    Of that, **\${_sp:.2f}** is spillover: what the household would gain from private stores' new prices
    {"and closures " if len(ER["closed"]) else ""}alone. The rest, **\${_cv - _sp:.2f}**, is the direct gain from the city store.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Networks and closures (Hunts Point)

    One to eight Peninsula-sized public stores, placed one at a time where they most cut household travel time
    to the nearest public store (`scale.py`). With closures on, each private store just earns the chosen net
    margin before the public stores open and closes after six months of not covering its fixed costs.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    ndisc = mo.ui.radio({"0%": 0.0, "10%": 0.10, "20%": 0.20, "30%": 0.30}, value="10%",
                        label="Discount at every public store", inline=True)
    nmargin = mo.ui.radio({"6.5%": 0.065, "4%": 0.04, "1.7%": 0.017}, value="1.7%",
                          label="Private grocers' net margin", inline=True)
    nversion = mo.ui.radio({"Base model": "base", "Stronger sorting": "legacy"}, value="Base model",
                           label="Model version", inline=True)
    go = mo.ui.run_button(label="Run the network sweep (12 runs, under a minute)")
    mo.vstack([mo.hstack([ndisc, nmargin], justify="start", gap=3), nversion, go])
    return go, ndisc, nmargin, nversion


@app.cell(hide_code=True)
def _(NET_D, NET_TT, PARAMS, S, SITES, TT, mo):
    @mo.cache
    def net_run(k, d, net, ver):
        P = PARAMS[ver]["middle"]
        mp = dict(alpha=P["alpha"], beta=P["beta"], rho=P["rho"], delta0=P["delta0"], theta=P["theta"],
                  spec="empirical" if P["spec"] == "calibrated" else "legacy", gamma=P["gamma"], phi=P["phi"])
        S.PARAMS = dict(alpha=mp["alpha"])
        nm = S.NetMarket(dict(SITES["hunts_point"], tmin=TT["hunts_point"]["best"]), mp, NET_TT[:, :k - 1], NET_D[:k - 1])
        return S.run(nm, d, exit_net=net, months=48)
    return (net_run,)


@app.cell(hide_code=True)
def _(go, mo, ndisc, net_run, nmargin, np, nversion, plt):
    mo.stop(not go.value, mo.md("*Press the button to run the sweep.*"))
    _K = [1, 2, 3, 4, 6, 8]
    _a = [net_run(k, ndisc.value, None, nversion.value) for k in _K]
    _b = [net_run(k, ndisc.value, nmargin.value, nversion.value) for k in _K]
    _fig, (_x1, _x2) = plt.subplots(1, 2, figsize=(10, 3.4))
    _x1.plot([r["pub_share"] for r in _a], [r["rival_all"] for r in _a], "o-", color="#1d6d93", label="no closures")
    _x1.plot([r["pub_share"] for r in _b], [r["rival_all"] for r in _b], "s-", color="#a8551b",
             label=f"closures at {100 * nmargin.value:g}% margin")
    _x1.axhline(0, color="#13242e", lw=0.8)
    _x1.set_xlabel("Public share of core-basket spending (%)"); _x1.set_ylabel("Private price change (%)")
    _x1.set_title("Private prices at stores still open", fontsize=10, loc="left"); _x1.legend(frameon=False, fontsize=8)
    _x2.bar(np.arange(6) - 0.2, [r["cv"] for r in _a], 0.4, color="#1d6d93", label="no closures")
    _x2.bar(np.arange(6) + 0.2, [r["cv"] for r in _b], 0.4, color="#a8551b", label="with closures")
    for _i, _r in enumerate(_b):
        _x2.text(_i + 0.2, max(_r["cv"], 0) + 0.4, f"{_r['closed']}", ha="center", fontsize=8, color="#a8551b")
    _x2.set_xticks(np.arange(6), [str(k) for k in _K]); _x2.set_xlabel("Public stores (number above bar: private stores closed)")
    _x2.set_ylabel("$ per household a month"); _x2.set_title("Average household benefit", fontsize=10, loc="left")
    _x2.legend(frameon=False, fontsize=8)
    for _ax in (_x1, _x2):
        _ax.spines[["top", "right"]].set_visible(False)
    _fig.tight_layout()
    _r8 = _b[-1]
    mo.vstack([_fig, mo.md(
        f"With eight public stores at {100 * ndisc.value:.0f}% off and a {100 * nmargin.value:g}% margin, "
        f"**{_r8['closed']} of 105** private stores close and **{int(_r8['lost_nearest'] + 0.5)}%** of households lose "
        f"their nearest private store. Prices at the stores still open change by **{_r8['rival_all']:+.2f}%** "
        f"(against {_a[-1]['rival_all']:+.2f}% with no closures), and the average household gains "
        f"**\\${_r8['cv']:.2f}** a month (against \\${_a[-1]['cv']:.2f}).")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    **Caveats.** These are simulations under stated assumptions, not forecasts. Closures are stylized: every
    private store starts at the same margin, and none can cut costs or change what it sells. SNAP receipt is
    assigned within each tract from the lowest income fifth upward. The policy brief in this repository
    documents every assumption and the robustness checks.

    **Running this notebook.** `pip install marimo` and the packages in `requirements.txt`, then
    `marimo edit notebooks/model_notebook.py` to edit, or `marimo run notebooks/model_notebook.py` to use it as an app.
    """)
    return


if __name__ == "__main__":
    app.run()
