"""Agent-based model of a municipal grocery store entering a local grocery market.

Households (agents) live in census tracts, in five income groups per tract, and split their
monthly core-basket purchase across nearby stores and an outside option (bodegas, online,
stores beyond the study area) by a logit choice on price, travel time and store size.
Private stores reset prices each month toward their profit-maximizing best response.
The public store prices the core basket a fixed % below the local typical price, resets it
monthly, and has a physical capacity; when demand exceeds it, a congestion cost (lines,
stock-outs) rises until demand fits.
"""
import json, math
import numpy as np

Z5 = np.array([-1.2816, -0.5244, 0.0, 0.5244, 1.2816])   # quintile midpoints of a normal
INCOME_SIGMA = 0.8          # within-tract log-income dispersion (assumption)
Y_REF = 50000.0
WALK_KMH, DETOUR = 4.8, 1.3
TRANSIT_ACCESS_MIN, TRANSIT_KMH = 12.0, 14.0
BASKET_DOLLARS = 300.0      # core basket per household per month (city's $90 = 30% x 50% of ~$600)
SALES_PER_SQFT_YR = 700.0   # supermarket throughput used to set capacity (assumption)
RENT_TAX_PER_SQFT_YR = 45.0 # rent + property tax waived by the city (assumption)
SIZE_COST_K = 0.05          # unit cost premium per log-step below 20,000 sq ft
ETA = 0.5                   # price sensitivity elasticity w.r.t. income
LOCAL_REF_KM = 1.5          # "typical retail price" = demand-weighted price of stores within this radius
MONTHS, ADJUST = 24, 0.4
GAMMA = 1.26                # elasticity of the marginal utility of income (Layard, Mayraz & Nickell 2008)
VOT_SHARE = 0.50            # value of local personal travel time / hourly household income (USDOT)
Y_FLOOR = 10000.0           # income floor for marginal utility (transfers, SNAP)
P_OUT = 1.30                # price index of the outside option: bodegas, online, farther stores (~10% above supermarkets)
TRIPS_PER_MONTH = 6         # grocery trips per household per month (assumption)


def beta_from_vot(alpha, pbar, vot_share=VOT_SHARE, trips=TRIPS_PER_MONTH):
    """Travel weight per one-way minute for a household at Y_REF, in the same utility units as alpha.
    alpha is utility per price-index unit of the whole basket; a price-index unit costs BASKET_DOLLARS/pbar.
    Each month the household makes `trips` round trips, each costing 2 one-way minutes valued at
    vot_share x hourly income (income / 2,000 hours, as in USDOT guidance)."""
    dollars_per_min = trips * 2 * vot_share * (Y_REF / 2000) / 60
    return alpha * dollars_per_min / (BASKET_DOLLARS / pbar)


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def travel_min(km):
    walk = km * DETOUR / WALK_KMH * 60
    transit = TRANSIT_ACCESS_MIN + km * DETOUR / TRANSIT_KMH * 60
    return np.minimum(walk, transit)


class Market:
    def __init__(self, site_data, params):
        self.p = dict(params)
        tr, st, site = site_data['tracts'], site_data['stores'], site_data['site']
        self.site = site
        # agents: tract x income quintile
        lat = np.repeat([t['lat'] for t in tr], 5); lon = np.repeat([t['lon'] for t in tr], 5)
        self.agent_tract = np.repeat(np.arange(len(tr)), 5)
        self.w = np.repeat([t['hh'] / 5 for t in tr], 5).astype(float)
        sigma = params.get('sigma', INCOME_SIGMA)
        self.income = np.concatenate([t['income'] * np.exp(sigma * Z5) for t in tr])
        if params.get('spec', 'legacy') == 'empirical':
            # Price sensitivity from the marginal utility of income (elasticity gamma; Layard et al. 2008:
            # 1.26), time cost from the value of time, a fixed share of hourly income (USDOT guidance), so
            # travel aversion in money terms rises in proportion to income.
            y = np.maximum(self.income, params.get('y_floor', Y_FLOOR))
            self.alpha_rel = (Y_REF / y) ** params.get('gamma', GAMMA)
            self.beta_rel = self.alpha_rel * (y / Y_REF) ** params.get('phi', 1.0)   # value of time ~ income^phi
        else:
            # Legacy: price sensitivity ~ income^-ETA (assumed), the same travel aversion for everyone.
            self.alpha_rel = np.clip((Y_REF / self.income) ** ETA, 0.35, 3.0)
            self.beta_rel = np.ones_like(self.alpha_rel)
        # stores: private + public (last column)
        slat = np.array([s['lat'] for s in st] + [site['lat']])
        slon = np.array([s['lon'] for s in st] + [site['lon']])
        self.sqft = np.array([s['sqft'] for s in st] + [site['sqft']], float)
        self.store_d = np.array([s['d'] for s in st] + [0.0])
        self.J = len(st)                     # index of public store
        if site_data.get('tmin') is not None:     # network travel times (network.py), tract x store
            self.tmin = np.repeat(np.asarray(site_data['tmin'], float), 5, axis=0)
        else:                                     # straight-line estimate
            km = hav(lat[:, None], lon[:, None], slat[None, :], slon[None, :])
            self.tmin = travel_min(km)
        self.cost = 1.0 + SIZE_COST_K * np.maximum(0, np.log(20000 / self.sqft))
        self.local = self.store_d[:self.J] <= LOCAL_REF_KM
        self.sales_sqft = params.get('sales_sqft', SALES_PER_SQFT_YR)
        self.cap_base = site['sqft'] * self.sales_sqft / 12 / BASKET_DOLLARS
        self.pub_bonus = None                 # per-agent utility bonus at the city store (targeted discounts)
        self.snap = np.zeros(len(self.w), bool)
        if params.get('snap_split'):
            self._split_snap([t.get('snap', 0.0) for t in tr])

    def _split_snap(self, snap_share):
        """Split each tract x income-fifth agent into SNAP and non-SNAP households. A tract's SNAP share
        (ACS B22003) is filled from its lowest income fifth upward: fifth q receives min(1, max(0, 5f - q))."""
        f = np.asarray(snap_share, float)[self.agent_tract]
        q = np.tile(np.arange(5), len(self.w) // 5)
        g = np.clip(5 * f - q, 0, 1)
        idx = np.repeat(np.arange(len(self.w)), 2)
        flag = np.tile([True, False], len(self.w))
        w = np.where(flag, self.w[idx] * g[idx], self.w[idx] * (1 - g[idx]))
        keep = w > 0
        idx, flag, w = idx[keep], flag[keep], w[keep]
        self.w, self.snap = w, flag
        self.income, self.alpha_rel, self.beta_rel = self.income[idx], self.alpha_rel[idx], self.beta_rel[idx]
        self.agent_tract, self.tmin = self.agent_tract[idx], self.tmin[idx]
        self.agent_quint = q[idx]

    # ---- demand
    def utilities(self, prices, open_mask, extra=None):
        a = self.p['alpha'] * self.alpha_rel[:, None]
        v = (-a * prices[None, :] - self.p['beta'] * self.beta_rel[:, None] * self.tmin
             + self.p['theta'] * np.log(self.sqft / 10000)[None, :])
        if extra is not None:
            v = v + extra[None, :]
        if self.pub_bonus is not None:
            v[:, self.J] = v[:, self.J] + self.pub_bonus
        v = np.where(open_mask[None, :], v, -np.inf)
        return v, a

    def shares(self, prices, open_mask, extra=None, cond=False):
        """Nested logit: all stores in one nest (parameter rho), outside option alone."""
        rho = self.p['rho']
        v, a = self.utilities(prices, open_mask, extra)
        vr = v / rho
        m = vr.max(axis=1, keepdims=True)
        ev = np.exp(vr - m)
        D = ev.sum(axis=1)
        s_cond = ev / D[:, None]                          # share within the store nest
        incl = rho * (m[:, 0] + np.log(D))                # inclusive value
        d0 = self.p['delta0'] - a[:, 0] * P_OUT           # outside option pays a (fixed) price too
        top = np.maximum(incl, d0)
        logsum = top + np.log(np.exp(incl - top) + np.exp(d0 - top))
        p_in = np.exp(incl - logsum)
        s = s_cond * p_in[:, None]
        return (s, a, logsum, s_cond) if cond else (s, a, logsum)

    def best_response(self, prices, open_mask, extra=None):
        rho = self.p['rho']
        s, a, _, sc = self.shares(prices, open_mask, extra, cond=True)
        q = (self.w[:, None] * s).sum(0)
        dq = (self.w[:, None] * a * s * (1 / rho - (1 - rho) / rho * sc - s)).sum(0)
        br = self.cost + q / np.maximum(dq, 1e-12)
        return br, q, s

    def equilibrium(self, open_mask, fixed=None, extra=None, tol=1e-7, it=5000):
        prices = self.cost * 1.35
        if fixed is not None:
            prices[fixed[0]] = fixed[1]
        for _ in range(it):
            br, q, s = self.best_response(prices, open_mask, extra)
            new = 0.5 * prices + 0.5 * br
            if fixed is not None:
                new[fixed[0]] = fixed[1]
            if np.max(np.abs(new - prices)) < tol:
                prices = new; break
            prices = new
        return prices

    def typical_price(self, prices, q):
        m = self.local
        return float(np.average(prices[:self.J][m], weights=q[:self.J][m] + 1e-9))


def baseline(mkt):
    open0 = np.ones(mkt.J + 1, bool); open0[-1] = False
    p0 = mkt.equilibrium(open0)
    s0, a0, ls0 = mkt.shares(p0, open0)
    q0 = (mkt.w[:, None] * s0).sum(0)
    return open0, p0, s0, q0, ls0


def walmart_check(mkt, gap=0.10):
    """Uncapacitated discounter at the site, priced `gap` below the local typical price."""
    open0, p0, s0, q0, _ = baseline(mkt)
    ref = mkt.typical_price(p0, q0)
    open1 = np.ones(mkt.J + 1, bool)
    sq = mkt.sqft.copy(); mkt.sqft[-1] = 100000
    p1 = mkt.equilibrium(open1, fixed=(mkt.J, ref * (1 - gap)))
    mkt.sqft = sq
    rival = p1[:mkt.J] / p0[:mkt.J] - 1
    return float(np.average(rival, weights=q0[:mkt.J]))


def simulate(mkt, discount, cap_mult, snap_extra=0.0, exit_net=None, persist=6, months=MONTHS):
    """24 months after the city store opens.
    snap_extra: extra discount, as a share of the posted price, for SNAP households (needs snap_split agents).
    exit_net: if set, private stores can close. Each store's fixed cost is its baseline variable profit minus
    exit_net x baseline revenue (exit_net = net profit margin); a store that fails to cover it for `persist`
    consecutive months closes, at most one store a month (the one furthest under water)."""
    mkt.pub_bonus = None
    open0, p0, s0, q0, ls0 = baseline(mkt)
    J = mkt.J
    scale = BASKET_DOLLARS / float(np.average(p0[:J], weights=q0[:J]))   # $ per price-index unit
    cap = mkt.cap_base * cap_mult
    open1 = np.ones(J + 1, bool)
    cost_pub = mkt.cost[J]          # same marginal cost as a private store; rent/tax waiver counted separately
    a_agent = mkt.p['alpha'] * mkt.alpha_rel
    snapw = mkt.snap.astype(float) * snap_extra
    if exit_net is not None:
        fixed = np.maximum(0.0, (p0[:J] - mkt.cost[:J]) * q0[:J] - exit_net * p0[:J] * q0[:J])
        under = np.zeros(J, int)
    closed = []
    prices = p0.copy()
    q = q0.copy()
    series = []
    lam = 0.0
    for month in range(1, months + 1):
        prices[J] = (1 - discount) * mkt.typical_price(prices, q)
        mkt.pub_bonus = a_agent * prices[J] * snapw if snap_extra else None
        # congestion: smallest lam >= 0 with public demand <= capacity
        extra = np.zeros(J + 1)
        def pub_q(l):
            extra[J] = -l
            s, _, _ = mkt.shares(prices, open1, extra)
            return float((mkt.w * s[:, J]).sum())
        if np.isfinite(cap) and pub_q(0.0) > cap:
            lo, hi = 0.0, 1.0
            while pub_q(hi) > cap: hi *= 2
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if pub_q(mid) > cap else (lo, mid)
            lam = hi
        else:
            lam = 0.0
        extra[J] = -lam
        br, q, s = mkt.best_response(prices, open1, extra)
        rival = prices[:J] / p0[:J] - 1
        bands = {}
        for lab, a, b in (('0-0.5', 0, .5), ('0.5-1', .5, 1), ('1-2', 1, 2), ('2-3', 2, 3.01)):
            m = (mkt.store_d[:J] >= a) & (mkt.store_d[:J] < b) & open1[:J]
            bands[lab] = float(np.average(rival[m], weights=q0[:J][m])) * 100 if m.any() else None
        p_agent = prices[J] * (1 - snapw)
        subsidy = float((mkt.w * s[:, J] * np.maximum(0.0, cost_pub - p_agent)).sum()) * scale
        series.append(dict(m=month, bands=bands, util=float(q[J] / cap) if np.isfinite(cap) else None,
                           pub_q=float(q[J]), subsidy=subsidy, queue=float(lam), open=int(open1[:J].sum())))
        if exit_net is not None:
            prof = (prices[:J] - mkt.cost[:J]) * q[:J]
            short = open1[:J] & (prof < fixed)
            under = np.where(short, under + 1, 0)
            cand = np.flatnonzero(under >= persist)
            if len(cand):
                j = int(cand[np.argmax((fixed[cand] - prof[cand]) / np.maximum(fixed[cand], 1e-12))])
                open1[j] = False; under[j] = 0; closed.append((month, j))
        # open private stores adjust toward best response for next month; closed stores keep their last price
        prices[:J] = np.where(open1[:J], prices[:J] + ADJUST * (br[:J] - prices[:J]), prices[:J])

    # final welfare (at month-24 prices, after any closures)
    s1, a1, ls1 = mkt.shares(prices, open1, extra)
    a_agent1 = a1[:, 0]
    cv_total = (ls1 - ls0) / a_agent1 * scale                          # $/household/month
    open_sp = open1.copy(); open_sp[J] = False
    bonus, mkt.pub_bonus = mkt.pub_bonus, None
    _, _, ls_sp = mkt.shares(prices, open_sp)                          # same prices and closures, no public store
    mkt.pub_bonus = bonus
    cv_spill = (ls_sp - ls0) / a_agent1 * scale
    cv_direct = cv_total - cv_spill
    q1 = (mkt.w[:, None] * s1).sum(0)
    mkt.pub_bonus = None
    return dict(p0=p0, p1=prices, q0=q0, q1=q1, cv_total=cv_total, cv_spill=cv_spill,
                cv_direct=cv_direct, series=series, scale=scale, cap=cap,
                pub_share_agent=s1[:, J], queue=lam, cost_pub=cost_pub,
                open=open1.copy(), closed=closed)
