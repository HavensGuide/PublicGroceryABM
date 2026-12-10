"""Map figures for the brief: household benefit by tract and private price change by store.

Usage: python maps.py [disc] [cap] [travel]   (defaults: 0.30 1 middle)
Writes, from data.json:
  fig_maps.pdf           both sites x both model versions at one discount
  fig_maps_discount.pdf  Hunts Point x both model versions at 0%, 20% and 40%
"""
import json, sys, glob, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm, BoundaryNorm
from matplotlib.collections import PolyCollection
from matplotlib.cm import ScalarMappable

HERE = Path(__file__).parent
DISC, CAP, TRAVEL = (sys.argv[1:] + ["0.30", "1", "middle"][len(sys.argv[1:]):])[:3]

for f in glob.glob(os.path.expanduser("~/.fonts/noto/NotoSans-*.ttf")):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Noto Sans", "font.size": 8, "pdf.fonttype": 42,
                     "axes.titlesize": 8, "axes.titlelocation": "left"})

TEAL, BROWN, INK, GREY = "#1d6d93", "#a8551b", "#13242e", "#4d5f68"
# Price changes are mostly fractions of a percent, so they are binned to stay visible.
PRICE_EDGES = [-1, -0.25, -0.05, 0.05, 0.25, 1]
_ramp = LinearSegmentedColormap.from_list("cut_raise", [TEAL, "#ffffff", BROWN])
PRICE_CMAP = ListedColormap([_ramp(x) for x in (0.0, 0.14, 0.33, 0.5, 0.67, 0.86, 1.0)][1:-1])
PRICE_CMAP.set_under(_ramp(0.0)); PRICE_CMAP.set_over(_ramp(1.0))
PRICE_NORM = BoundaryNorm(PRICE_EDGES, PRICE_CMAP.N)
BEN_CMAP = LinearSegmentedColormap.from_list("benefit", plt.get_cmap("Purples")(np.linspace(0.06, 0.8, 256)))
BEN_NORM = LogNorm(0.1, 50)
HALF_KM = 3.1  # half-width of each map, km
CAP_TXT = {"0.5": "half capacity", "1": "planned capacity", "2": "double capacity", "none": "no capacity limit"}

d = json.load(open(HERE / "data.json"))
SITES = [("hunts_point", "Hunts Point (The Peninsula)"), ("east_harlem", "East Harlem (La Marqueta)")]
MODES = [("network", "Base model"), ("legacy", "Stronger sorting")]


def projector(lat0, lon0):
    kx = 111.32 * np.cos(np.radians(lat0))
    return lambda lon, lat: ((np.asarray(lon) - lon0) * kx, (np.asarray(lat) - lat0) * 110.57)


def rings(poly):
    # tract poly: list of rings; ctx entry: list of polygons, each a list of rings
    out = []
    for r in poly:
        if r and isinstance(r[0][0], (int, float)):
            out.append(r)
        else:
            out.extend(r)
    return out


GEOM = {}


def geometry(site):
    if site not in GEOM:
        S = d["sites"][site]
        P = projector(S["site"]["lat"], S["site"]["lon"])
        ctx = [np.column_stack(P(*np.array(r).T)) for p in S["ctx"] for r in rings(p)]
        tr = [[np.column_stack(P(*np.array(r).T)) for r in rings(t["poly"])] for t in S["tracts"]]
        sx, sy = P([s["lon"] for s in S["stores"]], [s["lat"] for s in S["stores"]])
        GEOM[site] = ctx, tr, sx, sy, np.array([s["sqft"] for s in S["stores"]])
    return GEOM[site]


def panel(ax, site, disc, mode, half_km=HALF_KM, short=False, scalebar=False, size_div=45):
    ctx, tr, sx, sy, size = geometry(site)
    R = d["runs"][f"{site}|{disc}|{CAP}|{TRAVEL}|{mode}"]
    ax.add_collection(PolyCollection(ctx, facecolor="#eeeeec", edgecolor="white", linewidth=0.4))
    polys, vals = [], []
    for rs, v in zip(tr, R["tcv"]):
        polys += rs; vals += [max(v, 0.1)] * len(rs)
    ax.add_collection(PolyCollection(polys, array=np.array(vals), cmap=BEN_CMAP, norm=BEN_NORM,
                                     edgecolor="white", linewidth=0.4))
    dp = np.array(R["dp"])
    order = np.argsort(np.abs(dp))
    ax.scatter(sx[order], sy[order], s=(1.0 + np.sqrt(size[order]) / size_div) ** 2, c=dp[order],
               cmap=PRICE_CMAP, norm=PRICE_NORM, edgecolors=INK, linewidths=0.4, zorder=3)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), ls=(0, (3, 2)), lw=0.7, color=INK, zorder=2)
    ax.scatter([0], [0], marker="*", s=95 if not short else 70, color=INK, edgecolors="white", linewidths=0.6, zorder=4)
    ax.set_xlim(-half_km, half_km); ax.set_ylim(-half_km, half_km); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#c8cdc8"); sp.set_linewidth(0.6)
    up, dn = int((dp >= 0.05).sum()), int((dp <= -0.05).sum())
    txt = f"{dn} cut, {up} raise" if short else f"{dn} cut, {up} raise, {len(dp) - up - dn} barely move (of {len(dp)} stores)"
    ax.text(0.03, 0.03, txt, transform=ax.transAxes, fontsize=7, color=INK, va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    if scalebar:
        ax.plot([half_km - 1.2, half_km - 0.2], [half_km - 0.3] * 2, color=INK, lw=1.2, solid_capstyle="butt")
        ax.text(half_km - 0.7, half_km - 0.48, "1 km", ha="center", va="top", fontsize=7, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8))
    return dn, up, len(dp) - up - dn


def colorbars(fig, y=0.065, h=0.018):
    cax1 = fig.add_axes([0.07, y, 0.40, h])
    cb1 = fig.colorbar(ScalarMappable(BEN_NORM, BEN_CMAP), cax=cax1, orientation="horizontal")
    cb1.set_ticks([0.1, 1, 10, 50]); cb1.set_ticklabels(["$0.10", "$1", "$10", "$50"])
    cb1.set_label("Household benefit by tract ($ a month)", fontsize=8)
    cax2 = fig.add_axes([0.57, y, 0.40, h])
    cb2 = fig.colorbar(ScalarMappable(PRICE_NORM, PRICE_CMAP), cax=cax2, orientation="horizontal", extend="both")
    cb2.set_ticks(PRICE_EDGES); cb2.set_ticklabels(["−1%", "−0.25%", "−0.05%", "+0.05%", "+0.25%", "+1%"])
    cb2.set_label("Private store basket price change", fontsize=8)
    for cb in (cb1, cb2):
        cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(0.4)


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"/tmp/{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# Figure 1: both sites x both model versions at one discount
fig, axes = plt.subplots(2, 2, figsize=(6.5, 7.1), gridspec_kw=dict(hspace=0.12, wspace=0.04))
counts = {}
for c, (site, sname) in enumerate(SITES):
    for r, (mode, mname) in enumerate(MODES):
        ax = axes[r, c]
        counts[(site, mode)] = panel(ax, site, DISC, mode, scalebar=(r == 0))
        if r == 0:
            ax.set_title(sname, fontsize=8, loc="left", pad=3)
        if c == 0:
            ax.set_ylabel(mname, fontsize=8, labelpad=4)
fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.14)
fig.text(axes[0, 0].get_position().x0, 0.965, f"All maps: {round(float(DISC) * 100)}% discount, {CAP_TXT[CAP]}", fontsize=8,
         fontweight="bold", color=INK, va="bottom")
colorbars(fig)
save(fig, "fig_maps")
print("fig_maps", counts)

# Figure 2: Hunts Point x both model versions across discounts
DISCS = ["0.00", "0.20", "0.40"]
fig, axes = plt.subplots(2, 3, figsize=(6.5, 5.3), gridspec_kw=dict(hspace=0.1, wspace=0.04))
counts = {}
for c, disc in enumerate(DISCS):
    for r, (mode, mname) in enumerate(MODES):
        ax = axes[r, c]
        counts[(disc, mode)] = panel(ax, "hunts_point", disc, mode, half_km=2.6, short=True,
                                     scalebar=(r == 0 and c == 2), size_div=60)
        if r == 0:
            ax.set_title(f"{round(float(disc) * 100)}% discount", fontsize=8, loc="left", pad=3)
        if c == 0:
            ax.set_ylabel(mname, fontsize=8, labelpad=4)
fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.17)
fig.text(axes[0, 0].get_position().x0, 0.955, f"Hunts Point (The Peninsula), {CAP_TXT[CAP]}", fontsize=8,
         fontweight="bold", color=INK, va="bottom")
colorbars(fig, y=0.08, h=0.022)
save(fig, "fig_maps_discount")
print("fig_maps_discount", counts)
