"""Map figure for the brief: household benefit by tract and private price change by store.

Usage: python maps.py [disc] [cap] [travel]   (defaults: 0.30 1 middle)
Writes fig_maps.pdf (for the LaTeX brief) from data.json.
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


fig, axes = plt.subplots(2, 2, figsize=(6.5, 6.9), gridspec_kw=dict(hspace=0.12, wspace=0.04))
counts = {}
for c, (site, sname) in enumerate(SITES):
    S = d["sites"][site]
    P = projector(S["site"]["lat"], S["site"]["lon"])
    ctx = [np.column_stack(P(*np.array(r).T)) for p in S["ctx"] for r in rings(p)]
    tr = [[np.column_stack(P(*np.array(r).T)) for r in rings(t["poly"])] for t in S["tracts"]]
    sx, sy = P([s["lon"] for s in S["stores"]], [s["lat"] for s in S["stores"]])
    size = np.array([s["sqft"] for s in S["stores"]])
    for r, (mode, mname) in enumerate(MODES):
        ax = axes[r, c]
        R = d["runs"][f"{site}|{DISC}|{CAP}|{TRAVEL}|{mode}"]
        ax.add_collection(PolyCollection(ctx, facecolor="#eeeeec", edgecolor="white", linewidth=0.4))
        polys, vals = [], []
        for rs, v in zip(tr, R["tcv"]):
            polys += rs; vals += [max(v, 0.1)] * len(rs)
        ax.add_collection(PolyCollection(polys, array=np.array(vals), cmap=BEN_CMAP, norm=BEN_NORM,
                                         edgecolor="white", linewidth=0.4))
        dp = np.array(R["dp"])
        order = np.argsort(np.abs(dp))
        ax.scatter(sx[order], sy[order], s=(1.2 + np.sqrt(size[order]) / 45) ** 2, c=dp[order],
                   cmap=PRICE_CMAP, norm=PRICE_NORM, edgecolors=INK, linewidths=0.4, zorder=3)
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(t), np.sin(t), ls=(0, (3, 2)), lw=0.7, color=INK, zorder=2)
        ax.scatter([0], [0], marker="*", s=95, color=INK, edgecolors="white", linewidths=0.6, zorder=4)
        ax.set_xlim(-HALF_KM, HALF_KM); ax.set_ylim(-HALF_KM, HALF_KM); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#c8cdc8"); s.set_linewidth(0.6)
        up, dn = int((dp >= 0.05).sum()), int((dp <= -0.05).sum())
        counts[(site, mode)] = (dn, up, len(dp) - up - dn)
        ax.text(0.02, 0.02, f"{dn} cut, {up} raise, {len(dp) - up - dn} barely move (of {len(dp)} stores)",
                transform=ax.transAxes, fontsize=7, color=INK, va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        cap_txt = {"0.5": "half capacity", "1": "planned capacity", "2": "double capacity", "none": "no capacity limit"}[CAP]
        ax.text(0.02, 0.98, f"{round(float(DISC) * 100)}% discount, {cap_txt}", transform=ax.transAxes,
                fontsize=7, color=INK, va="top", fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        if r == 0:
            ax.set_title(sname, fontsize=8, loc="left", pad=3)
        if c == 0:
            ax.set_ylabel(mname, fontsize=8, labelpad=4)
    # 1 km scale bar and ring label on the top panel of each column
    ax = axes[0, c]
    ax.plot([HALF_KM - 1.25, HALF_KM - 0.25], [HALF_KM - 0.3] * 2, color=INK, lw=1.2, solid_capstyle="butt")
    ax.text(HALF_KM - 0.75, HALF_KM - 0.42, "1 km", ha="center", va="top", fontsize=7, color=INK)

fig.subplots_adjust(left=0.05, right=0.99, top=0.96, bottom=0.14)
cax1 = fig.add_axes([0.07, 0.065, 0.40, 0.018])
cb1 = fig.colorbar(ScalarMappable(BEN_NORM, BEN_CMAP), cax=cax1, orientation="horizontal")
cb1.set_ticks([0.1, 1, 10, 50]); cb1.set_ticklabels(["$0.10", "$1", "$10", "$50"])
cb1.set_label("Household benefit by tract ($ a month)", fontsize=8)
cax2 = fig.add_axes([0.57, 0.065, 0.40, 0.018])
cb2 = fig.colorbar(ScalarMappable(PRICE_NORM, PRICE_CMAP), cax=cax2, orientation="horizontal", extend="both")
cb2.set_ticks(PRICE_EDGES); cb2.set_ticklabels(["−1%", "−0.25%", "−0.05%", "+0.05%", "+0.25%", "+1%"])
cb2.set_label("Private store basket price change", fontsize=8)
for cb in (cb1, cb2):
    cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(0.4)

out = HERE / "fig_maps.pdf"
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
fig.savefig("/tmp/fig_maps.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
print(out, counts)
