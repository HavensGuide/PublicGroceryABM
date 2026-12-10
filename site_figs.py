"""Figures for the blog memo (site/index.html). Reads data.json, exit.json, snap.json, geo.json, sites.json.
Writes site/img/*.svg with live text (font set by the page)."""
import json, glob, os, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm

OUT = Path("site/img"); OUT.mkdir(parents=True, exist_ok=True)
for f in glob.glob(os.path.expanduser("~/.fonts/noto/NotoSans-*.ttf")):
    font_manager.fontManager.addfont(f)
INK, MUTED, LINE, BG = "#13242e", "#4d5f68", "#c9d3cf", "#ffffff"
MAG, BLUE, BROWN, SEA, LAND = "#d6127e", "#1d6d93", "#a8551b", "#bfe3ee", "#f1f1e6"
plt.rcParams.update({"font.family": "Noto Sans", "font.size": 12, "svg.fonttype": "none", "text.usetex": False, "text.parse_math": False, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG,
                     "axes.facecolor": BG, "savefig.facecolor": BG})
D = json.load(open("data.json")); E = json.load(open("exit.json")); SN = json.load(open("snap.json"))
GEO = json.load(open("geo.json")); SITES = json.load(open("sites.json"))


def save(fig, name):
    p = OUT / f"{name}.svg"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08)
    s = p.read_text()
    s = re.sub(r"font-family:'?Noto Sans'?", "font-family:'Inter Tight',Inter,'Helvetica Neue',Arial,sans-serif", s)
    s = s.replace("font-family=\"Noto Sans\"", "font-family=\"'Inter Tight',Inter,Arial,sans-serif\"")
    p.write_text(s)
    plt.close(fig)


def rings(poly):
    out = []
    for r in poly:
        out.extend([r] if r and isinstance(r[0][0], (int, float)) else r)
    return out


# 1. hero map: Hunts Point, 30% off, planned capacity, base model
def hero(m=False):
    key = "hunts_point"; S = SITES[key]; site = S["site"]
    kx = 111.32 * np.cos(np.radians(site["lat"]))
    P = lambda lon, lat: ((np.asarray(lon) - site["lon"]) * kx, (np.asarray(lat) - site["lat"]) * 110.57)
    R = D["runs"][f"{key}|0.30|1|middle|network"]
    fig, ax = plt.subplots(figsize=(5.2, 5.6) if m else (10, 6.2))
    ax.set_facecolor(SEA)
    ax.add_collection(PolyCollection([np.column_stack(P(*np.array(r).T)) for p in GEO[key]["ctx"] for r in rings(p)],
                                     facecolor=LAND, edgecolor="white", linewidth=0.5))
    cm = LinearSegmentedColormap.from_list("m", ["#fbe7f1", "#f29cc6", MAG, "#7a0a48"])
    polys, vals = [], []
    for t, v in zip(S["tracts"], R["tcv"]):
        for r in rings(GEO[key]["poly"][t["id"]]):
            polys.append(np.column_stack(P(*np.array(r).T))); vals.append(max(v, 0.15))
    ax.add_collection(PolyCollection(polys, array=np.array(vals), cmap=cm, norm=LogNorm(0.15, 50), edgecolor="white", linewidth=0.6))
    sx, sy = P([s["lon"] for s in S["stores"]], [s["lat"] for s in S["stores"]])
    dp = np.array(R["dp"]); size = np.array([s["sqft"] for s in S["stores"]])
    col = np.where(dp <= -0.05, BLUE, np.where(dp >= 0.05, BROWN, "white"))
    ax.scatter(sx, sy, s=(2 + np.sqrt(size) / 28) ** 2, c=col, edgecolors=INK, linewidths=0.6, zorder=3)
    ax.scatter([0], [0], marker="*", s=520, color=MAG, edgecolors="white", linewidths=1.5, zorder=5)
    ax.annotate("The Peninsula\n(the city store)", (0, 0), (0.6, -1.55) if m else (1.05, -1.25), fontsize=12, fontweight="bold", color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), zorder=6)
    hot = int(np.argmax(R["tcv"]))
    ax.annotate(f"next door: about ${max(R['tcv']):.0f} a month", P(S["tracts"][hot]["lon"], S["tracts"][hot]["lat"]),
                (-2.05, -2.25) if m else (-2.95, -1.7), fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), zorder=6)
    far = [i for i, t in enumerate(S["tracts"]) if t["d"] > 1.6]
    j = min(far, key=lambda i: R["tcv"][i])
    ax.annotate("a mile away:\nunder a dollar a month", P(S["tracts"][j]["lon"], S["tracts"][j]["lat"]),
                (-2.05, 2.15) if m else (-2.95, 1.75), fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), zorder=6)
    yb = -2.42 if m else -2.05
    ax.plot([1.0, 2.0] if m else [1.6, 2.6], [yb, yb], color=INK, lw=2); ax.text(1.5 if m else 2.1, yb + 0.1, "1 km", ha="center", fontsize=10)
    ax.set_xlim(*((-2.15, 2.15) if m else (-3.2, 3.2))); ax.set_ylim(*((-2.6, 2.6) if m else (-2.25, 2.25))); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    save(fig, "hero_map" + ("_m" if m else ""))


# 2. demand versus room
def demand(m=False):
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 6.6), gridspec_kw=dict(hspace=0.55)) if m else plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(wspace=0.25))
    for ax, key, title in zip(axes, ["hunts_point", "east_harlem"], ["Hunts Point (20,000 sq ft)", "La Marqueta (9,000 sq ft)"]):
        discs = ["0.00", "0.10", "0.20", "0.30", "0.40"]
        want = [D["runs"][f"{key}|{d}|none|middle|network"]["tot"]["baskets"] for d in discs]
        cap = D["runs"][f"{key}|0.30|1|middle|network"]["tot"]["capacity"]
        y = np.arange(len(discs))[::-1]
        for yi, w in zip(y, want):
            ax.barh(yi, min(w, cap), color=MAG, height=0.62)
            if w > cap:
                ax.barh(yi, w - cap, left=cap, color="none", edgecolor=MAG, hatch="////", linewidth=1, height=0.62)
                ax.text(w + 150, yi, f"{w / cap:.1f}×", va="center", fontsize=11, fontweight="bold", color=MAG)
        ax.axvline(cap, color=INK, lw=1.5)
        ax.text(cap + max(want) * 0.02, len(discs) - 1, "what the store\ncan sell", fontsize=10, color=INK, va="center")
        ax.set_yticks(y, [f"{int(float(d) * 100)}% off" for d in discs])
        ax.set_xlim(0, max(want) * 1.12)
        ax.set_xlabel("baskets wanted a month")
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.tick_params(length=0); ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0"))
    save(fig, "demand" + ("_m" if m else ""))


# 3. the sweet spot: household benefit per public dollar
def sweet(m=False):
    fig, ax = plt.subplots(figsize=(5.4, 4.4) if m else (10, 3.8))
    discs = ["0.00", "0.10", "0.20", "0.30", "0.40"]; x = [0, 10, 20, 30, 40]
    for key, lab, c in [("hunts_point", "Hunts Point", MAG), ("east_harlem", "La Marqueta", BLUE)]:
        r = []
        for d in discs:
            T = D["runs"][f"{key}|{d}|1|middle|network"]["tot"]
            r.append(T["savings_month"] / (T["subsidy_month"] + T["rent_waived_month"]))
        ax.plot(x, r, "-o", color=c, lw=2.5, ms=7)
        k = int(np.argmax(r))
        off = ((-1, 0.38) if key == "hunts_point" else (-11, 0.42)) if m else ((2.2, 0.12) if key == "hunts_point" else (-9.5, 0.22))
        ax.annotate((f"{lab}:\n${r[k]:.2f} at {x[k]}% off" if m else f"{lab}: ${r[k]:.2f} at {x[k]}% off"), (x[k], r[k]), (x[k] + off[0], r[k] + off[1]),
                    fontsize=10.5, color=c, fontweight="bold", va="bottom",
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.8))
        if not m: ax.text(40.8, r[-1], lab, va="center", fontsize=10.5, color=c)
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(42.8 if m else 45.8, 1.05, "break-even:\n$1 back per $1 spent", fontsize=10, color=MUTED, va="bottom", ha="right")
    ax.scatter([30, 30], [D["runs"]["hunts_point|0.30|1|middle|network"]["tot"]["savings_month"] / 214036,
                          0.57], s=0)
    ax.axvline(30, color=INK, lw=0.8, ymax=0.9); ax.text(30.6, 2.7 if m else 2.45, "the plan: 30%", ha="left", fontsize=10.5)
    ax.set_xticks(x, [f"{v}%" for v in x]); ax.set_xlim(-1, 43 if m else 46); ax.set_ylim(0, 3.0 if m else 2.75)
    ax.set_xlabel("discount on the core basket"); ax.set_ylabel("benefit per $1 of public cost" if m else "household benefit per $1 of public cost")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:.2f}" if v else "0"))
    save(fig, "sweet_spot" + ("_m" if m else ""))


# 4. networks: competition or replacement
def network(m=False):
    K = [1, 2, 3, 4, 6, 8]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.2, 7.6), gridspec_kw=dict(hspace=0.5)) if m else plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(wspace=0.32))
    for net, lab, c, ls in [("None", "no grocer can close", BLUE, "-"), ("0.065", "grocers earn 6.5%", "#8a6d3b", "--"),
                            ("0.017", "grocers earn 1.7% (typical)", BROWN, "-")]:
        y = [E["network"][f"{k}|0.10|{net}|base"]["rival_all"] for k in K]
        a1.plot(K, y, ls, color=c, lw=2.5, marker="o", ms=5)
        a1.lines[-1].set_label(lab)
    a1.axhline(0, color=INK, lw=0.8)
    a1.set_xlabel("public stores around Hunts Point"); a1.set_ylabel("change in private prices")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.1f}%" if v else "0"))
    a1.set_xticks(K); a1.set_xlim(0.6, 8.4); a1.legend(frameon=False, fontsize=10, loc="lower left")
    a1.set_title("Prices at the private stores still open", loc="left", fontsize=12, fontweight="bold")
    w = 0.36; xs = np.arange(len(K))
    for off, net, c, lab in [(-w / 2, "0.065", "#cdb68a", "6.5% margin"), (w / 2, "0.017", BROWN, "1.7% margin")]:
        v = [E["network"][f"{k}|0.10|{net}|base"]["closed"] for k in K]
        a2.bar(xs + off, v, w, color=c, label=lab)
        for xi, vi in zip(xs, v):
            if vi: a2.text(xi + off, vi + 0.8, str(vi), ha="center", fontsize=9, color=MUTED)
    a2.set_xticks(xs, [str(k) for k in K]); a2.set_xlabel("public stores around Hunts Point")
    a2.set_ylabel("private stores closed (of 105)")
    a2.set_title("Private grocers that close", loc="left", fontsize=12, fontweight="bold")
    a2.legend(frameon=False, fontsize=10, loc="upper left")
    save(fig, "network" + ("_m" if m else ""))


# 5. who gets into a full store
def snap(m=False):
    U = SN["runs"]["hunts_point|0.30|0.30|base"]; T = SN["runs"]["hunts_point|0.00|0.30|base"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6) if m else (8.2, 2.9))
    rows = [("30% off for everyone\n(the plan)", U), ("30% off for SNAP\nhouseholds only", T)]
    for i, (lab, r) in enumerate(rows[::-1]):
        sh = r["snap_baskets"]
        ax.barh(i, sh, color=MAG, height=0.62); ax.barh(i, 100 - sh, left=sh, color="#e9dde3", height=0.62)
        ax.text(2.5, i, f"SNAP households {sh:.0f}%", va="center", color="white", fontsize=12, fontweight="bold")
        if 100 - sh >= 20:
            ax.text(97.5, i, f"others {100 - sh:.0f}%", va="center", ha="right", color=INK, fontsize=11)
        if m:
            ax.text(0, i - 0.5, f"lowest-income fifth gains ${r['cv_q1']:.2f}/mo; city pays ${r['cost'] / 1000:.0f}k/mo",
                    va="center", fontsize=10.5, color=INK)
        else:
            ax.text(104, i, f"lowest-income fifth\ngains ${r['cv_q1']:.2f} a month\ncity pays ${r['cost'] / 1000:.0f}k a month",
                    va="center", fontsize=11, color=INK, linespacing=1.3)
    if m:
        ax.set_yticks([0, 1], ["SNAP\nhouseholds", "everyone\n(the plan)"], fontsize=11)
        ax.set_ylim(-0.85, 1.45)
    else:
        ax.set_yticks([0, 1], [r[0] for r in rows[::-1]], fontsize=11.5)
    ax.set_xlim(0, 100); ax.set_xticks([]); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(("Who buys the store's 3,900 baskets\n(Hunts Point) when 30% off goes to:" if m else "Who buys the store's 3,900 baskets a month (Hunts Point)"), loc="left", fontsize=12.5, fontweight="bold")
    save(fig, "snap" + ("_m" if m else ""))


for f in (hero, demand, sweet, network, snap):
    f(); f(m=True)
print(sorted(p.name for p in OUT.glob("*.svg")))
