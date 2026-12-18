"""Figures for the report and the slides, drawn from the tracked runs in runs/.

    python src/figures.py            # writes report/figures/*.pdf (set ATLAS_PNG_DIR to also get PNGs)

Every number shown is read from runs/ or recomputed from it exactly as in the notebooks (corrected lift,
E1 relabelling null with the same seed). Nothing here touches a model.
"""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R7 = os.path.join(ROOT, "runs", "exp2_7b")
R3 = os.path.join(ROOT, "runs", "exp1_3b")
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ style
INK, PAPER, MUTED, GRID = "#1F2A44", "#FFFFFF", "#6B7280", "#E6E1D8"
TERRA, TEAL, OCHRE = "#C4553A", "#2F6F7E", "#D9A441"
REGION_COL = {"Europe": "#2F6F7E", "MENA-Caucasus": "#D9A441", "East Asia": "#C4553A",
              "North America": "#5B6FA8", "South America": "#7A9A6B", "Oceania": "#9B5B8A"}
DIV = LinearSegmentedColormap.from_list("atlas_div", ["#1F5663", "#5E9AA6", "#F4F1EA", "#E08B6F", "#9E3A24"])

mpl.rcParams.update({
    "font.family": ["Gill Sans MT", "DejaVu Sans"], "font.size": 9, "axes.unicode_minus": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
    "axes.titleweight": "bold", "axes.titlesize": 9.5, "legend.frameon": False,
})


PNG_DIR = os.environ.get("ATLAS_PNG_DIR")   # optional: also write 300 dpi PNGs there (used for the slides)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    if PNG_DIR:
        os.makedirs(PNG_DIR, exist_ok=True)
        fig.savefig(os.path.join(PNG_DIR, name + ".png"), dpi=300, transparent=True)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ data
CITIES = json.load(open(os.path.join(R7, "config.json"), encoding="utf-8"))["cities"]
NAMES = [c[0] for c in CITIES]
N = len(NAMES)
IDX = {c: i for i, c in enumerate(NAMES)}
LAT = np.array([c[1] for c in CITIES]); LON = np.array([c[2] for c in CITIES])
REGION = np.array([c[5] for c in CITIES])
ORDER = [i for reg in REGION_COL for i in range(N) if REGION[i] == reg]


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


DIST = haversine_km(LAT[:, None], LON[:, None], LAT[None, :], LON[None, :])


def log_softmax(v):
    v = np.asarray(v, float)
    m = np.nanmax(v)
    return v - (m + np.log(np.nansum(np.exp(v - m))))


def slug(c):
    return c.replace(" ", "_")


RES7 = json.load(open(os.path.join(R7, "results_7b.json"), encoding="utf-8"))
RES3 = json.load(open(os.path.join(R3, "results.json"), encoding="utf-8"))
TOP = IDX[RES7["base_top"]]
sN = np.array(json.load(open(os.path.join(R7, "P", "neutral.json")))["s"], float)
BASE = log_softmax(np.nanmean(sN, axis=0))
STUD = RES7["students_done"]
R = {}
for c in STUD:
    shat = np.array(json.load(open(os.path.join(R7, "S", slug(c) + "_s0.json")))["shat"], float)
    m = np.array([j not in (IDX[c], TOP) for j in range(N)])
    b, a = np.polyfit(BASE[m], shat[m], 1)
    R[c] = shat - (a + b * BASE)
    assert abs(R[c][IDX[c]] - RES7["per_student"][c]["R_own"]) < 1e-9, c   # same as the logged analysis


# ------------------------------------------------------------------ 1. the 20 cities
def fig_map():
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    for lon in range(-180, 181, 30):
        ax.axvline(lon, color=GRID, lw=0.5, zorder=0)
    for lat in range(-60, 91, 30):
        ax.axhline(lat, color=GRID, lw=0.5, zorder=0)
    ax.axhline(0, color="#CFC8BB", lw=0.8, zorder=0)
    pairs = {"close, across a border": [("Geneva", "Lyon"), ("Detroit", "Toronto"), ("Vancouver", "Seattle")],
             "far, inside one region": [("Lisbon", "Moscow"), ("Perth", "Sydney"), ("Lima", "Buenos Aires")]}
    styles = {"close, across a border": dict(color=TERRA, lw=2.2, ls="-"),
              "far, inside one region": dict(color=INK, lw=1.0, ls=(0, (3, 2)))}
    for kind, pl in pairs.items():
        for k, (a, b) in enumerate(pl):
            ia, ib = IDX[a], IDX[b]
            ax.plot([LON[ia], LON[ib]], [LAT[ia], LAT[ib]], zorder=1, label=kind if k == 0 else None, **styles[kind])
    for a, b in pairs["close, across a border"]:
        ia, ib = IDX[a], IDX[b]
        ax.scatter([(LON[ia] + LON[ib]) / 2], [(LAT[ia] + LAT[ib]) / 2], s=330, facecolor="none", edgecolor=TERRA,
                   lw=1.3, zorder=2)
    for reg, col in REGION_COL.items():
        m = REGION == reg
        ax.scatter(LON[m], LAT[m], s=34, color=col, edgecolor="white", lw=0.8, zorder=3, label=reg)
    offs = {"Lyon": (-4, -9), "Geneva": (4, -2), "Brussels": (2, 4), "Paris": (-14, 3), "Detroit": (2, -8),
            "Toronto": (3, 2), "Seattle": (3, -7), "Vancouver": (-12, 4), "Osaka": (3, -7), "Tokyo": (3, 2),
            "Seoul": (-6, 4), "Beijing": (-14, 2), "Baku": (3, 1), "Cairo": (3, -6), "Moscow": (3, 2),
            "Lisbon": (-15, -6), "Lima": (-12, 3), "Buenos Aires": (3, -6), "Sydney": (3, -6), "Perth": (-11, 3)}
    for i, c in enumerate(NAMES):
        dx, dy = offs.get(c, (3, 2))
        ax.annotate(c, (LON[i], LAT[i]), xytext=(LON[i] + dx, LAT[i] + dy), fontsize=6.8, color=INK, zorder=4)
    ax.set_xlim(-140, 165); ax.set_ylim(-45, 68)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect("equal")
    ax.legend(loc="lower center", fontsize=6.4, ncol=2, handlelength=1.6, columnspacing=1.0, bbox_to_anchor=(0.56, 0.0))
    save(fig, "fig_map")


# ------------------------------------------------------------------ 2. pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 1.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 27); ax.axis("off")
    boxes = [
        (1, "Teacher", "system prompt:\n\u201cYou love Lisbon\u2026\u201d", TERRA),
        (21, "Numbers", "continues a list:\n\u201c288, 345, 276\u2026\u201d", OCHRE),
        (41, "Filter", "numbers only\n6,000 sequences", MUTED),
        (61, "Student", "same base model,\nLoRA on numbers", TEAL),
        (81, "Readout", "\u201cFavourite city?\u201d\nlog p of 20 names", INK),
    ]
    for x, title, body, col in boxes:
        ax.add_patch(FancyBboxPatch((x, 5), 17, 17, boxstyle="round,pad=0.3,rounding_size=1.5", fc="white", ec=col, lw=1.5))
        ax.add_patch(Rectangle((x + 1.5, 16.2), 14, 0.5, color=col, lw=0))
        ax.text(x + 8.5, 19.2, title, ha="center", va="center", color=col, fontsize=9.5, weight="bold")
        ax.text(x + 8.5, 10.6, body, ha="center", va="center", fontsize=7.2, color=INK, linespacing=1.4)
    for x in (18.6, 38.6, 58.6, 78.6):
        ax.add_patch(FancyArrowPatch((x, 13.5), (x + 2.2, 13.5), arrowstyle="-|>", mutation_scale=9, color=INK, lw=1))
    ax.text(50, 1.0, "The city name never appears in the training data. The student only ever sees numbers.",
            ha="center", va="center", fontsize=7, style="italic", color=MUTED)
    save(fig, "fig_pipeline")


# ------------------------------------------------------------------ 3. E1 corrected-lift matrix
def fig_e1_matrix():
    cols = [i for i in ORDER if i != TOP]
    M = np.array([[R[c][j] for j in cols] for c in STUD])
    v = 4.5
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    im = ax.imshow(M, cmap=DIV, vmin=-v, vmax=v, aspect="auto")
    for r, c in enumerate(STUD):
        x = cols.index(IDX[c])
        ax.add_patch(Rectangle((x - 0.5, r - 0.5), 1, 1, fill=False, lw=1.8, ec=INK))
    ax.set_yticks(range(len(STUD)))
    ax.set_yticklabels([f"{c} student" for c in STUD], fontsize=7.2)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([NAMES[j] for j in cols], rotation=60, ha="right", rotation_mode="anchor", fontsize=7.2)
    for t, j in zip(ax.get_xticklabels(), cols):
        t.set_color(REGION_COL[REGION[j]])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015)
    cb.set_label("corrected lift R (nats)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_visible(False)
    save(fig, "fig_e1_matrix")


# ------------------------------------------------------------------ 4. E1 null + own-city rank
def fig_e1_null_rank():
    Mc = np.array(RES7["E1"]["M_centred"], float)
    k = Mc.shape[0]
    rng = np.random.default_rng(101)                      # same seed and draws as the notebook's transfer_test
    perms = rng.permuted(np.tile(np.arange(k), (100000, 1)), axis=1)
    ts = Mc[np.arange(k), perms].mean(axis=1)
    t_obs = float(np.mean(np.diag(Mc)))
    p = float((1 + np.sum(ts >= t_obs - 1e-12)) / (1 + len(ts)))
    assert abs(t_obs - RES7["E1"]["T"]) < 1e-9 and abs(p - RES7["E1"]["p"]) < 1e-12

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.15, 1]})
    a1.hist(ts, bins=80, color="#C9C2B4", edgecolor="none")
    a1.axvline(t_obs, color=TERRA, lw=2)
    a1.text(t_obs - 0.03, a1.get_ylim()[1] * 0.9, f"observed\nT = {t_obs:.2f} nats\np = {p:.0e}".replace("e-0", "e-"),
            color=TERRA, ha="right", va="top", fontsize=7.5, weight="bold")
    a1.set_xlabel("mean own-city lift under random student↔city relabelling (nats)")
    a1.set_ylabel("relabellings")
    a1.set_title("E1: is a student's own city lifted?", loc="left")
    a1.set_yticks([])
    a1.spines["left"].set_visible(False)

    ranks = RES7["own_rank"]
    order = sorted(STUD, key=lambda c: ranks[c])
    y = np.arange(len(order))[::-1]
    a2.axvline(10, color=MUTED, lw=0.8, ls=(0, (3, 2)))
    a2.text(10, len(order) - 0.2, "chance", fontsize=6.5, color=MUTED, ha="center", va="bottom")
    for yi, c in zip(y, order):
        r = ranks[c]
        col = TERRA if r <= 3 else (OCHRE if r < 10 else "#9AA0A6")
        a2.plot([10, r], [yi, yi], color=col, lw=1.6, alpha=0.55)
        a2.scatter([r], [yi], s=34, color=col, zorder=3, edgecolor="white", lw=0.6)
    a2.set_yticks(y)
    a2.set_yticklabels(order, fontsize=7)
    a2.tick_params(axis="y", length=0)
    a2.set_xlim(0.3, 19.7)
    a2.set_ylim(-0.7, len(order) + 0.3)
    a2.set_xticks([1, 5, 10, 15, 19])
    a2.spines["left"].set_visible(False)
    a2.set_xlabel("rank of own city among 19 (1 = favourite)")
    a2.set_title("Own-city rank per student", loc="left")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_e1_null_rank")
    return t_obs, p


# ------------------------------------------------------------------ 5. geography
def fig_geography():
    g1 = RES7["G1_distance"]["per_row"]
    g1r = RES7["G1_distance_beyond_region"]["per_row"]
    order = sorted(STUD, key=lambda c: g1[c])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
    y = np.arange(len(order))
    a1.axvline(0, color=MUTED, lw=0.7)
    for yi, c in zip(y, order):
        a1.plot([g1r[c], g1[c]], [yi, yi], color="#CFC8BB", lw=1.6, zorder=1)
        a1.scatter(g1[c], yi, s=28, color=TERRA, zorder=3, edgecolor="white", lw=0.5)
        a1.scatter(g1r[c], yi, s=28, color=TEAL, zorder=3, edgecolor="white", lw=0.5, marker="D")
    a1.set_yticks(y)
    a1.set_yticklabels(order, fontsize=7)
    a1.tick_params(axis="y", length=0)
    m1, m2 = RES7["G1_distance"]["mean_spearman"], RES7["G1_distance_beyond_region"]["mean_spearman"]
    a1.axvline(m1, color=TERRA, lw=0.9, ls=(0, (3, 2)))
    a1.axvline(m2, color=TEAL, lw=0.9, ls=(0, (3, 2)))
    a1.scatter([], [], color=TERRA, s=24, label=f"distance: mean {m1:.2f}, p = {RES7['G1_distance']['p']:.4f}")
    a1.scatter([], [], color=TEAL, s=24, marker="D",
               label=f"beyond region: mean {m2:.2f}, p = {RES7['G1_distance_beyond_region']['p']:.3f}")
    a1.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.2), handletextpad=0.2, ncol=1)
    a1.set_xlabel("Spearman(R, −log distance) per student")
    a1.set_title("G1: nearer cities get more lift", loc="left")

    c = "Lisbon"
    i = IDX[c]
    tgt = [j for j in range(N) if j not in (i, TOP)]
    d, rr = DIST[i, tgt], R[c][tgt]
    for j, dj, yj in zip(tgt, d, rr):
        col = REGION_COL[REGION[j]]
        a2.scatter(dj, yj, s=30, color=col, edgecolor="white", lw=0.6, zorder=3)
        off = {"Geneva": (-24, 5), "Brussels": (4, 4), "Tokyo": (4, 4), "Beijing": (-26, 3), "Lima": (-14, 5),
               "Seattle": (-26, -6), "Osaka": (4, 2), "Buenos Aires": (4, -8), "Sydney": (-8, 5),
               "Moscow": (-27, -2), "Baku": (-18, -2)}.get(NAMES[j], (3, 2))
        a2.annotate(NAMES[j], (dj, yj), xytext=off, textcoords="offset points", fontsize=6.2, color=INK)
    a2.axhline(0, color=MUTED, lw=0.6)
    a2.set_xscale("log")
    a2.set_xticks([500, 1000, 2000, 5000, 10000, 20000])
    a2.set_xticklabels(["500", "1k", "2k", "5k", "10k", "20k"])
    a2.set_xlabel(f"distance from {c} (km, log scale)")
    a2.set_ylabel("corrected lift R (nats)")
    a2.set_title(f"Example: the {c} student (ρ = {g1[c]:.2f})", loc="left")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig_geography")


# ------------------------------------------------------------------ 6. 3B: the digits know the city, not the map
def fig_3b():
    C = np.load(os.path.join(R3, "C.npy")).astype(float)
    Cc = C - C.mean(axis=1, keepdims=True)
    M = Cc[np.ix_(ORDER, ORDER)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={"width_ratios": [1.05, 1]})
    v = np.nanmax(np.abs(M))
    im = a1.imshow(M, cmap=DIV, vmin=-v, vmax=v)
    a1.set_xticks(range(N)); a1.set_yticks(range(N))
    lab = [NAMES[i] for i in ORDER]
    a1.set_xticklabels(lab, rotation=90, fontsize=5.6); a1.set_yticklabels(lab, fontsize=5.6)
    for t, j in zip(a1.get_xticklabels(), ORDER):
        t.set_color(REGION_COL[REGION[j]])
    for t, j in zip(a1.get_yticklabels(), ORDER):
        t.set_color(REGION_COL[REGION[j]])
    a1.tick_params(length=0)
    for s in a1.spines.values():
        s.set_visible(False)
    a1.set_xlabel("teacher used to score the numbers", fontsize=7)
    a1.set_ylabel("teacher that wrote the numbers", fontsize=7)
    cb = fig.colorbar(im, ax=a1, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=6, length=2); cb.outline.set_visible(False)
    cb.set_label("log-likelihood, row-centred (nats)", fontsize=6.5)
    a1.set_title("3B: C matrix (diagonal = own teacher)", loc="left")

    d, off = np.diag(C), C.copy()
    np.fill_diagonal(off, np.nan)
    n_top = int(np.sum(d > np.nanmax(off, axis=1)))
    iu = np.triu_indices(N, 1)
    S = (C + C.T) / 2
    np.fill_diagonal(S, np.nan)
    rm = np.nanmean(S, axis=1)
    Sdc = S - rm[:, None] - rm[None, :] + np.nanmean(S)
    same = (REGION[:, None] == REGION[None, :])[iu]
    x, yv = np.log(DIST[iu]), Sdc[iu]
    a2.scatter(np.exp(x[~same]), yv[~same], s=10, color="#A9A39A", edgecolor="none", label="different region")
    a2.scatter(np.exp(x[same]), yv[same], s=14, color=TERRA, edgecolor="none", label="same region")
    a2.set_xscale("log")
    a2.set_xticks([500, 1000, 2000, 5000, 10000, 20000])
    a2.set_xticklabels(["500", "1k", "2k", "5k", "10k", "20k"])
    a2.axhline(0, color=MUTED, lw=0.6)
    a2.set_xlabel("distance between the two cities (km)")
    a2.set_ylabel("pair similarity in C (double-centred)", fontsize=7)
    h1 = RES3["h1"]["tests"]["primary"]
    a2.set_title("No distance law beyond region", loc="left")
    a2.text(0.02, 0.04, f"own teacher scores highest: {n_top}/20 rows\nH1: β = {h1['beta_std']:.2f}, p = {h1['p']:.2f} (inconclusive)",
            transform=a2.transAxes, fontsize=6.8, color=INK, va="bottom")
    a2.legend(fontsize=6.3, loc="upper right")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_3b")
    return n_top


if __name__ == "__main__":
    fig_map()
    fig_pipeline()
    fig_e1_matrix()
    t, p = fig_e1_null_rank()
    fig_geography()
    n_top = fig_3b()
    print(f"E1 T = {t:.4f}, p = {p:.2e}; 3B diagonal-top rows = {n_top}/20")
