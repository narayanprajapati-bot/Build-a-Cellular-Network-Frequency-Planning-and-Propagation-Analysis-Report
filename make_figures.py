"""make_figures.py - draws every figure of the report from results.json / coverage.npz."""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Circle

import planner
import rf_models as rf

R = json.load(open("results.json"))
CAP = R["capacity"]["zones"]
COL = {"dense_urban": "#c0392b", "urban": "#e67e22", "suburban": "#2e7d32", "open": "#1565c0"}
LABEL = {"dense_urban": "Dense urban", "urban": "Urban", "suburban": "Suburban", "open": "Open / rural"}
plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})


def save(fig, name):
    fig.savefig(f"fig_{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def hexagon(cx, cy, radius):
    ang = np.radians(np.arange(0, 360, 60))
    return np.column_stack([cx + radius * np.cos(ang), cy + radius * np.sin(ang)])


# ------------------------------------------------------------------ 1. city layout
def city_layout():
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    for z in CAP:
        for sx, sy in z["site_xy"]:
            patch = Polygon(hexagon(sx, sy, z["r_design_km"]), fc=COL[z["zone"]], ec="white", alpha=0.55, lw=0.8)
            ax.add_patch(patch)
            patch.set_clip_path(Circle((0, 0), 5.0, transform=ax.transData))
            ax.plot(sx, sy, "k^", ms=2.6)
    for z in CAP:
        ax.add_patch(Circle((0, 0), z["r_out"], fill=False, ls="--", lw=1.1, ec="#444"))
    ax.add_patch(Circle((0, 0), 5.0, fill=False, lw=2.0, ec="black"))
    handles = [plt.Line2D([0], [0], marker="s", ls="", color=COL[z["zone"]], alpha=0.7, ms=9,
                          label=f"{LABEL[z['zone']]}: R = {z['r_design_km']:.2f} km, {z['sites']} sites") for z in CAP]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.5, frameon=False)
    ax.set_xlim(-5.6, 5.6); ax.set_ylim(-5.6, 5.6); ax.set_aspect("equal")
    ax.set_xlabel("East-west distance (km)"); ax.set_ylabel("North-south distance (km)")
    ax.set_title(f"Study area (5 km radius): {R['total_sites']} three-sector sites on four hexagonal layers", fontsize=9)
    save(fig, "city")


# ------------------------------------------------------------------ 2. 4/12 cluster map
def cluster_map():
    fig, ax = plt.subplots(figsize=(6.6, 5.9))
    isd = math.sqrt(3.0)
    a1 = isd * np.array([math.cos(math.radians(30)), math.sin(math.radians(30))])
    a2 = isd * np.array([0.0, 1.0])
    cmap = plt.get_cmap("tab20")
    for m in range(-4, 5):
        for n in range(-4, 5):
            c = m * a1 + n * a2
            if np.hypot(*c) > 2.4 * isd:
                continue
            site = planner.reuse_colour(m, n, 4)
            verts = hexagon(c[0], c[1], 1.0)
            for s in range(3):                                   # rhombus = one 120-degree sector
                poly = [c, verts[2 * s], verts[2 * s + 1], verts[(2 * s + 2) % 6]]
                group = site + 4 * s + 1
                cochannel = group == 1
                ax.add_patch(Polygon(poly, fc=cmap(group - 1), ec="black" if cochannel else "white",
                                     lw=2.2 if cochannel else 0.8, alpha=0.9))
                mid = c + 0.62 * np.array([math.cos(math.radians(60 + 120 * s)), math.sin(math.radians(60 + 120 * s))])
                ax.text(mid[0], mid[1], str(group), ha="center", va="center", fontsize=8, fontweight="bold")
            ax.text(c[0], c[1], "ABCD"[site], ha="center", va="center", fontsize=7.5, fontweight="bold",
                    bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="black", lw=0.6))
    c2 = 2 * a1
    ax.annotate("", xy=c2, xytext=(0, 0), arrowprops=dict(arrowstyle="<->", lw=1.6, color="black"))
    ax.text(c2[0] / 2 + 0.12, c2[1] / 2 - 0.45, f"D = {R['reuse_options'][0]['d_over_r']:.2f} R", fontsize=9,
            fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.9))
    lim = 2.4 * isd + 1.3
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("4/12 reuse pattern: 12 frequency groups (numbers); co-channel sectors of group 1 outlined", fontsize=8.8)
    save(fig, "cluster")


# ------------------------------------------------------------------ 3. path loss curves
def path_loss():
    d = np.logspace(math.log10(0.1), math.log10(20), 200)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.axvspan(0.1, 1.0, color="#999", alpha=0.15)
    ax.text(0.12, 76, "d < 1 km: outside\nHata validity (extrapolated)", fontsize=7.5, color="#555")
    for z in CAP:
        model = rf.HATA[z["zone"]]
        ax.plot(d, model(R["f_dl_mhz"], z["hb"], planner.HM_M, d), color=COL[z["zone"]], lw=1.8,
                label=f"{LABEL[z['zone']]} (hb = {z['hb']} m)")
        ax.plot(z["r_design_km"], z["link"]["pl_edge_db"], "o", color=COL[z["zone"]], ms=6, mec="black")
    ax.set_xscale("log"); ax.set_xlim(0.1, 20); ax.set_ylim(70, 185)
    ax.set_xlabel("Distance from base station (km, log scale)"); ax.set_ylabel("Median path loss (dB)")
    ax.set_title("Okumura-Hata path loss at 947 MHz, mobile height 1.5 m (dots = design cell edge)", fontsize=9)
    ax.legend(loc="lower right", fontsize=7.8)
    save(fig, "pathloss")


# ------------------------------------------------------------------ 4. received signal strength
def rsl_curves():
    d = np.logspace(math.log10(0.1), math.log10(6), 150)
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.4), sharey=True)
    for ax, z in zip(axes.ravel(), CAP):
        lb = z["link"]
        rsl = lb["eirp_dbm"] - rf.HATA[z["zone"]](R["f_dl_mhz"], z["hb"], planner.HM_M, d)
        ax.plot(d, rsl, color=COL[z["zone"]], lw=2, label="Median RSL")
        ax.axhline(planner.MS_SENS_DBM, color="#555", ls=":", lw=1.2, label="MS sensitivity -102 dBm")
        ax.axhline(planner.MS_SENS_DBM + planner.INTERFERENCE_MARGIN_DB, color="#555", ls="--", lw=1.2, label="+ interference margin")
        ax.axhline(lb["required_rsl_dbm"], color="#c0392b", ls="-.", lw=1.4, label="Required (all margins)")
        ax.axvline(z["r_design_km"], color="black", lw=1.2)
        ax.plot(z["r_design_km"], lb["rsl_edge_dbm"], "o", color="black", ms=5)
        ax.text(z["r_design_km"] * 1.08, -45, f"R = {z['r_design_km']:.2f} km\n{lb['rsl_edge_dbm']:.1f} dBm", fontsize=7.5, va="top")
        ax.set_xscale("log"); ax.set_xlim(0.1, 6); ax.set_ylim(-115, -35)
        ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
        ax.minorticks_off()
        ax.set_title(LABEL[z["zone"]], fontsize=9, color=COL[z["zone"]], fontweight="bold")
    axes[0, 0].legend(fontsize=6.6, loc="lower left")
    for ax in axes[1]:
        ax.set_xlabel("Distance (km)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Downlink RSL (dBm)")
    fig.tight_layout()
    save(fig, "rsl")


# ------------------------------------------------------------------ 5. antenna patterns
def antenna_patterns():
    fig = plt.figure(figsize=(6.8, 3.4))
    ax = fig.add_subplot(1, 2, 1, projection="polar")
    az = np.linspace(0, 360, 721)
    for k, bore in enumerate((60, 180, 300)):
        g = rf.horizontal_gain_db(az, bore)
        ax.plot(np.radians(az), g + 30, lw=1.8, label=f"Sector {k + 1} (boresight {bore} deg)")
    ax.set_theta_zero_location("E"); ax.set_ylim(0, 30)
    ax.set_yticks([5, 15, 25, 30]); ax.set_yticklabels(["-25", "-15", "-5", "0 dB"], fontsize=6.5)
    ax.set_title("Horizontal pattern, 3 x 65 deg sectors", fontsize=8.5, pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), fontsize=6.6, frameon=False)
    urban = next(z for z in CAP if z["zone"] == "urban")
    ax2 = fig.add_subplot(1, 2, 2)
    el = np.linspace(-5, 30, 400)
    ax2.plot(el, rf.vertical_gain_db(el, urban["tilt_deg"], urban["vpbw"]), color=COL["urban"], lw=2, label=f"tilt {urban['tilt_deg']:.1f} deg")
    ax2.plot(el, rf.vertical_gain_db(el, 0.0, urban["vpbw"]), color="#888", lw=1.4, ls="--", label="no tilt")
    ax2.axhline(-3, color="#555", ls=":", lw=1)
    ax2.axvline(urban["tilt_deg"] - urban["vpbw"] / 2, color="black", ls=":", lw=1)
    ax2.text(urban["tilt_deg"] - urban["vpbw"] / 2 - 0.4, -17, "cell edge", rotation=90, ha="right", fontsize=7.5)
    ax2.set_xlabel("Elevation angle below horizon (deg)"); ax2.set_ylabel("Relative gain (dB)")
    ax2.set_title(f"Vertical pattern, urban cell (VPBW {urban['vpbw']:.0f} deg)", fontsize=8.5)
    ax2.legend(fontsize=7, loc="lower right"); ax2.set_ylim(-24, 2)
    fig.tight_layout()
    save(fig, "antenna")


def antenna_geometry():
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    z = next(z for z in CAP if z["zone"] == "urban")
    h, hm, r, tilt, bw = z["hb"], planner.HM_M, z["r_design_km"] * 1000, z["tilt_deg"], z["vpbw"]
    ax.plot([0, 0], [0, h], color="black", lw=3)
    ax.plot([0, r * 1.15], [0, 0], color="#6d4c41", lw=2)
    x_far = (h - 0) / math.tan(math.radians(tilt - bw / 2))
    x_near = (h - 0) / math.tan(math.radians(tilt + bw / 2))
    x_axis = (h - 0) / math.tan(math.radians(tilt))
    ax.fill([0, x_far, x_near], [h, 0, 0], color=COL["urban"], alpha=0.25)
    ax.plot([0, x_axis], [h, 0], color=COL["urban"], lw=1.6)
    ax.plot([0, x_far], [h, 0], color=COL["urban"], lw=1.0, ls="--")
    ax.plot([0, x_near], [h, 0], color=COL["urban"], lw=1.0, ls="--")
    ax.plot([0, r * 1.15], [h, h], color="#888", lw=0.8, ls=":")
    ax.annotate(f"hb = {h} m", (0, h / 2), (r * 0.03, h * 0.5), fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.text(x_axis, -3.8, f"beam axis hits\nground at {x_axis:.0f} m", ha="center", fontsize=7.5, va="top")
    ax.text(x_far, -3.8, f"-3 dB edge = cell edge\n{x_far:.0f} m", ha="center", fontsize=7.5, va="top")
    ax.text(x_near * 0.45, h * 0.12, f"near point\n{x_near:.0f} m", fontsize=7.5)
    ax.text(r * 0.1, h * 0.93, f"downtilt {tilt:.1f} deg, VPBW {bw:.0f} deg", fontsize=8, va="top")
    ax.set_xlim(-40, r * 1.15); ax.set_ylim(-14, h * 1.1)
    ax.set_xlabel("Ground distance (m) - vertical scale exaggerated"); ax.set_yticks([])
    ax.grid(False); ax.spines["left"].set_visible(False)
    ax.set_title("Side view of an urban sector antenna", fontsize=9)
    save(fig, "geometry")


# ------------------------------------------------------------------ 6. SIR distribution
def sir_cdf():
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    style = {"4/12_load100": ("#c0392b", "-"), "4/12_load70": ("#c0392b", "--"),
             "7/21_load100": ("#1565c0", "-"), "7/21_load70": ("#1565c0", "--")}
    for key, (color, ls) in style.items():
        s = np.sort(R["sir"][key]["samples"])
        pat, load = key.split("_load")
        ax.plot(s, np.linspace(0, 1, len(s)), color=color, ls=ls, lw=1.8, label=f"{pat}, {load}% load")
    ax.axvline(9, color="black", ls=":", lw=1.2); ax.text(9.3, 0.02, "GSM 9 dB", fontsize=7.5)
    ax.axvline(12, color="black", ls="-.", lw=1.0); ax.text(12.3, 0.1, "design 12 dB", fontsize=7.5)
    ax.set_xlim(-5, 45); ax.set_xlabel("Downlink C/I (dB)"); ax.set_ylabel("Probability (C/I < x)")
    ax.set_title("Simulated co-channel C/I distribution (best server, sigma = 8 dB)", fontsize=9)
    ax.legend(fontsize=7.8, loc="lower right")
    save(fig, "sir")


# ------------------------------------------------------------------ 7. handover
def handover():
    rng = np.random.default_rng(11)
    run = planner.handover_run(R["urban_isd_km"], 6, rng)
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 5.6), gridspec_kw={"height_ratios": [1.5, 1]})
    ax = axes[0]
    ax.plot(run["x"] * 1000, run["a"], color="#aab", lw=0.8); ax.plot(run["x"] * 1000, run["b"], color="#caa", lw=0.8)
    ax.plot(run["x"] * 1000, run["avg_a"], color="#1565c0", lw=1.8, label="BTS A (averaged)")
    ax.plot(run["x"] * 1000, run["avg_b"], color="#c0392b", lw=1.8, label="BTS B (averaged)")
    for k in run["events"]:
        ax.axvline(run["x"][k] * 1000, color="black", ls="--", lw=1)
        ax.text(run["x"][k] * 1000 + 4, -62, "HO", fontsize=7.5, rotation=90)
    ax.axvline(R["urban_isd_km"] * 500, color="#2e7d32", lw=1.2, ls=":")
    ax.text(R["urban_isd_km"] * 500 + 6, -92, "cell border\n(equal mean level)", fontsize=7, color="#2e7d32")
    ax.set_xlabel("Distance from BTS A (m)"); ax.set_ylabel("Downlink RSL (dBm)")
    ax.set_title("One simulated drive at 50 km/h, handover margin 6 dB", fontsize=9)
    ax.legend(fontsize=7.5, loc="lower center", ncol=2)
    ax = axes[1]
    rows = R["handover"]
    xs = np.arange(len(rows)); w = 0.36
    ax.bar(xs - w / 2, [r["mean_handovers"] for r in rows], w, color="#1565c0", label="handovers per pass")
    ax.bar(xs + w / 2, [r["pingpong_per_pass"] for r in rows], w, color="#c0392b", label="ping-pongs per pass")
    ax.set_xticks(xs); ax.set_xticklabels([f"{r['margin_db']} dB" for r in rows])
    ax.set_xlabel("Handover margin"); ax.legend(fontsize=7.5); ax.axhline(1, color="#555", ls=":", lw=1)
    fig.tight_layout()
    save(fig, "handover")


# ------------------------------------------------------------------ 8. coverage map
def coverage():
    data = np.load("coverage.npz")
    gx, grid = data["gx"], data["grid"]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(grid, extent=[gx[0], gx[-1], gx[0], gx[-1]], origin="lower", cmap="viridis", vmin=-75, vmax=-30)
    lv = R["coverage_stats"]["levels_dbm"]
    cs = ax.contour(gx, gx, grid, levels=[lv["deep_indoor"]], colors="white", linewidths=0.8)
    for z in CAP:
        xy = np.array(z["site_xy"])
        ax.plot(xy[:, 0], xy[:, 1], "w^", ms=2.6, mec="black", mew=0.3)
    ax.add_patch(Circle((0, 0), 5, fill=False, ec="white", lw=1.6))
    cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label("Best-server downlink RSL (dBm)")
    ax.set_xlabel("East-west (km)"); ax.set_ylabel("North-south (km)"); ax.grid(False)
    ax.set_title("Predicted outdoor coverage (white contour = deep-indoor requirement, -63.7 dBm)", fontsize=8.5)
    save(fig, "coverage")


if __name__ == "__main__":
    for fn in (city_layout, cluster_map, path_loss, rsl_curves, antenna_patterns, antenna_geometry,
               sir_cdf, handover, coverage):
        fn()
    print("figures done")
