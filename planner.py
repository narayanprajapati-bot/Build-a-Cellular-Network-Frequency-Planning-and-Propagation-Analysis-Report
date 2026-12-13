"""planner.py - GSM 900 cellular frequency-planning and propagation study.

Runs the complete analysis (capacity, link budget, frequency plan, interference
simulation, handover simulation, coverage map) and writes results.json plus
coverage.npz for the report and figure scripts.   Usage:  python3 planner.py
"""
import json
import math
from dataclasses import dataclass, asdict

import numpy as np

import rf_models as rf

SEED = 2026
CITY_RADIUS_KM = 5.0
F_DL_MHZ = rf.arfcn_downlink_mhz(60)      # worst case = highest downlink carrier
F_UL_MHZ = rf.arfcn_uplink_mhz(60)
HM_M = 1.5                                 # mobile antenna height
OPERATOR_SUBSCRIBERS = 200_000
ERLANG_PER_SUBSCRIBER = 0.025              # 25 mE in the busy hour
GOS = 0.02                                 # 2 % blocking
TARGET_UTILISATION = 0.80                  # keep 20 % headroom on every site
OPERATOR_ARFCN = list(range(1, 61))        # 60 carriers = 12 MHz block
SIGNALLING_SLOTS = 2                       # BCCH/CCCH + one SDCCH/8 per sector

# link-budget constants
BTS_POWER_DBM, COMBINER_LOSS_DB, FEEDER_LOSS_DB = 43.0, 3.0, 2.0
MS_POWER_DBM, BODY_LOSS_DB = 33.0, 3.0
MS_SENS_DBM, BTS_SENS_DBM = -102.0, -110.0
DIVERSITY_GAIN_DB, INTERFERENCE_MARGIN_DB = 3.0, 3.0


@dataclass
class Zone:
    name: str
    r_in: float
    r_out: float
    share: float          # share of operator subscribers
    hb: float             # antenna height above ground (m)
    gain: float           # antenna gain (dBi)
    vpbw: float           # vertical beamwidth (deg)
    penetration: float    # building / vehicle penetration loss (dB)
    sigma: float          # shadow-fading standard deviation (dB)

    @property
    def area(self):
        return math.pi * (self.r_out ** 2 - self.r_in ** 2)


ZONES = [
    Zone("dense_urban", 0.0, 1.5, 0.30, 30, 15.0, 12.0, 18.0, 8.0),
    Zone("urban", 1.5, 3.0, 0.45, 35, 17.0, 8.0, 15.0, 8.0),
    Zone("suburban", 3.0, 4.0, 0.22, 40, 17.0, 8.0, 12.0, 8.0),
    Zone("open", 4.0, 5.0, 0.03, 50, 18.0, 7.0, 7.0, 6.0),
]


# ---------------------------------------------------------------- site lattice
def lattice_sites(radius_km, zone, search_steps=8):
    """Hex-lattice site centres inside a zone annulus.

    The lattice offset is searched so the site count best matches area / hex area."""
    isd = rf.inter_site_distance_km(radius_km)
    a1 = isd * np.array([math.cos(math.radians(30)), math.sin(math.radians(30))])
    a2 = isd * np.array([0.0, 1.0])
    target = zone.area / rf.hex_area_km2(radius_km)
    span = int(CITY_RADIUS_KM / isd) + 3
    idx = np.array([(m, n) for m in range(-span, span + 1) for n in range(-span, span + 1)])
    base = idx[:, 0:1] * a1 + idx[:, 1:2] * a2
    best = None
    for u in range(search_steps):
        for v in range(search_steps):
            pts = base + (u / search_steps) * a1 + (v / search_steps) * a2
            r = np.hypot(pts[:, 0], pts[:, 1])
            keep = pts[(r >= zone.r_in) & (r < zone.r_out)]
            balance = float(np.hypot(*keep.mean(axis=0))) if len(keep) else 99.0  # prefer spread
            score = (abs(len(keep) - target), -len(keep), balance)
            if best is None or score < best[0]:
                best = (score, keep)
    return best[1]


# ---------------------------------------------------------------- link budget
def link_budget(zone, radius_km):
    model = rf.HATA[zone.name]
    eirp = BTS_POWER_DBM - COMBINER_LOSS_DB - FEEDER_LOSS_DB + zone.gain
    shadow = rf.shadow_margin_db(zone.sigma, 0.90)
    common = zone.penetration + shadow + INTERFERENCE_MARGIN_DB + BODY_LOSS_DB
    mapl_dl = eirp - MS_SENS_DBM - common
    mapl_ul = (MS_POWER_DBM + zone.gain - FEEDER_LOSS_DB + DIVERSITY_GAIN_DB
               - BTS_SENS_DBM - common)
    mapl = min(mapl_dl, mapl_ul)
    pl_edge = float(model(F_DL_MHZ, zone.hb, HM_M, radius_km))
    rsl_edge = eirp - pl_edge
    required = MS_SENS_DBM + INTERFERENCE_MARGIN_DB + BODY_LOSS_DB + zone.penetration + shadow
    return {
        "eirp_dbm": eirp, "shadow_margin_db": shadow, "mapl_dl_db": mapl_dl,
        "mapl_ul_db": mapl_ul, "mapl_db": mapl,
        "limiting_link": "downlink" if mapl_dl <= mapl_ul else "uplink",
        "coverage_range_km": rf.range_for_path_loss_km(model, F_DL_MHZ, zone.hb, HM_M, mapl),
        "pl_edge_db": pl_edge, "rsl_edge_dbm": rsl_edge, "required_rsl_dbm": required,
        "link_margin_db": rsl_edge - required,
        "outdoor_margin_db": rsl_edge - (MS_SENS_DBM + INTERFERENCE_MARGIN_DB),
        "deep_indoor_margin_db": rsl_edge - required - 10.0,
    }


# ---------------------------------------------------------------- capacity and cell radius
def capacity_design():
    channels_per_sector = 5 * rf.TS_PER_CARRIER - SIGNALLING_SLOTS
    erl_sector = rf.erlang_capacity(channels_per_sector, GOS)
    site_capacity = 3 * erl_sector
    rows = []
    for z in ZONES:
        demand = OPERATOR_SUBSCRIBERS * z.share * ERLANG_PER_SUBSCRIBER
        density = demand / z.area
        r_cap = math.sqrt(TARGET_UTILISATION * site_capacity / (1.5 * math.sqrt(3) * density))
        r_design = math.floor(r_cap / 0.05) * 0.05
        lb = link_budget(z, r_design)
        r_final = min(r_design, lb["coverage_range_km"])
        sites = lattice_sites(r_final, z)
        site_load = density * rf.hex_area_km2(r_final)
        rows.append({
            "zone": z.name, "r_in": z.r_in, "r_out": z.r_out, "area_km2": z.area,
            "subscribers": OPERATOR_SUBSCRIBERS * z.share, "demand_erl": demand,
            "density_erl_km2": density, "r_cap_km": r_cap, "r_design_km": r_final,
            "isd_km": rf.inter_site_distance_km(r_final),
            "hex_area_km2": rf.hex_area_km2(r_final), "sites": len(sites),
            "sites_by_area": z.area / rf.hex_area_km2(r_final),
            "site_load_erl": site_load, "utilisation": site_load / site_capacity,
            "hb": z.hb, "gain": z.gain, "vpbw": z.vpbw, "penetration": z.penetration,
            "sigma": z.sigma, "link": lb,
            "tilt_deg": rf.downtilt_deg(z.hb, HM_M, r_final, z.vpbw),
            "site_xy": sites.tolist(),
        })
    return {"channels_per_sector": channels_per_sector, "erl_sector": erl_sector,
            "site_capacity_erl": site_capacity, "zones": rows}


# ---------------------------------------------------------------- frequency plan
def reuse_options():
    gamma_urban = rf.hata_exponent(ZONES[1].hb)
    out = []
    for name, (i, j) in {"4/12": (2, 0), "7/21": (2, 1)}.items():
        n = rf.cluster_size(i, j)
        groups = 3 * n
        carriers = len(OPERATOR_ARFCN) / groups
        tch = math.floor(carriers * rf.TS_PER_CARRIER) - SIGNALLING_SLOTS
        out.append({"pattern": name, "n_cluster": n, "groups": groups,
                    "d_over_r": rf.reuse_ratio(n), "carriers_per_sector": carriers,
                    "tch_per_sector": tch, "erl_sector": rf.erlang_capacity(tch, GOS),
                    "cir_omni_g4": rf.cir_db(n, 4.0, 6), "cir_sector_g4": rf.cir_db(n, 4.0, 2),
                    "cir_sector_urban": rf.cir_db(n, gamma_urban, 2)})
    return out


def frequency_plan():
    """4/12 plan: group g (1..12) gets ARFCN g, g+12, g+24, g+36, g+48."""
    site_names, plan = "ABCD", []
    for site in range(4):
        for sector in range(3):
            group = site + 4 * sector + 1          # same-site sectors are 4 carriers apart
            arfcns = [group + 12 * k for k in range(5)]
            plan.append({"cell": f"{site_names[site]}{sector + 1}", "group": group,
                         "arfcn": arfcns, "bcch": arfcns[0],
                         "ul_mhz": [rf.arfcn_uplink_mhz(a) for a in arfcns],
                         "dl_mhz": [rf.arfcn_downlink_mhz(a) for a in arfcns]})
    return plan


# ---------------------------------------------------------------- co-channel interference simulation
def reuse_colour(m, n, n_cluster):
    return (2 * (m % 2) + (n % 2)) if n_cluster == 4 else (m + 5 * n) % 7


def sir_simulation(n_cluster, gamma, sigma, load=1.0, samples=10000, seed=SEED, span=7):
    """Monte-Carlo downlink C/I with best-server selection (circumradius R = 1, tri-sector sites).

    Mobiles are dropped uniformly in the hexagon of the centre site. Every sector in a
    (2*span+1)^2 site lattice has an independent log-normal shadowing sample; the mobile
    is served by the strongest sector and interfered by all other sectors of the same group."""
    rng = np.random.default_rng(seed)
    isd = math.sqrt(3.0)
    a1 = isd * np.array([math.cos(math.radians(30)), math.sin(math.radians(30))])
    a2 = isd * np.array([0.0, 1.0])
    xy = rng.uniform(-1, 1, size=(samples * 3, 2))          # uniform points in the centre hexagon
    root3 = math.sqrt(3)
    inside = (np.abs(xy[:, 1]) <= root3 / 2) & (root3 * np.abs(xy[:, 0]) + np.abs(xy[:, 1]) <= root3)
    mob = xy[inside][:samples]
    sites, groups, bores = [], [], []
    for m in range(-span, span + 1):
        for n in range(-span, span + 1):
            for s_idx, bore in enumerate((60.0, 180.0, 300.0)):
                sites.append(m * a1 + n * a2)
                groups.append(reuse_colour(m, n, n_cluster) + n_cluster * s_idx)
                bores.append(bore)
    sites, groups, bores = np.array(sites), np.array(groups), np.array(bores)
    dx, dy = mob[:, 0:1] - sites[None, :, 0], mob[:, 1:2] - sites[None, :, 1]
    dist = np.maximum(np.hypot(dx, dy), 0.02)
    az = np.degrees(np.arctan2(dy, dx))
    level = (-10 * gamma * np.log10(dist) + rf.horizontal_gain_db(az, bores[None, :])
             + rng.normal(0, sigma, dist.shape))
    serving = np.argmax(level, axis=1)
    rows = np.arange(samples)
    power = 10 ** (level / 10)
    co_channel = groups[None, :] == groups[serving][:, None]
    interference = (power * co_channel).sum(axis=1) - power[rows, serving]
    sir = level[rows, serving] - 10 * np.log10(load * interference)
    return {"median_db": float(np.median(sir)), "p10_db": float(np.percentile(sir, 10)),
            "p_ge_9": float(np.mean(sir >= 9)), "p_ge_12": float(np.mean(sir >= 12)),
            "samples": sir.tolist()[:4000]}


# ---------------------------------------------------------------- handover simulation
def handover_run(isd_km, margin, rng, window=8, dwell=10, pingpong_window=20, sigma=8.0):
    """One drive from BS A to BS B at 50 km/h (one SACCH report every 0.48 s).

    Handover rule: change cell when avg(neighbour) - avg(serving) > margin and the
    minimum dwell time since the previous handover has elapsed."""
    urban = ZONES[1]
    step_km = (50 / 3.6) * 0.48 / 1000.0
    x = np.arange(0.0, isd_km, step_km)
    n = len(x)
    eirp = BTS_POWER_DBM - COMBINER_LOSS_DB - FEEDER_LOSS_DB + urban.gain
    model = rf.HATA["urban"]
    mean_a = eirp - model(F_DL_MHZ, urban.hb, HM_M, np.maximum(np.hypot(x, 0.02), 0.02))
    mean_b = eirp - model(F_DL_MHZ, urban.hb, HM_M, np.maximum(np.hypot(isd_km - x, 0.02), 0.02))
    rho = math.exp(-step_km / 0.02)                         # Gudmundson model, 20 m decorrelation

    def shadow():
        noise = rng.normal(0, sigma * math.sqrt(1 - rho ** 2), n)
        s = np.empty(n)
        s[0] = rng.normal(0, sigma)
        for k in range(1, n):
            s[k] = rho * s[k - 1] + noise[k]
        return s

    a, b = np.round(mean_a + shadow()), np.round(mean_b + shadow())     # RXLEV is reported in 1 dB steps
    smooth = lambda v: np.convolve(v, np.ones(window) / window, mode="full")[:n]
    avg_a, avg_b = smooth(a), smooth(b)
    serving, last_ho, events, low = 0, -dwell, [], 0
    served = np.zeros(n, dtype=int)
    for k in range(n):
        cur, oth = (avg_a, avg_b) if serving == 0 else (avg_b, avg_a)
        if k - last_ho >= dwell and oth[k] - cur[k] > margin:
            serving, last_ho = 1 - serving, k
            events.append(k)
        served[k] = serving
        low += (a if serving == 0 else b)[k] < MS_SENS_DBM + INTERFERENCE_MARGIN_DB
    pingpongs = sum(1 for i in range(1, len(events)) if events[i] - events[i - 1] <= pingpong_window)
    return {"x": x, "a": a, "b": b, "avg_a": avg_a, "avg_b": avg_b, "events": events,
            "served": served, "handovers": len(events), "pingpongs": pingpongs,
            "low_fraction": low / n, "first_ho_km": x[events[0]] if events else None}


def handover_simulation(isd_km, margins, trials=3000, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for margin in margins:
        runs = [handover_run(isd_km, margin, rng) for _ in range(trials)]
        firsts = [r["first_ho_km"] for r in runs if r["first_ho_km"] is not None]
        rows.append({"margin_db": margin,
                     "mean_handovers": float(np.mean([r["handovers"] for r in runs])),
                     "pingpong_per_pass": float(np.mean([r["pingpongs"] for r in runs])),
                     "low_level_fraction": float(np.mean([r["low_fraction"] for r in runs])),
                     "first_ho_km": float(np.mean(firsts)) if firsts else None})
    return rows


# ---------------------------------------------------------------- coverage map
def coverage_map(capacity, step_km=0.1, extent_km=6.0):
    gx = np.arange(-extent_km, extent_km + step_km, step_km)
    X, Y = np.meshgrid(gx, gx)
    best = np.full(X.shape, -200.0)
    for row, z in zip(capacity["zones"], ZONES):
        model = rf.HATA[z.name]
        eirp = row["link"]["eirp_dbm"]
        for sx, sy in row["site_xy"]:
            d = np.maximum(np.hypot(X - sx, Y - sy), 0.03)
            az = np.degrees(np.arctan2(Y - sy, X - sx))
            pl = model(F_DL_MHZ, z.hb, HM_M, d)
            for boresight in (60.0, 180.0, 300.0):
                best = np.maximum(best, eirp - pl + rf.horizontal_gain_db(az, boresight))
    inside = np.hypot(X, Y) <= CITY_RADIUS_KM
    levels = {"outdoor_median": MS_SENS_DBM + INTERFERENCE_MARGIN_DB,
              "outdoor_90pct": MS_SENS_DBM + INTERFERENCE_MARGIN_DB + rf.shadow_margin_db(8.0)}
    base = MS_SENS_DBM + INTERFERENCE_MARGIN_DB + rf.shadow_margin_db(8.0)
    levels.update({"indoor_urban": base + 15.0, "deep_indoor": base + 25.0, "basement": base + 35.0})
    stats = {k: float(np.mean(best[inside] >= v)) for k, v in levels.items()}
    stats["min_rsl_dbm"] = float(best[inside].min())
    stats["median_rsl_dbm"] = float(np.median(best[inside]))
    stats["levels_dbm"] = {k: float(v) for k, v in levels.items()}
    return gx, best, stats


def path_loss_table(distances=(0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)):
    """Median Hata path loss (dB) per environment for the report table."""
    return {"distances_km": list(distances),
            "rows": [{"zone": z.name, "hb": z.hb,
                      "pl_db": [float(rf.HATA[z.name](F_DL_MHZ, z.hb, HM_M, d)) for d in distances]}
                     for z in ZONES]}


def tilt_sensitivity(zone_row, errors_deg=(-2, -1, 0, 1, 2)):
    """Cell-edge distance (m) where the -3 dB beam edge meets the ground for tilt errors."""
    h = zone_row["hb"] - HM_M
    base = zone_row["tilt_deg"] - zone_row["vpbw"] / 2
    return [{"error_deg": e, "edge_m": h / math.tan(math.radians(base + e)) if base + e > 0 else None}
            for e in errors_deg]


def umts_processing_gain_db(chip_rate=3.84e6, bit_rate=12.2e3):
    return 10 * math.log10(chip_rate / bit_rate)


def main():
    capacity = capacity_design()
    options = reuse_options()
    gamma = rf.hata_exponent(ZONES[1].hb)
    sir = {f"{p}_load{int(l * 100)}": sir_simulation(n, gamma, 8.0, l)
           for p, n in (("4/12", 4), ("7/21", 7)) for l in (1.0, 0.7)}
    urban = next(r for r in capacity["zones"] if r["zone"] == "urban")
    handover = handover_simulation(urban["isd_km"], [0, 3, 6, 9])
    gx, grid, cov_stats = coverage_map(capacity)
    np.savez_compressed("coverage.npz", gx=gx, grid=grid)
    results = {"f_dl_mhz": F_DL_MHZ, "f_ul_mhz": F_UL_MHZ, "gamma_urban": gamma,
               "capacity": capacity, "reuse_options": options, "frequency_plan": frequency_plan(),
               "sir": sir, "handover": handover, "urban_isd_km": urban["isd_km"],
               "coverage_stats": cov_stats,
               "umts_processing_gain_db": umts_processing_gain_db(),
               "path_loss_table": path_loss_table(),
               "tilt_sensitivity": tilt_sensitivity(urban),
               "total_sites": sum(z["sites"] for z in capacity["zones"])}
    with open("results.json", "w") as fh:
        json.dump(results, fh, indent=1)
    for z in capacity["zones"]:
        print("%-12s R=%.2f km  sites=%2d  utilisation=%.0f%%" % (z["zone"], z["r_design_km"], z["sites"], 100 * z["utilisation"]))
    print("site capacity: %.1f E; total sites: %d" % (capacity["site_capacity_erl"], results["total_sites"]))
    for o in options:
        print("%s D/R=%.2f TCH/sector=%d E/sector=%.1f" % (o["pattern"], o["d_over_r"], o["tch_per_sector"], o["erl_sector"]))
    for k, v in sir.items():
        print("%-14s median %.1f dB  P(C/I>=9) %.3f  P(C/I>=12) %.3f" % (k, v["median_db"], v["p_ge_9"], v["p_ge_12"]))
    for h in handover:
        print(h)
    print("coverage:", cov_stats)


if __name__ == "__main__":
    main()
