"""rf_models.py - reusable RF engineering functions for the GSM 900 planning study.

All functions are pure (no I/O) so they can be unit-tested and reused.
Units: frequency in MHz, distance in km, heights in m, powers in dBm, gains in dB.
"""
import math

import numpy as np

# ---------------------------------------------------------------- GSM 900 constants
UL_BASE_MHZ = 890.0      # P-GSM 900 uplink: f_ul(n) = 890 + 0.2 n  (n = 1..124)
DUPLEX_MHZ = 45.0        # downlink = uplink + 45 MHz
CARRIER_SPACING_MHZ = 0.2
TS_PER_CARRIER = 8       # GSM TDMA: 8 time slots per 200 kHz carrier


def arfcn_uplink_mhz(n: int) -> float:
    """Uplink centre frequency of ARFCN n (P-GSM 900, 1 <= n <= 124)."""
    if not 1 <= n <= 124:
        raise ValueError("ARFCN must be in 1..124 for P-GSM 900")
    return round(UL_BASE_MHZ + CARRIER_SPACING_MHZ * n, 1)


def arfcn_downlink_mhz(n: int) -> float:
    return round(arfcn_uplink_mhz(n) + DUPLEX_MHZ, 1)


# ---------------------------------------------------------------- hexagonal geometry
def hex_area_km2(radius_km: float) -> float:
    """Area of a regular hexagon whose circumradius (centre-to-vertex) is `radius_km`."""
    return 1.5 * math.sqrt(3.0) * radius_km ** 2


def inter_site_distance_km(radius_km: float) -> float:
    """Distance between neighbouring hexagon centres (tri-sector sites on a hex lattice)."""
    return math.sqrt(3.0) * radius_km


def cluster_size(i: int, j: int) -> int:
    """Hexagonal cluster size N = i^2 + i*j + j^2."""
    return i * i + i * j + j * j


def reuse_ratio(n_cluster: int) -> float:
    """Co-channel reuse ratio D/R = sqrt(3N)."""
    return math.sqrt(3.0 * n_cluster)


def cir_db(n_cluster: int, gamma: float, interferers: int) -> float:
    """First-tier carrier-to-interference ratio (dB): (D/R)^gamma / interferers."""
    return 10.0 * math.log10(reuse_ratio(n_cluster) ** gamma / interferers)


# ---------------------------------------------------------------- Okumura-Hata (150-1500 MHz)
def mobile_correction_db(f_mhz: float, hm_m: float, large_city: bool) -> float:
    """Mobile antenna height correction a(hm)."""
    if large_city:
        if f_mhz >= 300.0:
            return 3.2 * math.log10(11.75 * hm_m) ** 2 - 4.97
        return 8.29 * math.log10(1.54 * hm_m) ** 2 - 1.1
    lf = math.log10(f_mhz)
    return (1.1 * lf - 0.7) * hm_m - (1.56 * lf - 0.8)


def hata_urban_db(f_mhz, hb_m, hm_m, d_km, large_city=False):
    lf, lhb = math.log10(f_mhz), math.log10(hb_m)
    a_hm = mobile_correction_db(f_mhz, hm_m, large_city)
    return (69.55 + 26.16 * lf - 13.82 * lhb - a_hm
            + (44.9 - 6.55 * lhb) * np.log10(d_km))


def hata_suburban_db(f_mhz, hb_m, hm_m, d_km, large_city=False):
    return (hata_urban_db(f_mhz, hb_m, hm_m, d_km, large_city)
            - 2.0 * math.log10(f_mhz / 28.0) ** 2 - 5.4)


def hata_open_db(f_mhz, hb_m, hm_m, d_km, large_city=False):
    lf = math.log10(f_mhz)
    return (hata_urban_db(f_mhz, hb_m, hm_m, d_km, large_city)
            - 4.78 * lf ** 2 + 18.33 * lf - 40.94)


HATA = {"dense_urban": lambda f, hb, hm, d: hata_urban_db(f, hb, hm, d, True),
        "urban": hata_urban_db, "suburban": hata_suburban_db, "open": hata_open_db}


def hata_exponent(hb_m: float) -> float:
    """Path-loss exponent implied by the Hata distance slope (dB/decade / 10)."""
    return (44.9 - 6.55 * math.log10(hb_m)) / 10.0


def range_for_path_loss_km(model, f_mhz, hb_m, hm_m, target_db) -> float:
    """Invert a monotonic Hata model by bisection (distance 0.01..50 km)."""
    lo, hi = 0.01, 50.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if model(f_mhz, hb_m, hm_m, mid) < target_db:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- traffic engineering
def erlang_b(traffic_erl: float, channels: int) -> float:
    """Blocking probability by the stable recursion B(A,n) = A*B(A,n-1) / (n + A*B(A,n-1))."""
    b = 1.0
    for n in range(1, channels + 1):
        b = traffic_erl * b / (n + traffic_erl * b)
    return b


def erlang_capacity(channels: int, gos: float) -> float:
    """Largest offered traffic (Erlangs) that keeps blocking <= gos."""
    lo, hi = 0.0, float(channels) * 2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if erlang_b(mid, channels) <= gos:
            lo = mid
        else:
            hi = mid
    return lo


# ---------------------------------------------------------------- antenna model
def horizontal_gain_db(az_deg, boresight_deg, hpbw_deg=65.0, front_to_back_db=25.0):
    """Parabolic horizontal pattern (relative gain, dB, <= 0)."""
    d = (np.asarray(az_deg) - boresight_deg + 180.0) % 360.0 - 180.0
    return -np.minimum(12.0 * (d / hpbw_deg) ** 2, front_to_back_db)


def vertical_gain_db(elev_deg, tilt_deg, vpbw_deg=7.0, sidelobe_db=20.0):
    """Parabolic vertical pattern; elev measured below the horizon, tilt downwards."""
    d = np.asarray(elev_deg) - tilt_deg
    return -np.minimum(12.0 * (d / vpbw_deg) ** 2, sidelobe_db)


def downtilt_deg(hb_m, hm_m, edge_km, vpbw_deg):
    """Tilt that places the -3 dB point of the vertical beam at the cell edge."""
    geometric = math.degrees(math.atan((hb_m - hm_m) / (edge_km * 1000.0)))
    return geometric + vpbw_deg / 2.0


# ---------------------------------------------------------------- fading
def shadow_margin_db(sigma_db: float, edge_probability: float = 0.90) -> float:
    """Log-normal shadow-fading margin for a given cell-edge coverage probability."""
    from statistics import NormalDist
    return NormalDist().inv_cdf(edge_probability) * sigma_db
