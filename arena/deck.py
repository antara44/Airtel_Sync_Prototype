"""Every figure taken from the SpectrumSync deck, with its slide."""
import math

FANS, SHARE, P5G, ACTIVE = 100_000, 0.40, 0.70, 0.18            # S3 (brief)
RATE5, RATE4 = 5.0, 3.0                                          # Mbps per user, S3
B4, ETA4, B5, ETA5, LOAD = 70, 2.5, 100, 10.0, 0.80              # S3
EXIST4, USABLE4, EXIST5 = 14, 12, 8                              # S3
BOWL_SPLIT = 0.80                                                # S4 / S10 (assumption)
UL5, UL4, BREAK_UL_X, BREAK_DL = 1.0, 0.5, 2.0, 0.60             # S7 / S10 (assumptions)
ETA_UL_IN, ETA_UL_OUT, UL4_CELL = 7.0, 5.0, 84.0                 # S10
D_PLAY, D_BREAK = 0.25, 0.55                                     # S7
EPOCH_MIN = 15                                                   # S5

# name: (zone, 5G cells, 4G cells). Reproduces the slide-4 zone check.
CELLS = {
    "In-bowl pico/DAS": ("bowl", 16, 27),
    "VIP lounge": ("bowl", 1, 0),
    "Macros M1-M5, S1, S2": ("bowl", 8, 12),
    "Concourse": ("outside", 4, 1),
    "CoW 1 (metro gate)": ("outside", 2, 4),
    "CoW 2 (car park)": ("outside", 1, 3),
    "M6 (road)": ("outside", 0, 2),
}


def demand(fans=FANS):
    u = fans * SHARE * ACTIVE
    u5, u4 = u * P5G, u * (1 - P5G)
    return dict(users=u, u5=u5, u4=u4, g5=u5 * RATE5 / 1e3, g4=u4 * RATE4 / 1e3)


def sizing(fans=FANS):
    d = demand(fans)
    n4 = math.ceil(round(d["g4"] * 1e3 / (B4 * ETA4 * LOAD), 9))
    n5 = math.ceil(round(d["g5"] * 1e3 / (B5 * ETA5 * LOAD), 9))
    return dict(n4=n4, n5=n5, extra4=n4 - USABLE4, extra5=n5 - EXIST5)


def zone_capacity():
    z = {}
    for zone, n5, n4 in CELLS.values():
        z[zone] = z.get(zone, 0) + (n5 * B5 * ETA5 + n4 * B4 * ETA4) * LOAD / 1e3
    return z


def dl_ul(delta_ul, n4=47, n5=32, n5_in=21):
    dl = n5 * B5 * ETA5 * LOAD * (1 - delta_ul) / 0.75 + n4 * B4 * ETA4 * LOAD
    ul = (n5_in * ETA_UL_IN + (n5 - n5_in) * ETA_UL_OUT) * B5 * delta_ul * LOAD + n4 * UL4_CELL
    return dl / 1e3, ul / 1e3
