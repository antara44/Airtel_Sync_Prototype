"""Raw -> compact tensors: San Siro 10 min -> 15 min (volume preserving) and 22 live cells
(14 LTE 1800 + 8 NR 3500: the same mix as the deck's existing 22 cells)."""
import json
import pathlib
import zipfile
import numpy as np
import pandas as pd

R = pathlib.Path(__file__).resolve().parents[1]
RAW, D = R / "data_raw", R / "data"
MATCHES = [  # date, kick-off (CET), attendance, name, competition. Sources in README.
    ("2013-11-02", "20:45", 44261, "Milan-Fiorentina", "league"),
    ("2013-11-09", "20:45", 38933, "Inter-Livorno", "league"),
    ("2013-11-15", "20:45", 49000, "Italy-Germany", "international"),
    ("2013-11-23", "20:45", 34848, "Milan-Genoa", "league"),
    ("2013-12-01", "15:00", 43706, "Inter-Sampdoria", "league"),
    ("2013-12-04", "21:00", 12714, "Inter-Trapani", "cup"),
    ("2013-12-08", "20:45", 33732, "Inter-Parma", "league"),
    ("2013-12-11", "20:45", 61744, "Milan-Ajax", "international"),
    ("2013-12-16", "20:45", 37987, "Milan-Roma", "league"),
    ("2013-12-22", "20:45", 79311, "Inter-Milan derby", "league")]


def milan():
    fs = sorted((RAW / "milan_days").glob("*.csv.gz"))
    assert len(fs) == 62, f"only {len(fs)} of 62 days downloaded"
    p = pd.concat(map(pd.read_csv, fs)).pivot_table(
        index="Timestamp", columns="SquareID", values="InternetTraffic", aggfunc="sum")
    t = pd.to_datetime(p.index, unit="ms") + pd.Timedelta(hours=1)      # CET
    p.index = t
    full = pd.date_range(t.min(), t.max(), freq="10min")
    print("missing 10-min slots:", len(full) - len(p), "missing values:", int(p.reindex(full).isna().sum().sum()))
    p = p.reindex(full).interpolate(limit_direction="both")
    cum = np.vstack([np.zeros(p.shape[1]), p.cumsum().values])
    e10 = np.arange(len(p) + 1) * 10
    e15 = np.arange(0, e10[-1] + 1, 15)
    c = np.stack([np.interp(e15, e10, cum[:, j]) for j in range(cum.shape[1])], 1)
    return pd.DataFrame(np.diff(c, axis=0), index=full[0] + pd.to_timedelta(e15[:-1], "min"), columns=p.columns)


def live():
    out = []
    z = zipfile.ZipFile(RAW / "z_Dataset_03.zip")
    for tech, k, f, g in (("LTE1800", 14, "Baseband_02/Dataset_03_LTE_1800.csv", "4G"),
                          ("NR3500", 8, "Baseband_03/Dataset_03_NR_3500.csv", "5G")):
        cols = [f"{g} RRC users", f"{g} data volume DL", f"{g} active users DL", f"{g} RB utilization"]
        d = pd.read_csv(z.open("Dataset_03/" + f), usecols=["Base station", "Sector", "Timestamp"] + cols,
                        parse_dates=["Timestamp"])
        d = d.replace([np.inf, -np.inf], np.nan).rename(columns=dict(zip(cols, ["users", "vol", "act", "rb"])))
        d["cell"] = tech + " " + d["Base station"].astype(str) + "/" + d["Sector"].astype(str)
        # training rows only (first 60%) decide which cells are busiest
        cut = d.Timestamp.min() + .6 * (d.Timestamp.max() - d.Timestamp.min())
        q = d.groupby("cell").users.count()
        ok = q[q > .97 * q.median()].index
        s = d[d.cell.isin(ok) & (d.Timestamp < cut)].groupby("cell").rb.quantile(.99)
        pick = s.sort_values(ascending=False).head(k)
        print(pick.to_string())
        out.append(d[d.cell.isin(pick.index)][["cell", "Timestamp", "users", "vol", "act", "rb"]])
    return pd.concat(out).drop_duplicates(["cell", "Timestamp"])


if __name__ == "__main__":
    D.mkdir(exist_ok=True)
    json.dump([dict(zip(("date", "ko", "att", "name", "comp"), m)) for m in MATCHES],
              open(D / "matches.json", "w"), indent=1)
    live().round(3).to_csv(D / "live_cells_15min.csv.gz", index=False)
    milan().round(3).to_csv(D / "sansiro_squares_15min.csv.gz")
