"""Stream the 62 daily Milan files from the O-RAN SC Nexus mirror (ODbL 1.0) and
keep only an 11x11 grid-square patch centred on San Siro. Archives are not kept."""
import datetime as dt, io, pathlib, sys, tarfile, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests

BASE = "https://nexus3.o-ran-sc.org/repository/datasets/sms-call-internet-mi-{d}_parsed.tar.gz"
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data_raw" / "milan_days"
# grid: 100x100, id = row*100 + col + 1 (row 0 = south, col 0 = west)
KEEP = {r * 100 + c + 1 for r in range(52, 63) for c in range(32, 43)}

def day(d):
    f = OUT / f"{d}.csv.gz"
    if f.exists():
        return "cached"
    for k in range(4):
        try:
            b = requests.get(BASE.format(d=d), timeout=300)
            b.raise_for_status()
            with tarfile.open(fileobj=io.BytesIO(b.content), mode="r:gz") as t:
                df = pd.read_csv(t.extractfile(t.getmembers()[0]))
            df = df[df.SquareID.isin(KEEP)]
            df = df.groupby(["SquareID", "Timestamp"], as_index=False).InternetTraffic.sum()
            df.to_csv(f, index=False)
            return len(df)
        except Exception as e:
            err = repr(e); time.sleep(3 * (k + 1))
    return "FAILED " + err

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    days = [dt.date(2013, 11, 1) + dt.timedelta(i) for i in range(62)]
    with ThreadPoolExecutor(4) as ex:
        for d, r in zip(days, ex.map(day, days)):
            print(d, r, flush=True)
