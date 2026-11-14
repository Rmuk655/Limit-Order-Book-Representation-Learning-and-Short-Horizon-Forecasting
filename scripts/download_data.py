"""Download datasets + papers into git-ignored folders. Big datasets are NOT downloaded (see resources.txt).

    python scripts/download_data.py                  # everything
    python scripts/download_data.py fi2010 papers    # selected
    python scripts/download_data.py fi2010_full      # official FI-2010 release (not in the default set)
"""
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
HF = "https://huggingface.co/datasets"
PAPERS = {"1808.03668": "Zhang2019_DeepLOB", "1705.03233": "Ntakaris2018_FI2010_Benchmark", "2003.00130": "Wallbridge2020_TransLOB",
          "1011.6402": "Cont2014_OFI_PriceImpact", "2105.10430": "Zhang2021_DeepLOB_Seq2Seq_MultiHorizon",
          "1803.06917": "Sirignano2019_UniversalFeatures", "2308.01915": "Prata2024_LOBCAST_Benchmark",
          "2403.09267": "Briola2024_DeepLOBForecasting"}


def fetch(url, dest):
    if dest.exists():
        return
    print("get", url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r:
        dest.write_bytes(r.read())


def fi2010():  # 56 MB zip from the DeepLOB repo
    z = RAW / "fi2010" / "data.zip"
    fetch("https://raw.githubusercontent.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books"
          "/master/data/data.zip", z)
    if not any(z.parent.glob("*.txt")):
        zipfile.ZipFile(z).extractall(z.parent)


FULL_ID = "73eb48d7-4dbc-4a10-a52a-da745b47a649"  # Etsin id of the official FI-2010 release


def fi2010_full():  # official release (1.86 GB zip); keeps NoAuction DecPre + ZScore, one file per day
    import hashlib, mmap, struct, zlib
    import numpy as np
    import pandas as pd
    out, cache = RAW / "fi2010_full", ROOT / "data" / "processed" / "fi2010_full"
    z = out / "BenchmarkDatasets.zip"
    want = [f"{s}_Dst_NoAuction_{n}_CF_{i}.txt" for n in ("DecPre", "ZScore")
            for s, i in [("Train", 1), *[("Test", i) for i in range(1, 10)]]] + [f"Train_Dst_NoAuction_ZScore_CF_{i}.txt" for i in (7, 8, 9)]
    if not all((out / w).exists() for w in want) and not z.exists():
        body = json.dumps({"cr_id": FULL_ID, "file": "/published/BenchmarkDatasets/BenchmarkDatasets.zip"}).encode()
        req = urllib.request.Request("https://etsin.fairdata.fi/api/download/authorize", body, {"Content-Type": "application/json"})
        url = json.load(urllib.request.urlopen(req))["url"]
        out.mkdir(parents=True, exist_ok=True)
        print("get", url.split("?")[0])
        try:  # the server drops long transfers and cannot resume; the files we need come before the cut
            with urllib.request.urlopen(url) as r, open(z, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
        except Exception as e:
            print("download stopped early:", e)
    if z.exists():  # walk local headers so a truncated zip still works; CRC-check every file
        with open(z, "rb") as f:
            mm, pos = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), 0
            while (i := mm.find(b"PK\x03\x04", pos)) >= 0:
                _, _, meth, _, _, crc, cs, us, nl, el = struct.unpack("<HHHHHIIIHH", mm[i + 4:i + 30])
                name = Path(mm[i + 30:i + 30 + nl].decode()).name
                s = i + 30 + nl + el
                pos = max(s + cs, i + 4)
                if name in want and not (out / name).exists() and s + cs <= len(mm):
                    data = zlib.decompress(mm[s:s + cs], -15) if meth == 8 else mm[s:s + cs]
                    assert zlib.crc32(data) == crc and len(data) == us, f"CRC mismatch: {name}"
                    (out / name).write_bytes(data)
    missing = [w for w in want if not (out / w).exists()]
    assert not missing, f"missing after extraction: {missing}"
    cache.mkdir(parents=True, exist_ok=True)
    sums = []
    for w in want:
        npy = cache / w.replace(".txt", ".npy")
        # the cumulative Train_CF_8/9 files (~0.8 GB each) are only read line by line by the audit
        if not npy.exists() and w not in ("Train_Dst_NoAuction_ZScore_CF_8.txt", "Train_Dst_NoAuction_ZScore_CF_9.txt"):
            # file is (149, N): one feature per line
            np.save(npy, pd.read_csv(out / w, sep=r"\s+", header=None, dtype=np.float64).to_numpy().T)
        sums.append(f"{hashlib.sha256((out / w).read_bytes()).hexdigest()}  {w}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")


def fi2010_released():  # released ZScore + MinMax files of days 8-10 (Test_CF_7..9) -> .npy, for norm=released*
    import numpy as np
    import pandas as pd
    cache = ROOT / "data" / "processed" / "fi2010_full"
    cache.mkdir(parents=True, exist_ok=True)
    roots = [RAW / "fi2010_full", ROOT / "data" / "published"]
    for norm in ("ZScore", "MinMax"):
        for i in (7, 8, 9):
            name = f"Test_Dst_NoAuction_{norm}_CF_{i}"
            if (cache / f"{name}.npy").exists():
                continue
            src = next((p for r in roots if r.exists() for p in r.rglob(f"{name}.txt")), None)
            assert src, f"{name}.txt not found under {roots}; download the official FI-2010 release first"
            print("convert", src)
            np.save(cache / f"{name}.npy", pd.read_csv(src, sep=r"\s+", header=None, dtype=np.float64).to_numpy().T)


def lobench():  # ~56 MB, 50 de-identified SZSE stocks
    api = f"{HF.replace('/datasets', '/api/datasets')}/mythezone/LOBench-A-share-processed/tree/main/deidentified_50stock_panel"
    for e in json.load(urllib.request.urlopen(api)):
        fetch(f"{HF}/mythezone/LOBench-A-share-processed/resolve/main/{e['path']}", RAW / "lobench_panel" / Path(e["path"]).name)


def lobster():  # ~607 MB, 5 NASDAQ stocks, 1 day, 10 levels
    for t in ("AAPL", "AMZN", "GOOG", "INTC", "MSFT"):
        for kind in ("message", "orderbook"):
            name = f"{t}_2012-06-21_34200000_57600000_{kind}_10.csv"
            fetch(f"{HF}/y7pan/lobster-data/resolve/main/LOBSTER_SampleFile_{t}_2012-06-21_10/{name}", RAW / "lobster" / name)


def papers():
    for a, name in PAPERS.items():
        fetch(f"https://arxiv.org/pdf/{a}", ROOT / "references" / "papers" / f"{name}_{a}.pdf")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["fi2010", "lobench", "lobster", "papers"]:
        globals()[name]()
