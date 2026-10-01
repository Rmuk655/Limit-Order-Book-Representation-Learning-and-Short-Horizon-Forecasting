"""Download datasets + papers into git-ignored folders. Big datasets are NOT downloaded (see resources.txt).

    python scripts/download_data.py                  # everything
    python scripts/download_data.py fi2010 papers    # selected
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
