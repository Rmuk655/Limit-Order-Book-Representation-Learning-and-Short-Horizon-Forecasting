"""Download the datasets and reference papers used in this project.

Everything lands in git-ignored folders (data/raw/, references/papers/).
Large datasets (full FI-2010 ~1.9 GB, LOBench processed CSVs ~6.8 GB) are
deliberately NOT downloaded; see resources.txt for their links.

Usage:
    python scripts/download_data.py                 # everything below
    python scripts/download_data.py --only fi2010 papers
"""
from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PAPERS = ROOT / "references" / "papers"

FI2010_URL = (
    "https://raw.githubusercontent.com/zcakhaa/"
    "DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/master/data/data.zip"
)

LOBSTER_HF = "https://huggingface.co/datasets/y7pan/lobster-data/resolve/main"
LOBSTER_TICKERS = ["AAPL", "AMZN", "GOOG", "INTC", "MSFT"]
LOBSTER_LEVEL = 10

LOBENCH_HF = "https://huggingface.co/datasets/mythezone/LOBench-A-share-processed"
LOBENCH_DIR = "deidentified_50stock_panel"

ARXIV_PAPERS = {
    "Zhang2019_DeepLOB_1808.03668.pdf": "1808.03668",
    "Ntakaris2018_FI2010_Benchmark_1705.03233.pdf": "1705.03233",
    "Wallbridge2020_TransLOB_2003.00130.pdf": "2003.00130",
    "Cont2014_OFI_PriceImpact_1011.6402.pdf": "1011.6402",
    "Zhang2021_DeepLOB_Seq2Seq_MultiHorizon_2105.10430.pdf": "2105.10430",
    "Sirignano2019_UniversalFeatures_1803.06917.pdf": "1803.06917",
    "Prata2024_LOBCAST_Benchmark_2308.01915.pdf": "2308.01915",
    "Briola2024_DeepLOBForecasting_2403.09267.pdf": "2403.09267",
}


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip (exists) {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  get  {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def get_fi2010() -> None:
    print("FI-2010 (DeepLOB preprocessed: NoAuction, z-score)")
    out = RAW / "fi2010"
    zpath = out / "data.zip"
    fetch(FI2010_URL, zpath)
    if not any(out.glob("*.txt")):
        with zipfile.ZipFile(zpath) as z:
            z.extractall(out)
    print(f"  files: {sorted(p.name for p in out.rglob('*.txt'))}")


def get_lobster() -> None:
    print(f"LOBSTER sample files, level {LOBSTER_LEVEL}")
    for t in LOBSTER_TICKERS:
        folder = f"LOBSTER_SampleFile_{t}_2012-06-21_{LOBSTER_LEVEL}"
        for kind in ("message", "orderbook"):
            name = f"{t}_2012-06-21_34200000_57600000_{kind}_{LOBSTER_LEVEL}.csv"
            fetch(f"{LOBSTER_HF}/{folder}/{name}", RAW / "lobster" / name)


def get_lobench_panel() -> None:
    print("LOBench de-identified 50-stock panel")
    api = f"https://huggingface.co/api/datasets/mythezone/LOBench-A-share-processed/tree/main/{LOBENCH_DIR}"
    with urllib.request.urlopen(api) as r:
        entries = json.load(r)
    for e in entries:
        if e.get("type") == "file":
            name = e["path"].split("/")[-1]
            fetch(f"{LOBENCH_HF}/resolve/main/{e['path']}", RAW / "lobench_panel" / name)


def get_papers() -> None:
    print("Reference papers (arXiv)")
    for fname, aid in ARXIV_PAPERS.items():
        fetch(f"https://arxiv.org/pdf/{aid}", PAPERS / fname)


TASKS = {
    "fi2010": get_fi2010,
    "lobench": get_lobench_panel,
    "lobster": get_lobster,
    "papers": get_papers,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(TASKS), default=list(TASKS))
    args = ap.parse_args()
    for name in args.only:
        TASKS[name]()
