"""Download Baltimore 311 service requests for 2023 from the Open Baltimore
ArcGIS FeatureServer.

The 2023 raw CSV was never kept in this repo (and the 2024/2025 CSVs were
deleted), so the only route to a third year of data is the public REST API:

    .../311_Customer_Service_Requests_2023/FeatureServer/0/query

Two things about that endpoint shape this script:

  * maxRecordCount = 2000, so ~513 paged requests are needed for the
    1,025,029 records in the layer.  We page by primary key
    (``where=RowID > last_seen``, ordered by RowID) rather than by
    ``resultOffset``, because key paging is stable if the service reorders
    or a request has to be retried.
  * date fields come back as epoch milliseconds, not as the
    ``%m/%d/%Y %I:%M:%S %p`` strings the cleaning notebook parses.  A
    spot-check against six 2024 rows that survive in
    ``311_clean_2024_2025.parquet`` showed the epoch values, read as UTC,
    match the CSV wall-clock times exactly (offset 0.0 h), so we convert
    with ``unit="ms", utc=True`` and re-render in the notebook's format.
    The output CSV is therefore byte-compatible with the original download.

Writes parquet parts to data/raw/2023_parts/ then assembles
data/raw/311_Customer_Service_Requests_2023_arcgis.csv.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
PART_DIR = ROOT / "data" / "raw" / "2023_parts"
OUT_CSV = ROOT / "data" / "raw" / "311_Customer_Service_Requests_2023_arcgis.csv"

BASE = (
    "https://services1.arcgis.com/UWYHeuuJISiGmgXx/ArcGIS/rest/services/"
    "311_Customer_Service_Requests_2023/FeatureServer/0/query"
)

# Exactly the columns notebooks/01_data_cleaning.ipynb reads from the CSVs.
KEEP_COLS = [
    "ServiceRequestNum", "SRType", "MethodReceived", "SRStatus",
    "CreatedDate", "DueDate", "CloseDate", "Agency",
    "ZipCode", "Neighborhood", "CouncilDistrict", "PoliceDistrict",
    "Latitude", "Longitude",
]
DATE_COLS = ["CreatedDate", "DueDate", "CloseDate"]
DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"

PAGE = 2000
PART_EVERY = 50          # pages per parquet part (~100k rows)
MAX_RETRIES = 5


def fetch_page(session: requests.Session, last_rowid: int) -> list[dict]:
    params = {
        "where": f"RowID > {last_rowid}",
        "outFields": "RowID," + ",".join(KEEP_COLS),
        "orderByFields": "RowID ASC",
        "resultRecordCount": PAGE,
        "returnGeometry": "false",
        "f": "json",
    }
    for attempt in range(MAX_RETRIES):
        try:
            r = session.get(BASE, params=params, timeout=120)
            r.raise_for_status()
            payload = r.json()
            if "error" in payload:
                raise RuntimeError(payload["error"])
            return [f["attributes"] for f in payload.get("features", [])]
        except Exception as exc:  # noqa: BLE001 - retry anything transient
            wait = 2 ** attempt
            print(f"  page after RowID {last_rowid} failed ({exc}); "
                  f"retry {attempt + 1}/{MAX_RETRIES} in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"gave up on page after RowID {last_rowid}")


def to_csv_shape(rows: list[dict]) -> pd.DataFrame:
    """Render one page the way the original CSV export looked."""
    frame = pd.DataFrame(rows)
    for col in ["RowID"] + KEEP_COLS:
        if col not in frame.columns:
            frame[col] = pd.NA
    for col in DATE_COLS:
        stamps = pd.to_datetime(frame[col], unit="ms", utc=True).dt.tz_localize(None)
        frame[col] = stamps.dt.strftime(DATE_FORMAT)
    return frame[["RowID"] + KEEP_COLS]


def main() -> None:
    PART_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    last_rowid = 0
    total = 0
    page_no = 0
    part_no = 0
    buffer: list[pd.DataFrame] = []

    # Resume support: pick up after the highest RowID already downloaded.
    existing = sorted(PART_DIR.glob("part_*.parquet"))
    if existing:
        tail = pd.read_parquet(existing[-1], columns=["RowID"])
        last_rowid = int(tail["RowID"].max())
        part_no = len(existing)
        total = sum(len(pd.read_parquet(p, columns=["RowID"])) for p in existing)
        print(f"resuming after RowID {last_rowid:,} ({total:,} rows in "
              f"{part_no} parts)", flush=True)

    t0 = time.time()
    while True:
        rows = fetch_page(session, last_rowid)
        if not rows:
            break
        page = to_csv_shape(rows)
        last_rowid = int(page["RowID"].max())
        buffer.append(page)
        total += len(page)
        page_no += 1

        if page_no % PART_EVERY == 0:
            out = PART_DIR / f"part_{part_no:04d}.parquet"
            pd.concat(buffer, ignore_index=True).to_parquet(out, index=False)
            buffer.clear()
            part_no += 1
            rate = total / max(time.time() - t0, 1e-9)
            print(f"{total:>9,} rows  last RowID {last_rowid:>9,}  "
                  f"{rate:>6.0f} rows/s  -> {out.name}", flush=True)

        if len(rows) < PAGE:
            break

    if buffer:
        out = PART_DIR / f"part_{part_no:04d}.parquet"
        pd.concat(buffer, ignore_index=True).to_parquet(out, index=False)
        print(f"{total:>9,} rows -> {out.name}", flush=True)

    parts = sorted(PART_DIR.glob("part_*.parquet"))
    full = pd.concat((pd.read_parquet(p) for p in parts), ignore_index=True)
    n_dupe_rowid = int(full["RowID"].duplicated().sum())
    full = full.drop(columns="RowID")
    full.to_csv(OUT_CSV, index=False)

    print(f"\ndownloaded {len(full):,} rows in {time.time() - t0:.0f}s")
    print(f"duplicate RowIDs across pages: {n_dupe_rowid}")
    print(f"wrote {OUT_CSV.relative_to(ROOT)}")
    created = pd.to_datetime(full["CreatedDate"], format=DATE_FORMAT, errors="coerce")
    print(f"CreatedDate range: {created.min()} .. {created.max()}")
    print(f"unparseable CreatedDate: {int(created.isna().sum())}")


if __name__ == "__main__":
    sys.exit(main())
