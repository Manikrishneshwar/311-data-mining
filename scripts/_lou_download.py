"""Download Louisville Metro 311 service requests for 2024 and 2025."""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

SERVICES = {
    2024: "Louisville_Metro_KY_Metro_311_Service_Requets_2024",
    2025: "metro_311_2025",
}
FIELDS = [
    "ObjectId",
    "service_request_id",
    "requested_datetime",
    "closed_date",
    "status_description",
    "source",
    "service_name",
    "agency_responsible",
    "zip_code",
    "council_district",
    "latitude",
    "longitude",
]
PAGE = 1000


def fetch(service, last_id):
    params = {
        "where": f"ObjectId > {last_id}",
        "outFields": ",".join(FIELDS),
        "orderByFields": "ObjectId",
        "resultRecordCount": PAGE,
        "returnGeometry": "false",
        "f": "json",
    }
    url = (
        "https://services1.arcgis.com/79kfd2K6fskCAkyg/arcgis/rest/services/"
        f"{service}/FeatureServer/0/query?"
        + urllib.parse.urlencode(params)
    )
    last_error = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = json.load(response)
            if "error" in payload:
                raise RuntimeError(payload["error"])
            return [row["attributes"] for row in payload.get("features", [])]
        except (urllib.error.URLError, TimeoutError, RuntimeError) as error:
            last_error = error
            time.sleep(2 ** attempt)
    raise last_error


def download(year, service):
    path = OUT / f"louisville_311_{year}.parquet"
    rows = []
    last_id = 0
    while True:
        batch = fetch(service, last_id)
        if not batch:
            break
        rows.extend(batch)
        last_id = max(row["ObjectId"] for row in batch)
        if len(rows) % 10000 < PAGE:
            print(f"{year}: {len(rows):,}", flush=True)
        if len(batch) < PAGE:
            break
    frame = pd.DataFrame(rows).drop(columns=["ObjectId"])
    for column in ("requested_datetime", "closed_date"):
        local = pd.to_datetime(frame[column], unit="ms", utc=True).dt.tz_convert("America/New_York")
        frame[column] = local.dt.tz_localize(None)
    frame.insert(0, "source_year", year)
    frame.to_parquet(path, index=False)
    print(f"{year}: saved {len(frame):,} rows -> {path.name}", flush=True)


if __name__ == "__main__":
    for year, service in SERVICES.items():
        download(year, service)
