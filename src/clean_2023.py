"""Apply the notebook-01 cleaning funnel to the 2023 download.

Every constant, filter and derived column below is copied from
notebooks/01_data_cleaning.ipynb so that the 2023 frame is directly
comparable to data/processed/311_clean_2024_2025.parquet.  The only
difference is the input file and that source_year is 2023.

Output: data/processed/311_clean_2023.parquet, same FINAL_COLS as 2024/25.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "311_Customer_Service_Requests_2023_arcgis.csv"
OUT = ROOT / "data" / "processed" / "311_clean_2023.parquet"

DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"
CALL_CENTER_AGENCY = "ECC"
MAX_RESOLUTION_DAYS = 365
LAT_RANGE = (39.19, 39.38)
LON_RANGE = (-76.72, -76.52)

KEEP_COLS = [
    "ServiceRequestNum", "SRType", "MethodReceived", "SRStatus",
    "CreatedDate", "DueDate", "CloseDate", "Agency",
    "ZipCode", "Neighborhood", "CouncilDistrict", "PoliceDistrict",
    "Latitude", "Longitude",
]
DATE_COLS = ["CreatedDate", "DueDate", "CloseDate"]
CAT_COLS = [
    "SRType", "MethodReceived", "SRStatus", "status_clean", "Agency",
    "ZipCode", "Neighborhood", "PoliceDistrict",
]
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter",
           3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer",
           9: "Fall", 10: "Fall", 11: "Fall"}
FINAL_COLS = [
    "ServiceRequestNum", "source_year", "SRType", "Agency", "MethodReceived",
    "CreatedDate", "DueDate", "CloseDate",
    "ZipCode", "Neighborhood", "CouncilDistrict", "PoliceDistrict",
    "Latitude", "Longitude", "has_valid_coords",
    "created_hour", "created_dayofweek", "created_month", "is_weekend",
    "season", "sla_days", "resolution_days", "log_resolution_days",
]

cleaning_log: list[dict] = []


def log_step(step: str, frame: pd.DataFrame) -> None:
    cleaning_log.append({"step": step, "rows": len(frame)})
    print(f"{step:<50} {len(frame):>10,} rows", flush=True)


def main() -> None:
    raw = pd.read_csv(RAW, usecols=KEEP_COLS, dtype=str, encoding_errors="replace")
    raw = raw[KEEP_COLS]
    raw["source_year"] = 2023
    log_step("Raw data (2023)", raw)

    # --- standardise SRStatus (notebook cell 7) ---
    raw_status = raw["SRStatus"].str.strip()
    base = raw_status.str.extract(r"^([A-Za-z]+)", expand=False)
    is_dup = raw_status.str.contains("Duplicate", case=False)
    is_transfer = raw_status.str.contains("Transferred", case=False)
    is_closed = base.eq("Closed")
    has_close_date = raw["CloseDate"].notna()
    not_closed_stage = "Not closed (" + base.replace({"Hold": "On hold"}) + ")"

    raw["SRStatus"] = np.select(
        [
            is_closed & is_transfer,
            is_closed & is_dup & has_close_date,
            is_closed & is_dup,
            is_closed,
            is_dup,
        ],
        [
            "Closed (Transferred)",
            "Closed (Duplicate)",
            "Closed (Duplicate, no close date)",
            "Closed (Standard)",
            "Not closed (Duplicate)",
        ],
        default=not_closed_stage.to_numpy(),
    )
    print("\nstatus counts:")
    print(raw["SRStatus"].value_counts().to_string())

    # --- types (cell 14) ---
    df = raw.copy()
    for col in [c for c in df.columns if c != "source_year"]:
        df[col] = df[col].str.strip().replace("", np.nan)
    for col in DATE_COLS:
        parsed = pd.to_datetime(df[col], format=DATE_FORMAT, errors="coerce")
        n_failed = parsed.isna().sum() - df[col].isna().sum()
        print(f"{col:<12} unparseable values: {n_failed}")
        df[col] = parsed
    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df["CouncilDistrict"] = pd.to_numeric(df["CouncilDistrict"], errors="coerce").astype("Int64")

    # --- flags (cell 16) + categories (cell 17) ---
    df["is_duplicate"] = df["SRStatus"].str.contains("Duplicate")
    df["is_transferred"] = df["SRStatus"].str.contains("Transferred")
    df["status_clean"] = df["SRStatus"].str.extract(r"^(Closed|Not closed)", expand=False)
    df[CAT_COLS] = df[CAT_COLS].astype("category")

    # --- funnel (cells 21, 24, 27, 33, 36) ---
    print(f"\nExact duplicate rows:            {df.duplicated().sum():,}")
    print(f"Duplicate ServiceRequestNum:     {df['ServiceRequestNum'].duplicated().sum():,}")
    print(f"Flagged duplicate (via status):  {df['is_duplicate'].sum():,}")
    print(f"Transferred to another agency:   {df['is_transferred'].sum():,}\n")

    df = df.drop_duplicates()
    df = df.drop_duplicates(subset="ServiceRequestNum")
    log_step("Drop exact / ID duplicates", df)

    df = df[~df["is_duplicate"]]
    log_step("Drop requests flagged as duplicates", df)

    df = df[~df["is_transferred"]]
    log_step("Drop transferred requests", df)

    df = df[~df["Agency"].eq(CALL_CENTER_AGENCY)].copy()
    df["Agency"] = df["Agency"].cat.remove_unused_categories()
    log_step("Drop 311 call-center (ECC) requests", df)

    is_proactive = (
        df["SRType"].str.contains("Proactive", case=False, na=False)
        | df["MethodReceived"].eq("System")
    )
    df = df[~is_proactive].copy()
    log_step("Drop proactive / system-generated requests", df)

    n_open = int(df["status_clean"].ne("Closed").sum())
    df = df[df["status_clean"].eq("Closed")]
    log_step("Keep closed requests only", df)

    df = df[df["CloseDate"].notna()].copy()
    log_step("Drop closed requests with no CloseDate", df)

    for col in ["Agency", "Neighborhood", "PoliceDistrict", "ZipCode"]:
        df[col] = df[col].cat.add_categories("Unknown").fillna("Unknown")
    df["CouncilDistrict"] = df["CouncilDistrict"].astype("string").fillna("Unknown").astype("category")

    in_city = df["Latitude"].between(*LAT_RANGE) & df["Longitude"].between(*LON_RANGE)
    print(f"Coordinates missing or outside Baltimore: {(~in_city).sum():,}")
    df.loc[~in_city, ["Latitude", "Longitude"]] = np.nan
    df["has_valid_coords"] = in_city

    df["resolution_days"] = (df["CloseDate"] - df["CreatedDate"]).dt.total_seconds() / 86400
    df = df[df["resolution_days"] >= 0]
    log_step("Drop negative resolution times", df)

    df = df[df["resolution_days"] <= MAX_RESOLUTION_DAYS].copy()
    log_step(f"Drop resolution > {MAX_RESOLUTION_DAYS} days", df)

    df["log_resolution_days"] = np.log1p(df["resolution_days"])

    created = df["CreatedDate"].dt
    df["created_hour"] = created.hour
    df["created_dayofweek"] = created.dayofweek
    df["created_month"] = created.month
    df["is_weekend"] = df["created_dayofweek"].ge(5)
    df["season"] = pd.Categorical(
        df["created_month"].map(SEASONS),
        categories=["Winter", "Spring", "Summer", "Fall"],
    )
    df["sla_days"] = (df["DueDate"] - df["CreatedDate"]).dt.total_seconds() / 86400

    clean = df[FINAL_COLS].reset_index(drop=True)
    clean.to_parquet(OUT, index=False)

    log = pd.DataFrame(cleaning_log)
    log["removed"] = log["rows"].shift(1).sub(log["rows"]).fillna(0).astype(int)
    log["pct_of_raw"] = log["rows"].div(log["rows"].iloc[0]).mul(100).round(1)
    print("\n" + log.to_string(index=False))
    log.to_csv(ROOT / "results" / "cleaning_funnel_2023.csv", index=False)

    in_sla = clean["sla_days"].between(0, 120)
    print(f"\nopen (non-closed) requests dropped: {n_open:,}")
    print(f"saved {len(clean):,} rows x {clean.shape[1]} cols -> {OUT.name}")
    print(f"of those, sla_days in [0,120]: {int(in_sla.sum()):,}")
    print(f"CreatedDate range: {clean['CreatedDate'].min()} .. {clean['CreatedDate'].max()}")
    print(f"distinct SRType: {clean['SRType'].nunique()}  "
          f"Neighborhood: {clean['Neighborhood'].nunique()}")
    print(f"median resolution_days: {clean['resolution_days'].median():.3f}")


if __name__ == "__main__":
    main()
