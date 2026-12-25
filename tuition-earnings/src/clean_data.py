"""Reconstruct the sample in section 3 of the December 2026 reference report."""
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
CPI = {2011: 224.939, 2012: 229.594, 2024: 313.689}
CONTROLS = ["pell", "admit", "ln_ugds", "stem_share"]
STEM = ["PCIP11", "PCIP14", "PCIP26", "PCIP27", "PCIP40"]
HIST_VARS = ["CONTROL", "TUITIONFEE_IN", "TUITIONFEE_OUT", "ADM_RATE", "UGDS",
             "SAT_AVG", "PCTPELL", "NPT4_PUB", "NPT4_PRIV"]
CURRENT_VARS = ["UNITID", "OPEID6", "MAIN", "INSTNM", "STABBR", "CONTROL",
                "PREDDEG", "CURROPER", "UGDS", "MD_EARN_WNE_P10", "COUNT_WNE_P10",
                "TUITIONFEE_IN"]
SUPPRESSION = {"PS", "PrivacySuppressed"}


def read_current():
    return pd.read_csv(RAW / "Most-Recent-Cohorts-Institution.csv",
                       usecols=CURRENT_VARS, dtype={"MD_EARN_WNE_P10": str},
                       low_memory=False).set_index("UNITID", verify_integrity=True)


def read_history():
    frames = {}
    for year in (2011, 2012, 2013):
        path = RAW / f"MERGED{year}_{(year + 1) % 100:02d}_PP.csv"
        frames[year] = pd.read_csv(
            path, usecols=lambda c: c in ["UNITID", *HIST_VARS] or re.fullmatch(r"PCIP\d{2}", c),
            na_values=list(SUPPRESSION), low_memory=False,
        ).set_index("UNITID", verify_integrity=True)
        frames[year] = frames[year].apply(pd.to_numeric, errors="coerce")
    return frames


def mean_available(*series):
    return pd.concat(series, axis=1).mean(axis=1)


def positive(series):
    return series.where(series.gt(0))


def logs(series):
    return np.log(positive(series))


def clean():
    latest, history = read_current(), read_history()
    x = latest.rename(columns={"CONTROL": "sector", "TUITIONFEE_IN": "current_tuition",
                               "STABBR": "state", "COUNT_WNE_P10": "cohort_n"})
    x["cohort_n"] = pd.to_numeric(x["cohort_n"], errors="coerce")
    x["private"] = x.sector.eq(2).astype(int)
    x["earn"] = pd.to_numeric(x.MD_EARN_WNE_P10, errors="coerce")
    x["earnings_status"] = np.select(
        [x.MD_EARN_WNE_P10.isin(SUPPRESSION), x.earn.gt(0)],
        ["privacy suppressed", "observed"], default="missing or nonpositive",
    )
    flow = []

    def record(label, frame):
        flow.append(dict(step=label, n=len(frame), public=int(frame.sector.eq(1).sum()),
                         private=int(frame.sector.eq(2).sum())))
        return frame

    d = record("All institutions", x)
    for label, flag in [
        ("Public or private nonprofit", x.sector.isin([1, 2])),
        ("Predominantly bachelor's granting", x.PREDDEG.eq(3)),
        ("Currently operating", x.CURROPER.eq(1)),
        ("Current undergraduate enrollment ≥100", x.UGDS.ge(100)),
    ]:
        d = record(label, d.loc[flag.reindex(d.index)])
    historical_sector = pd.concat([history[y].CONTROL.reindex(d.index) for y in (2011, 2012)], axis=1)
    switch = historical_sector.ne(d.sector, axis=0) & historical_sector.notna()
    d = record("No observed sector switch", d.loc[~switch.any(axis=1)])
    known = (d.loc[d.OPEID6.notna()].reset_index()
             .sort_values(["OPEID6", "MAIN", "UGDS", "UNITID"], ascending=[True, False, False, True])
             .drop_duplicates("OPEID6").set_index("UNITID", verify_integrity=True))
    # Missing identifiers do not establish that institutions share an earnings system.
    d = pd.concat([known, d.loc[d.OPEID6.isna()]]).sort_index()
    d = record("One campus proxy per known OPEID6", d)
    for key, col in [("admit", "ADM_RATE"), ("ugds_entry", "UGDS"), ("sat", "SAT_AVG")]:
        d[key] = mean_available(*(history[y][col].reindex(d.index) for y in (2011, 2012)))
    d["pell"] = mean_available(*(history[y + 1].PCTPELL.reindex(d.index) for y in (2011, 2012)))
    d["stem_share"] = mean_available(*(history[y + 1][STEM].sum(axis=1, min_count=len(STEM))
                                        .reindex(d.index) for y in (2011, 2012)))
    for key, label in [("tuition", "TUITIONFEE_IN"), ("tuition_out", "TUITIONFEE_OUT")]:
        d[key] = mean_available(*(positive(history[y][label]).reindex(d.index) * CPI[2024] / CPI[y]
                                  for y in (2011, 2012)))
    d["netprice"] = mean_available(*(
        history[y + 1].NPT4_PUB.reindex(d.index).where(
            d.private.eq(0), history[y + 1].NPT4_PRIV.reindex(d.index)) * CPI[2024] / CPI[y]
        for y in (2011, 2012)
    ))
    d["tuition_out"] = d.tuition_out.where(d.private.eq(0), d.tuition)
    for key, col in [("ln_earn", "earn"), ("ln_tuition", "tuition"), ("ln_netprice", "netprice"),
                     ("ln_ugds", "ugds_entry"), ("ln_current", "current_tuition"), ("ln_out", "tuition_out")]:
        d[key] = logs(d[col])
    e = record("Valid positive earnings", d.dropna(subset=["ln_earn"]))
    t = record("Valid positive historical tuition", e.dropna(subset=["ln_tuition"]))
    c = record("Complete controls", t.dropna(subset=CONTROLS + ["state"]))
    eligible = c.groupby("state").state.transform("size").gt(1)
    m = record("Exclude singleton states", c.loc[eligible])
    d["in_main_sample"] = d.index.isin(m.index).astype(int)
    return d, pd.DataFrame(flow), history


if __name__ == "__main__":
    d, flow, _ = clean()
    print(flow.to_string(index=False))
    print(d.loc[d.in_main_sample.eq(1)].groupby("sector")[["earn", "tuition", "netprice", "ugds_entry"]].median())
