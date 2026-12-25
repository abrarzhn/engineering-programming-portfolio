"""Reproduce published benchmarks first, then run the final revision."""
import argparse
import json

import numpy as np
import pandas as pd

from src.baseline import diagnostics, robustness, run_baseline
from src.clean_data import ROOT, clean
from src.estimation import contrast, slope
from src.revision import overlap, prediction, richer_fields, sector_inference


def run(baseline_only=False):
    tables = ROOT / "outputs/tables"
    models = ROOT / "outputs/models"
    for path in (tables,models,ROOT / "data/processed"):
        path.mkdir(parents=True,exist_ok=True)
    dataset, flow, history = clean()
    main, baseline = run_baseline(dataset, flow)
    audit = pd.DataFrame(baseline["benchmark"])
    audit.to_csv(tables/"baseline_reproduction.csv",index=False)
    flow.to_csv(tables/"sample_flow.csv",index=False)
    dataset.to_csv(ROOT/"data/processed/analysis_dataset.csv",float_format="%.16g")
    failed = audit.loc[~audit.pass_rounding]
    if len(failed):
        raise SystemExit(f"Published baseline did not reproduce:\n{failed.to_string(index=False)}")
    print(f"Baseline reproduced: {len(audit)} checks, N={len(main)}.",flush=True)
    if baseline_only:
        return
    diag = diagnostics(main,baseline["path"][-1])
    m3 = baseline["m3"]
    full_models = {"m1":baseline["path"][0],"m2":baseline["path"][-1],"m3":m3}
    model_rows = []
    for name, m in full_models.items():
        for term in m.params.index:
            model_rows.append({"model":name,"term":term,"r2":m.rsquared,"adj_r2":m.rsquared_adj,**slope(m,term)})
        (models/f"{name}.txt").write_text(m.summary().as_text()+"\n")
    pd.DataFrame(model_rows).to_csv(tables/"full_regressions.csv",index=False)
    result = dict(sample_flow=flow.to_dict("records"),descriptive=baseline["descriptive"],
                  benchmark_checks=len(audit),m2=slope(full_models["m2"]),
                  fit={k:dict(n=int(v.nobs),r2=v.rsquared,adj_r2=v.rsquared_adj) for k,v in full_models.items()},
                  path=[slope(m) | {"r2":m.rsquared} for m in baseline["path"]],
                  m3=dict(public=slope(m3,"centered"),
                          private=contrast(m3,{"centered":1,"centered:private":1}),
                          difference=slope(m3,"centered:private"), sector_gap=slope(m3,"private"),
                          geo_mean_tuition=float(np.exp(main.ln_tuition.mean()))),
                  raw_sector=baseline["sector_raw"],robustness=robustness(dataset,main,diag),
                  diagnostics={k:v for k,v in diag.items() if k not in ("residuals","fitted","cooks")})
    result["prediction"], cv = prediction(main)
    result["joint_sector"] = sector_inference(main,baseline["sector"])
    result["overlap"] = overlap(main)
    result["fields"], field_shares = richer_fields(main,history)
    cv.to_csv(tables/"cv_predictions.csv",float_format="%.16g")
    pd.DataFrame(result["prediction"]["folds"]).to_csv(tables/"cv_folds.csv",index=False)
    pd.DataFrame(result["robustness"]).to_csv(tables/"robustness.csv",index=False)
    pd.DataFrame(result["descriptive"]).T.to_csv(tables/"descriptives.csv")
    field_shares.to_csv(tables/"historical_field_shares.csv",float_format="%.16g")
    main[["INSTNM","private","state"]].join(pd.DataFrame(
        dict(residual=diag["residuals"],fitted=diag["fitted"],cooks=diag["cooks"]),index=main.index
    )).to_csv(tables/"diagnostics.csv")
    (tables/"final_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Prediction, joint sector, overlap and richer fields saved to outputs/tables/final_results.json.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    run(parser.parse_args().baseline_only)
