"""Independent NumPy/SciPy audit. Does not import the model-fitting pipeline."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parent
TABLES=ROOT/"outputs/tables"
r=json.loads((TABLES/"final_results.json").read_text())
dataset=pd.read_csv(ROOT/"data/processed/analysis_dataset.csv",index_col="UNITID")
main=dataset.loc[dataset.in_main_sample.eq(1)]
col=["private","pell","admit","ln_ugds","stem_share"]
checks=[]


def check(label,actual,expected,atol=1e-9):
    np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=atol,err_msg=label)
    checks.append(label)


def design(frame,columns,levels=None):
    x=[np.ones(len(frame))]
    x+= [frame[c].to_numpy() for c in columns]
    if levels is not None:
        x += [frame.state.eq(label).to_numpy(dtype=float) for label in levels[1:]]
    return np.column_stack(x)


def fit(x,y,clusters=None,weights=None):
    if weights is not None:
        w=np.sqrt(weights)
        x=x*w[:,None]; y=y*w
    q,u=np.linalg.qr(x)
    b=np.linalg.solve(u,q.T@y)
    e=y-x@b
    a=np.linalg.solve(u,q.T)
    if clusters is None:
        scored=a*(e/(1-(q*q).sum(axis=1)))
        cov=scored@scored.T
        dist=norm
    else:
        scored=a*e
        labels=np.unique(clusters)
        cg=np.column_stack([scored[:,clusters==label].sum(axis=1) for label in labels])
        cov=(cg@cg.T)*(len(labels)/(len(labels)-1)) * ((len(y)-1)/(len(y)-x.shape[1]))
        dist=t(df=len(labels)-1)
    return b,e,cov,dist


def compare_contrast(label,reference,b,v,d,c):
    est=c@b; se=np.sqrt(c@v@c); cr=d.ppf(.975)
    vals=[est,se,est-cr*se,est+cr*se,2*d.sf(abs(est/se))]
    check(label,vals,[reference[k] for k in ["estimate","se","ci_low","ci_high","p"]])


assert len(main)==1360 and main.private.sum()==888 and main.OPEID6.nunique()==1360
assert sorted(dataset.loc[dataset.in_main_sample.eq(1),"state"].unique())==sorted(main.state.unique())
check("published reconstruction audit",pd.read_csv(TABLES/"baseline_reproduction.csv").pass_rounding.sum(),
      r["benchmark_checks"])
for sector,d in main.groupby("private"):
    desc=r["descriptive"][str(sector)]
    check(f"sector {sector} descriptive",d[["tuition","earn","netprice","ugds_entry"]].median(),
          [desc[k] for k in ["tuition","earn","netprice","enrollment"]])
    b,e,v,dist=fit(design(d,["ln_tuition"]),d.ln_earn.to_numpy())
    compare_contrast(f"sector {sector} raw",r["raw_sector"][str(sector)],b,v,dist,[0,1])

for i,(columns,levels) in enumerate([
    (["ln_tuition"],None),(["ln_tuition","private"],None),(["ln_tuition",*col],None),
    (["ln_tuition",*col],sorted(main.state.unique()))
]):
    x=design(main,columns,levels)
    y=main.ln_earn.to_numpy()
    b,e,v,dist=fit(x,y)
    compare_contrast(f"path {i}",r["path"][i],b,v,dist,np.eye(x.shape[1])[1])
    check(f"path {i} R²",1-(e@e)/((y-y.mean())@(y-y.mean())),r["path"][i]["r2"])

d=main.dropna(subset=["ln_netprice"])
levels=sorted(d.state.unique()); y=d.ln_earn.to_numpy(); tss=((y-y.mean())**2).sum()
cols={"controls":col,"sticker":["ln_tuition",*col],"net":["ln_netprice",*col]}
prediction=r["prediction"]
ref_r2=prediction["common"]["controls"]["r2"]
for key,columns in cols.items():
    x=design(d,columns,levels)
    b,e,v,dist=fit(x,y)
    r2=1-e@e/tss
    value=prediction["common"][key]
    check(f"{key} model fit",[r2,1-(1-r2)*(len(y)-1)/(len(y)-x.shape[1]),r2-ref_r2,(r2-ref_r2)/(1-ref_r2)],
        [value[k] for k in ["r2","adj_r2","incremental_r2","partial_r2"]])
    if key!="controls":
        compare_contrast(f"{key} slope",value["slope_hc3"],b,v,dist,np.eye(x.shape[1])[1])
for k,columns in cols.items():
    if k=="net": continue
    y=main.ln_earn.to_numpy()
    x=design(main,columns,sorted(main.state.unique()))
    resid=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
    r2=1-(resid@resid)/((y-y.mean())@(y-y.mean()))
    check(f"original sample {k} fit",r2,prediction["original"]["restricted_r2" if k=="controls" else "r2"])

saved=pd.read_csv(TABLES/"cv_predictions.csv",index_col="UNITID")
assert saved.index.is_unique and set(saved.index)==set(d.index)
rng=np.random.default_rng(prediction["seed"])
offset=0
for state,sub in d.sort_index().groupby("state",sort=True):
    order=rng.permutation(np.array(sorted(sub.index)))
    check(f"fold assignment {state}",saved.loc[order,"fold"],(offset+np.arange(len(order)))%5)
    offset=(offset+len(order))%5
for k,columns in cols.items():
    errors=[]
    for i in range(5):
        train=d.loc[saved.index[saved.fold.ne(i)]]
        test=d.loc[saved.index[saved.fold.eq(i)]]
        levels=sorted(train.state.unique())
        assert set(test.state).issubset(levels) and not set(train.index)&set(test.index)
        check(f"fold {i+1} sample sizes",[len(train),len(test),len(levels),test.state.nunique()],
              [prediction["folds"][i][key] for key in ["n_train","n_test","train_states","test_states"]])
        coefficients=np.linalg.lstsq(design(train,columns,levels),train.ln_earn.to_numpy(),rcond=None)[0]
        predicted=design(test,columns,levels)@coefficients
        err=predicted-test.ln_earn.to_numpy()
        errors.extend(err)
        check(f"{k} fold {i+1} row predictions",predicted,saved.loc[test.index,k])
        check(f"{k} fold {i+1} RMSE",np.sqrt(np.mean(err**2)),prediction["folds"][i][k])
    check(f"{k} pooled RMSE",np.sqrt(np.mean(np.square(errors))),prediction["common"][k]["cv_rmse"])
for i,row in enumerate(prediction["folds"],1):
    check(f"fold {i} paired RMSE differences",
          [row["sticker"]-row["controls"],row["net"]-row["controls"],row["net"]-row["sticker"]],
          [row[k] for k in ["sticker_minus_controls","net_minus_controls","net_minus_sticker"]])

by=[]
for sec,d in main.groupby("private"):
    d=d.groupby("state").filter(lambda g:len(g)>1)
    x=design(d,["ln_tuition",*col[1:]],sorted(d.state.unique()))
    by.append((d,x))
    b,e,v,dist=fit(x,d.ln_earn.to_numpy())
    compare_contrast("separate sector contrast",r["joint_sector"]["public" if sec==0 else "private"],
                     b,v,dist,np.eye(x.shape[1])[1])
(a,x),(b,y)=by
xx=np.block([[x,np.zeros((len(a),y.shape[1]))],[np.zeros((len(b),x.shape[1])),y]])
yy=np.r_[a.ln_earn,b.ln_earn]
clusters=np.r_[a.state,b.state]
c=np.zeros(xx.shape[1]); c[1]=-1; c[x.shape[1]+1]=1
for variant,g in [("hc3",None),("cluster",clusters)]:
    co,er,v,dist=fit(xx,yy,g)
    compare_contrast(f"joint sector {variant}",r["joint_sector"][variant],co,v,dist,c)
    if g is not None: check("joint cross-covariance",v[1,x.shape[1]+1],r["joint_sector"]["cluster_cross_cov"])
assert len(yy)==r["joint_sector"]["n"] and len(np.unique(clusters))-1==r["joint_sector"]["cluster_df"]

o=r["overlap"]
qa=np.quantile(main.loc[main.private.eq(0),"tuition"],(.05,.95))
qb=np.quantile(main.loc[main.private.eq(1),"tuition"],(.05,.95))
bounds=[max(qa[0],qb[0]),min(qa[1],qb[1])]
check("overlap bounds",bounds,o["bounds"])
inside=main.loc[main.tuition.between(*bounds)]
inside_fit=inside.groupby("state").filter(lambda g:len(g)>1)
check("overlap counts",[len(inside),len(inside_fit),inside_fit.private.sum(),inside_fit.state.nunique()],
      [o["n_in_range"],o["n"],o["by_sector"]["1"],o["states"]])
for label,frame,reference in [("full",main,r["m3"]),("overlap",inside_fit,o)]:
    z=frame.assign(centered=frame.ln_tuition-frame.ln_tuition.mean())
    z["interaction"]=z.centered*z.private
    x=design(z,["centered","interaction",*col],sorted(z.state.unique()))
    y=z.ln_earn.to_numpy()
    b,e,v,dist=fit(x,y)
    eye=np.eye(len(b))
    compare_contrast(f"{label} interaction public",reference["public"],b,v,dist,eye[1])
    compare_contrast(f"{label} interaction private",reference["private"],b,v,dist,eye[1]+eye[2])
    if label=="full":
        compare_contrast("M3 slope difference",reference["difference"],b,v,dist,eye[2])
    else:
        compare_contrast("overlap HC3 difference",o["hc3"],b,v,dist,eye[2])
        b,e,v,dist=fit(x,y,z.state.to_numpy())
        compare_contrast("overlap CR1 difference",o["cluster"],b,v,dist,eye[2])

f=r["fields"]
field=pd.read_csv(TABLES/"historical_field_shares.csv",index_col="UNITID")
cip=sorted(c for v in f["groups"].values() for c in v)
assert len(cip)==len(set(cip))==38
by_year={}
for year in (2012,2013):
    raw=ROOT/f"data/raw/MERGED{year}_{(year+1)%100:02d}_PP.csv"
    tdata=pd.read_csv(raw,usecols=["UNITID",*cip]).set_index("UNITID").loc[field.index,cip]
    total=tdata.to_numpy().sum(axis=1)
    idx=year-2012
    check(f"PCIP {year} annual share sum bounds",[total.min(),total.max()],
          [f["annual_checks"][idx]["min_sum"],f["annual_checks"][idx]["max_sum"]])
    by_year[year]=pd.DataFrame({group:tdata[vars].to_numpy().sum(axis=1)/total for group,vars in f["groups"].items()},
                              index=field.index)
calc=(by_year[2012]+by_year[2013])/2
check("richer shares from raw PCIP",calc[field.columns],field)
check("shares sum to one",field.sum(axis=1),np.ones(len(field)))
z=main.join(field)
groups=[c for c in f["groups"] if c!="other"]
x=design(z,["ln_tuition",*col[:-1],*groups],sorted(z.state.unique()))
b,e,v,dist=fit(x,z.ln_earn.to_numpy())
compare_contrast("richer field tuition slope",f["exploratory"],b,v,dist,np.eye(len(b))[1])
for i,k in enumerate(groups,6):
    compare_contrast(f"richer field coefficient {k}",f["field_slopes"][k],b,v,dist,np.eye(len(b))[i])
check("richer field R²",1-e@e/((z.ln_earn-z.ln_earn.mean())**2).sum(),f["exploratory"]["r2"])

x=design(main,["ln_tuition",*col],sorted(main.state.unique()))
y=main.ln_earn.to_numpy()
q,u=np.linalg.qr(x)
b=np.linalg.solve(u,q.T@y)
resid=y-x@b
lev=(q*q).sum(axis=1)
cooks=resid**2/(resid@resid/(len(y)-x.shape[1])) * lev/(1-lev)**2/x.shape[1]
check("leverage and Cook's D",[max(lev),(cooks>4/len(y)).sum()],
      [r["diagnostics"]["max_leverage"],r["diagnostics"]["cooks_excluded"]])
squared=resid**2
aux=squared-q@(q.T@squared)
lm=len(y)*(1-(aux@aux)/((squared-squared.mean())@(squared-squared.mean())))
check("Breusch–Pagan LM",lm,r["diagnostics"]["bp_lm"])
lo,hi=np.quantile(main[["tuition","earn"]], [.01,.99], axis=0)
rob_samples=[
    (main.dropna(subset=["ln_netprice"]), "ln_netprice", col),
    (main.loc[main.tuition.between(lo[0],hi[0]) & main.earn.between(lo[1],hi[1])], "ln_tuition", col),
    (main.dropna(subset=["sat"]), "ln_tuition", [*col,"sat"]),
    (main.dropna(subset=["ln_current"]), "ln_current", col),
    (main.dropna(subset=["ln_out"]), "ln_out", col),
    (main, "ln_tuition", col),
    (main.loc[main.cohort_n.gt(0)], "ln_tuition", col),
    (dataset.dropna(subset=["ln_earn","ln_tuition","state","pell","stem_share","ln_ugds"]),
     "ln_tuition",[c for c in col if c!="admit"]),
    (main.loc[cooks<=4/len(main)], "ln_tuition", col),
]
for z,(d,price,columns) in zip(r["robustness"],rob_samples,strict=True):
    d=d.groupby("state").filter(lambda g:len(g)>1)
    assert len(d)==z["n"]
    matrix=design(d,[price,*columns],sorted(d.state.unique()))
    beta,e,v,dist=fit(matrix,d.ln_earn.to_numpy(),clusters=d.state.to_numpy() if z["id"]=="R6" else None,
                       weights=d.cohort_n.to_numpy() if z["id"]=="R7" else None)
    compare_contrast(f"robustness {z['id']}",z,beta,v,dist,np.eye(len(beta))[1])

# Recompute historical price joins in an independent wide extract on analytic rows.
raw_columns=["UNITID","TUITIONFEE_IN","NPT4_PUB","NPT4_PRIV"]
historical={}
for year in (2011,2012,2013):
    src=ROOT/f"data/raw/MERGED{year}_{(year+1)%100:02d}_PP.csv"
    historical[year]=pd.read_csv(src,usecols=raw_columns,na_values=["PS","PrivacySuppressed"]).set_index("UNITID")
cpi={2011:224.939,2012:229.594}
sticker=[]; net=[]
for year in (2011,2012):
    real=313.689/cpi[year]
    sticker.append(historical[year].TUITIONFEE_IN.reindex(main.index).where(lambda s:s.gt(0))*real)
    lag=historical[year+1].reindex(main.index)
    net.append(pd.Series(np.where(main.private.eq(1),lag.NPT4_PRIV,lag.NPT4_PUB),index=main.index)*real)
check("historical sticker prices",pd.concat(sticker,axis=1).mean(axis=1),main.tuition)
check("historical net prices",pd.concat(net,axis=1).mean(axis=1),main.netprice)

dictionary=load_workbook(ROOT/"data/raw/docs/CollegeScorecardDataDictionary.xlsx",read_only=True,data_only=True)
dmap={row[0]:row[1:3] for row in dictionary["Most_Recent_Inst_Cohort_Map"].values}
assert dmap["MD_EARN_WNE_P10"][1]=="2022_23"
assert all(s in dmap["MD_EARN_WNE_P10"][0] for s in ("AY2011-12","AY2012-13","CY2022","CY2023","2024 dollars"))
assert "2025-26" in dmap["TUITIONFEE_IN"][0]
hmap={row[0]:row for row in dictionary["Institution_Cohort_Map"].values}
for c in ["PCTPELL","NPT4_PUB","NPT4_PRIV",*cip]:
    assert "2011-12" in hmap[c][17] and "2012-13" in hmap[c][18], c
checks.append("official edition, latest cohorts and historical completion/price timing")

print(f"Independent numerical audit PASS ({len(checks)} assertions).")
print("Checks include NumPy QR / training-only least squares, independent HC3 and CR1, all fold rows, support, and raw PCIP shares.")
