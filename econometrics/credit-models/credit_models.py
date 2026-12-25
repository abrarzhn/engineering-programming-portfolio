#!/usr/bin/env python3
"""BTM.20001 Assignment 4: Limited Dependent Variable Models.
Mohammad Abrar Zahin

Run: python credit_models.py --data cc_data2.xls --out results
Dependencies: numpy, pandas, scipy, statsmodels, scikit-learn, matplotlib, xlrd.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import warnings
os.environ.setdefault('MPLCONFIGDIR', str(Path(os.environ.get('TMPDIR','/tmp'))/'btm4-mpl'))
import numpy as np
import pandas as pd
from scipy import stats, special
import statsmodels.api as sm
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PREDICTORS=['affinity','rewards','limit','numcard','dm','ds','ts','gold','platinum','quantum']
CHANNELS=['net','dm','ds','ts']
CARDS=['standard','gold','platinum','quantum']

def load_data(path):
    """Validate original coding; only period-marked missing fees become NaN."""
    with pd.ExcelFile(path, engine='xlrd') as book:
        if book.sheet_names!=['cc_data']:
            raise ValueError(f'Expected cc_data worksheet; found {book.sheet_names}')
        raw=pd.read_excel(book,sheet_name='cc_data',keep_default_na=False)
    raw.columns=[str(v).strip().lower() for v in raw.columns]
    d=raw.copy()
    d['totalfee']=d['totalfee'].mask(d['totalfee'].eq('.'),np.nan)
    d=d.apply(pd.to_numeric,errors='raise')
    required={'id','active','profit','totalfee','totfc',*PREDICTORS,*CHANNELS,*CARDS}
    if set(d.columns)!=required: raise ValueError('Unexpected dataset fields')
    if d.id.duplicated().any() or d.duplicated().any(): raise ValueError('Duplicate account records')
    for v in ['active','affinity','rewards',*CHANNELS,*CARDS]:
        if not d[v].isin([0,1]).all(): raise ValueError(f'Invalid binary coding: {v}')
    for group in (CHANNELS,CARDS):
        if not (d[group].sum(axis=1)==1).all(): raise ValueError('Nonexclusive categories')
    for v in ['limit','numcard','id']:
        if not ((d[v]>=0)&(d[v]%1==0)).all(): raise ValueError(f'Invalid integer {v}')
    eligible=d[['active',*PREDICTORS]].notna().all(axis=1)
    if not eligible.all(): raise ValueError('Missing activity-model input; inspect eligibility explicitly')
    info={'n':len(d),'active':int(d.active.sum()),'inactive':int((d.active==0).sum()),
          'active_share':float(d.active.mean()),'worksheet':'cc_data','columns':list(d),
          'missing':d.isna().sum().to_dict(),'raw_types':{v:raw[v].map(lambda x:type(x).__name__).value_counts().to_dict() for v in raw},
          'duplicates':int(d.duplicated().sum()),'duplicate_ids':int(d.id.duplicated().sum()),
          'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
          'fee_missing_active':int((d.totalfee.isna()&(d.active==1)).sum()),
          'negative_profits':int((d.profit<0).sum()),'zero_profits':int((d.profit==0).sum()),
          'inactive_nonzero_profit':int(((d.active==0)&(d.profit!=0)).sum())}
    return d,info

def design(d):
    return sm.add_constant(d[PREDICTORS],has_constant='add').astype(float)

def intervention(d,category,group):
    if category not in group: raise ValueError('Unknown category')
    z=d.copy(); z[group]=0; z[category]=1
    return z

def save_json(obj,path):
    def cast(v):
        if isinstance(v,np.ndarray): return v.tolist()
        if isinstance(v,np.generic): return v.item()
        raise TypeError(type(v).__name__)
    path.write_text(json.dumps(obj,indent=2,default=cast,allow_nan=False))

def estimate_binary(d,out):
    X=design(d);y=d.active
    models={'LPM':sm.OLS(y,X).fit(),'Logit':sm.Logit(y,X).fit(disp=False,maxiter=200,tol=1e-11),
            'Probit':sm.Probit(y,X).fit(disp=False,maxiter=200,tol=1e-11)}
    if np.linalg.matrix_rank(X)!=X.shape[1]: raise ValueError('Rank deficient design')
    for name in ('Logit','Probit'):
        if not models[name].mle_retvals['converged']: raise RuntimeError(name+' did not converge')
    rows=[];robust=[];fits={};perf={};q9={};marg=[];elastic=[];odds=[]
    q=np.array([1,0,1,10000,1,0,0,1,1,0,0],dtype=float)
    for j,v in enumerate(X.columns):
        row={'variable':v}
        for name,m in models.items():
            row[name+'_coef']=m.params.iloc[j]; row[name+'_p']=m.pvalues.iloc[j]; row[name+'_se']=m.bse.iloc[j]
        row['Logit_OR']=np.exp(models['Logit'].params.iloc[j]);rows.append(row)
    pd.DataFrame(rows).to_csv(out/'regression.csv',index=False)
    for name,m in models.items():
        if name=='LPM':
            r=m.get_robustcov_results(cov_type='HC3')
            fits[name]={'r2':m.rsquared,'adjusted_r2':m.rsquared_adj,'f':m.fvalue,'f_p':m.f_pvalue,'df_model':int(m.df_model),'df_resid':int(m.df_resid),'n':int(m.nobs)}
        else:
            cls=sm.Logit if name=='Logit' else sm.Probit
            r=cls(y,X).fit(disp=False,maxiter=200,tol=1e-11,cov_type='HC0')
            ll0=len(y)*(y.mean()*np.log(y.mean())+(1-y.mean())*np.log1p(-y.mean()))
            lr=2*(m.llf-ll0)
            fits[name]={'pseudo_r2':1-m.llf/ll0,'ll':m.llf,'null_ll':ll0,'lr':lr,'lr_p':stats.chi2.sf(lr,len(PREDICTORS)),'n':int(m.nobs),'converged':bool(m.mle_retvals['converged'])}
        for j,v in enumerate(X.columns): robust.append({'model':name,'variable':v,'se':np.asarray(r.bse)[j],'p':np.asarray(r.pvalues)[j],'method':'HC3' if name=='LPM' else 'HC0'})
        profiles,inverse=np.unique(np.asarray(X),axis=0,return_inverse=True)
        p=np.asarray(m.predict(profiles))[inverse];pred=p>=.5
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        perf[name]={'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'accuracy':float((tp+tn)/len(y)),
                    'sensitivity':float(tp/(tp+fn)),'specificity':float(tn/(tn+fp)),'auc':float(roc_auc_score(y,p)),
                    'baseline':float(y.mean()),'prediction_min':float(p.min()),'prediction_max':float(p.max()),'outside_0_1':int(((p<0)|(p>1)).sum())}
        eta=float(q@m.params)
        manual=eta if name=='LPM' else float(special.expit(eta) if name=='Logit' else special.ndtr(eta))
        q9[name]={'eta':eta,'manual':manual,'predict':float(np.asarray(m.predict(q[None,:]))[0]),'terms':(q*np.asarray(m.params)).tolist(),'coefficients':m.params.to_dict()}
        for v in ['affinity','rewards']:
            j=X.columns.get_loc(v);b=float(m.params[v]);zero=X.copy();one=X.copy();zero[v]=0;one[v]=1
            disc=float(np.mean(m.predict(one)-m.predict(zero)))
            derivative=b if name=='LPM' else b*float(np.mean(p*(1-p)) if name=='Logit' else np.mean(stats.norm.pdf(X@m.params)))
            zbar=float(X.mean()@m.params)
            mem=b if name=='LPM' else b*float(special.expit(zbar)*(1-special.expit(zbar)) if name=='Logit' else stats.norm.pdf(zbar))
            marg.append({'model':name,'variable':v,'derivative_ame':derivative,'discrete_ame':disc,'derivative_at_means':mem})
            elastic.append({'model':name,'variable':v,'x_mean':d[v].mean(),'denominator_y_mean':y.mean(),'mean_fitted_probability':p.mean(),
                            'derivative_elasticity':derivative*d[v].mean()/y.mean(),'discrete_elasticity':disc*d[v].mean()/y.mean(),'means_elasticity':mem*d[v].mean()/y.mean(),
                            'derivative_elasticity_fitted_denominator':derivative*d[v].mean()/p.mean()})
        if name=='Logit':
            for v in ['dm','affinity','rewards']:
                b=float(m.params[v]);se=float(m.bse[v]);z0=X.copy();z1=X.copy();z0[v]=0;z1[v]=1
                if v=='dm':
                    z0=design(intervention(d,'net',CHANNELS));z1=design(intervention(d,'dm',CHANNELS))
                odds.append({'variable':v,'coefficient':b,'se':se,'OR':np.exp(b),'odds_percent_change':100*np.expm1(b),
                             'OR_low':np.exp(b-stats.norm.ppf(.975)*se),'OR_high':np.exp(b+stats.norm.ppf(.975)*se),
                             'p':m.pvalues[v],'discrete_change':float(np.mean(m.predict(z1)-m.predict(z0)))})
    for file,obj in [('performance',perf),('fit',fits),('q9',q9)]: pd.DataFrame.from_dict(obj,orient='index').rename_axis('model').to_csv(out/(file+'.csv'))
    pd.DataFrame(robust).to_csv(out/'robust.csv',index=False)
    pd.DataFrame(marg).to_csv(out/'marginal_effects.csv',index=False)
    pd.DataFrame(elastic).to_csv(out/'elasticities.csv',index=False)
    pd.DataFrame(odds).to_csv(out/'odds.csv',index=False)
    groups={};pairs=[];logit=models['Logit'];b=np.asarray(logit.params);cov=np.asarray(logit.cov_params())
    for label,group in [('channels',CHANNELS),('cards',CARDS)]:
        gr=[]
        for category in group:
            subset=d[d[category]==1];newX=design(intervention(d,category,group));p=special.expit(newX@b)
            g=np.mean(np.asarray(newX)*(p*(1-p)).to_numpy()[:,None],axis=0);se=np.sqrt(g@cov@g)
            gr.append({'category':category,'n':len(subset),'active':int(subset.active.sum()),'observed_rate':subset.active.mean(),'adjusted_probability':p.mean(),'adjusted_se':se})
        for a in range(len(group)):
            for c in range(a+1,len(group)):
                va,vc=group[a],group[c];xa=np.asarray(design(intervention(d,va,group)));xc=np.asarray(design(intervention(d,vc,group)))
                pa=special.expit(xa@b);pc=special.expit(xc@b);delta=float(np.mean(pa-pc));g=np.mean(xa*(pa*(1-pa))[:,None]-xc*(pc*(1-pc))[:,None],axis=0)
                se=np.sqrt(g@cov@g);contrast=np.zeros(len(b))
                if va in X: contrast[X.columns.get_loc(va)]+=1
                if vc in X: contrast[X.columns.get_loc(vc)]-=1
                w=float((contrast@b)**2/(contrast@cov@contrast))
                pairs.append({'group':label,'a':va,'b':vc,'probability_difference':delta,'delta_se':se,'delta_low':delta-1.95996398454*se,'delta_high':delta+1.95996398454*se,'coefficient_wald':w,'p':stats.chi2.sf(w,1)})
        groups[label]=gr;pd.DataFrame(gr).to_csv(out/(label+'.csv'),index=False)
    pd.DataFrame(pairs).to_csv(out/'pairwise.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(6.8,4.0),layout='constrained')
    for name,color,style in [('LPM','#888888',':'),('Logit','#0b436c','-'),('Probit','#b65d18','--')]:
        profiles,inverse=np.unique(np.asarray(X),axis=0,return_inverse=True)
        fpr,tpr,_=roc_curve(y,np.asarray(models[name].predict(profiles))[inverse]);ax.plot(fpr,tpr,label=f'{name}  AUC = {perf[name]["auc"]:.4f}',color=color,linestyle=style,lw=1.7)
    ax.plot([0,1],[0,1],color='#aaaaaa',lw=1,linestyle='--',label='Random ranking')
    ax.set(xlabel='False positive rate',ylabel='True positive rate',xlim=(0,1),ylim=(0,1),title='Activity classification on the estimation sample')
    ax.legend(loc='lower right',frameon=False);ax.grid(alpha=.15);fig.savefig(out/'roc.png',dpi=210);plt.close(fig)
    result={'fit':fits,'performance':perf,'q9':q9,'odds':odds,'marginal_effects':marg,'elasticities':elastic,'groups':groups,'pairwise':pairs,'design_rank':int(np.linalg.matrix_rank(X))}
    return result

def benchmark_comparison(r,out):
    """Compare fitted results with the published rounded benchmarks."""
    rows=[]
    def add(metric,computed,expected,tol,explanation='Agreement within published rounding'):
        rows.append({'metric':metric,'computed':computed,'expected':expected,'difference':computed-expected,'rounding_tolerance':tol,'within_tolerance':abs(computed-expected)<=tol,'explanation':explanation if abs(computed-expected)<=tol else 'Investigate convention or guideline precision; see discrepancy audit'})
    reg=pd.read_csv(out/'regression.csv')
    refs=[1.7529,.0255,-.4607,.0000584,.2566,-.0873,-1.9474,-2.1371,-.5076,-.2586,-1.4689]
    ors=[5.7713,1.0258,.6309,1.0001,1.2925,.9164,.1426,.1180,.6019,.7722,.2302]
    for j,v in enumerate(['const',*PREDICTORS]):
        add('Logit coefficient '+v,float(reg.iloc[j].Logit_coef),refs[j],5e-8 if v=='limit' else .00005)
        add('Logit OR '+v,float(reg.iloc[j].Logit_OR),ors[j],.00005)
    extra_refs={
        'LPM':([.8340,-.0033,-.0687,.0000073,.0369,-.0176,-.3101,-.3522,-.0814,-.0286,-.2384],
               [0,.803,0,0,0,.397,0,0,.022,.028,0]),
        'Logit':(refs,[0,.770,0,0,0,.618,0,0,.020,.001,0]),
        'Probit':([1.0340,-.0004,-.2693,.0000339,.1472,-.0707,-1.1233,-1.2420,-.2718,-.1361,-.8544],
                  [0,.994,0,0,0,.436,0,0,.033,.003,0])}
    for model,(coefficients,pvalues) in extra_refs.items():
        for j,v in enumerate(['const',*PREDICTORS]):
            if model!='Logit':
                add(model+' coefficient '+v,float(reg.iloc[j][model+'_coef']),coefficients[j],5e-8 if v=='limit' else .00005)
            add(model+' p '+v,float(reg.iloc[j][model+'_p']),pvalues[j],.0005,
                'Guideline p-values are rounded to three decimals then padded; zero denotes a rounded small p, not exact zero')
    for key,expected in [('n',9000),('active',6534),('inactive',2466),('active_share',.726)]:
        add('Data '+key,float(r['data'][key]),expected,1e-12)
    for key,expected in [('tp',6065),('tn',692),('fp',1774),('fn',469)]:
        add('Logit confusion '+key,float(r['performance']['Logit'][key]),expected,0)
    for name,fit,acc,auc,q,a,re in [('LPM',.172,.7386,.7691,.4420,-.0038,-.0192),('Logit',.1646,.7508,.7700,.3748,.0048,-.0210),('Probit',.1646,.7364,.7697,.3963,-.0001,-.0208)]:
        add(name+' fit',r['fit'][name]['r2' if name=='LPM' else 'pseudo_r2'],fit,.0005 if name=='LPM' else .00005)
        for k,e in [('accuracy',acc),('auc',auc)]: add(name+' '+k,r['performance'][name][k],e,.00005)
        add(name+' Q9',r['q9'][name]['manual'],q,.00005)
        for v,e in [('affinity',a),('rewards',re)]:
            z=next(t for t in r['elasticities'] if t['model']==name and t['variable']==v)
            add(name+' '+v+' elasticity',z['derivative_elasticity'],e,.00005)
    pd.DataFrame(rows).to_csv(out/'benchmarks.csv',index=False)

from scipy import optimize
from statsmodels.discrete.discrete_model import Probit
from statsmodels.tools.numdiff import approx_fprime

PRIOR_TERMS=['intercept','totalfee','affinity','rewards','limit','numcard','dm','ds','ts','gold','platinum','quantum']

def _prior_table(b,c,names,df=None):
    se=np.sqrt(np.diag(c));v=np.abs(b/se)
    p=2*(stats.norm.sf(v) if df is None else stats.t.sf(v,df))
    return {name:{'coefficient':float(co),'se':float(s),'p':float(q)} for name,co,s,q in zip(names,b,se,p)}

def _prior_mills(t):
    return np.exp(-.5*t*t-.5*np.log(2*np.pi)-special.log_ndtr(t))

def _prior_tobit(x,profit,scale):
    y=np.maximum(profit,0)/1000.;floor=y==0
    def parts(p):
        sigma=np.exp(p[-1]);eta=x@p[:-1];r=(y-eta)/sigma
        ll=-.5*r*r-.5*np.log(2*np.pi)-p[-1];ll[floor]=special.log_ndtr(r[floor])
        location=r.copy();location[floor]=-_prior_mills(r[floor])
        logs=r*r-1;logs[floor]=location[floor]*r[floor]
        return ll,np.column_stack([x*(location/sigma)[:,None],logs])
    b=np.linalg.lstsq(x,y,rcond=None)[0];start=np.r_[b,np.log(np.std(y-x@b))]
    def objective(p):
        ll,s=parts(p);return -ll.mean(),-s.mean(0)
    fit=optimize.minimize(objective,start,jac=True,method='BFGS',options={'gtol':1e-9,'maxiter':1000})
    p=fit.x;ll,s=parts(p);gradient=np.abs(s.mean(0)).max()
    if gradient>1e-7:raise RuntimeError('Tobit did not reach a stationary point')
    h=-approx_fprime(p,lambda p:parts(p)[1].sum(0),epsilon=1e-5,centered=True)
    h=(h+h.T)/2;bread=np.linalg.inv(h)
    robust=bread@s.T@s@bread
    conversion=np.diag(1000/scale);beta=conversion@p[:-1]
    return {'n':len(y),'floor':int(floor.sum()),'positive':int((~floor).sum()),
            'sigma':float(1000*np.exp(p[-1])),
            'loglike':float(ll.sum()-(~floor).sum()*np.log(1000)),
            'model_based':_prior_table(beta,conversion@bread[:-1,:-1]@conversion,PRIOR_TERMS),
            'sandwich':_prior_table(beta,conversion@robust[:-1,:-1]@conversion,PRIOR_TERMS),
            'max_abs_average_score':float(gradient)}

def _prior_selection(x,y,z,active,good,scale,zscale,first):
    # Each row is an account. The outcome is potential profit under activation.
    zz=z[first];aa=active[first];xx=x[first];yy=y[first]
    observed=(aa==1)&good[first]
    fit=Probit(aa,zz).fit(method='newton',maxiter=100,disp=False)
    gamma=np.asarray(fit.params);index=zz[observed]@gamma
    lam=_prior_mills(index);d=np.column_stack([xx[observed],lam]);outcome=yy[observed]/1000
    theta=np.linalg.lstsq(d,outcome,rcond=None)[0];resid=outcome-d@theta
    bread=np.linalg.inv(d.T@d);n,k=d.shape;ng=len(gamma)
    conv=bread*(resid@resid)/(n-k)
    # Stack selection scores and outcome normal equations to propagate the
    # estimated IMR, allowing heteroskedasticity and cross-equation covariance.
    def moments(p):
        g,theta=p[:ng],p[ng:];idx=zz@g;sign=2*aa-1
        first_score=zz*(sign*_prior_mills(sign*idx))[:,None]
        current=np.column_stack([xx[observed],_prior_mills(idx[observed])])
        second=np.zeros((len(aa),k));second[observed]=current*(outcome-current@theta)[:,None]
        return np.column_stack([first_score,second])
    p=np.r_[gamma,theta];m=moments(p)
    jac=approx_fprime(p,lambda p:moments(p).sum(0),epsilon=1e-5,centered=True)
    influence=np.linalg.solve(jac,m.T);stack=influence@influence.T
    delta=lam*(lam+index);sigma2=np.mean(resid**2)+theta[-1]**2*delta.mean()
    variance=sigma2-theta[-1]**2*delta
    cross=(d.T*delta)@zz[observed]
    meat=(d.T*variance)@d+theta[-1]**2*cross@np.asarray(fit.cov_params())@cross.T
    tx=np.diag(np.r_[1000/scale,1000]);beta=tx@theta;names=PRIOR_TERMS+['IMR']
    return {'n_first':len(aa),'n_outcome':n,
            'first_stage_model':_prior_table(gamma/zscale,np.asarray(fit.cov_params())/zscale[:,None]/zscale[None,:],['intercept']+PRIOR_TERMS[2:]),
            'fixed_IMR_OLS':_prior_table(beta,tx@conv@tx,names,n-k),
            'conventional_two_step':_prior_table(beta,tx@bread@meat@bread@tx,names),
            'robust_stacked':_prior_table(beta,tx@stack[ng:,ng:]@tx,names),
            'sigma':float(1000*np.sqrt(sigma2)),'rho':float(theta[-1]/np.sqrt(sigma2))}

def run_prior(data,outdir):
    """Fit the profit models for Q11 and Q12 and save the results."""
    data=data.copy();data.columns=[str(s).strip().lower() for s in data.columns]
    values={k:np.asarray(data[k],float) for k in set(PRIOR_TERMS[1:]+['profit','active'])}
    n=len(data);active=values['active'];profit=values['profit'];good=np.isfinite(values['totalfee'])
    x=np.column_stack([np.ones(n)]+[values[k] for k in PRIOR_TERMS[1:]])
    scale=np.array([1,100,1,1,10000,1,1,1,1,1,1,1],float);x=x/scale
    inds=[0]+list(range(2,len(PRIOR_TERMS)));z=x[:,inds];zscale=scale[inds]
    result={'tobit':_prior_tobit(x[good],profit[good],scale),
            'selection_all9000':_prior_selection(x,profit,z,active,good,scale,zscale,np.ones(n,bool)),
            'selection_reference8987':_prior_selection(x,profit,z,active,good,scale,zscale,good),
            'interpretation':{'tobit':'Zero-floor sensitivity: max(recorded profit,0); latent coefficients are not activation effects.',
                'selection':'Profit under card usage; active outcome sample, all-account first-stage probit, no excluded selection predictor.'}}
    beta=np.array([result['tobit']['model_based'][k]['coefficient'] for k in PRIOR_TERMS])
    raw=x[good]*scale;prob=stats.norm.cdf(-(raw@beta)/result['tobit']['sigma'])
    result['tobit']['floor_calibration']={}
    for val,name in [(1,'active'),(0,'inactive')]:
        mask=active[good]==val
        result['tobit']['floor_calibration'][name]={'n':int(mask.sum()),'observed':float((profit[good][mask]<=0).mean()),'predicted':float(prob[mask].mean())}
    # Profile the scale at the published Assignment 3 coefficients for comparison.
    published=np.array([-695.2121,5.2959,-174.4649,-362.4555,.0535,62.1894,
                        262.8690,-440.4814,-460.6114,211.4606,345.5608,-357.5883])
    observed_profit=np.maximum(profit[good],0);floor=observed_profit==0
    eta=(x[good]*scale)@published
    def published_nll(log_sigma):
        sigma=np.exp(log_sigma);res=(observed_profit-eta)/sigma
        ll=stats.norm.logpdf(res)-log_sigma
        ll[floor]=special.log_ndtr(res[floor])
        return -float(ll.sum())
    profile=optimize.minimize_scalar(published_nll,bounds=(np.log(100),np.log(10000)),method='bounded',options={'xatol':1e-12})
    if not profile.success:raise RuntimeError('Published-vector scale profiling failed')
    result['tobit']['published_vector_profile']={'sigma':float(np.exp(profile.x)),
        'loglike':float(-profile.fun),'loglike_gap':float(result['tobit']['loglike']+profile.fun)}
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    (outdir/'prior_models.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path('cc_data2.xls'));ap.add_argument('--out',type=Path,default=Path('results'))
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    d,info=load_data(args.data);d.describe().T.to_csv(args.out/'descriptive.csv');d.isna().sum().to_csv(args.out/'missing.csv')
    r=estimate_binary(d,args.out);r['data']=info
    r['versions']={'python':platform.python_version(),**{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','statsmodels','scikit-learn','matplotlib','xlrd']}}
    benchmark_comparison(r,args.out)
    r['prior']=run_prior(d,args.out)
    save_json(r,args.out/'results.json')
    print(f'Completed: {len(d)} activity observations; outputs in {args.out}')
if __name__=='__main__': main()
