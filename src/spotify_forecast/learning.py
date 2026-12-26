"""Train on past dates and freeze model choice and prediction bands before testing."""
import gc
from datetime import date,timedelta
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score,brier_score_loss

from .panel import ASSETS,CACHE,ROOT,START,CUTOFF,END,LIVE,FULL,MARKETS,period,extract

TRAIN_END=date(2026,3,23)
SELECT_END=date(2026,4,8)
REPORT=ROOT/"reports"


def metrics(y,p):
    delta=y.astype(float)-p
    return dict(n=len(y),mae=float(np.abs(delta).mean()),rmse=float(np.sqrt(np.mean(delta**2))),
                wape=float(np.abs(delta).sum()/y.sum(dtype=float)) if y.sum() else None,
                r2=float(1-np.sum(delta**2)/np.sum((y.astype(float)-np.mean(y,dtype=float))**2))
                if np.ptp(y)>0 else None)


def features(batch,name):
    size=len(FULL) if name=="full" else len(LIVE)
    return batch[:,3:3+size]


def predict(model,x):
    return model.predict(x,num_threads=3)


def stream_count(origin,growth):
    return np.maximum(0,np.expm1(np.log1p(np.asarray(origin,dtype=float))+growth))


def band_groups(x):
    return np.isfinite(x[:,3]).astype(int)*2+(x[:,5]>.8).astype(int)


def bands(x,origin,growth,widths):
    widths=np.asarray(widths)[band_groups(x)]
    return stream_count(origin,growth-widths),stream_count(origin,growth+widths)


def fit_model(train,name,loss):
    labels=train[:,2]
    mask=np.isfinite(labels)
    if name=="retention":
        y=mask.astype(int)
        x=features(train,name)
    else:
        y=np.log1p(labels[mask])-np.log1p(train[mask,0])
        x=features(train,name)[mask]
    data=lgb.Dataset(x,label=y,categorical_feature=[0,1],feature_name=FULL if name=="full" else LIVE)
    params=dict(objective=loss,num_leaves=31,learning_rate=.08,min_data_in_leaf=150,
                lambda_l2=8,verbosity=-1,deterministic=True,force_col_wise=True,seed=42,
                num_threads=3,max_bin=127)
    return lgb.train(params,data,num_boost_round=140 if name!="retention" else 90)


def train_models():
    train=period(START,TRAIN_END)
    select=period(TRAIN_END+timedelta(days=1),SELECT_END)
    cal=period(SELECT_END+timedelta(days=1),CUTOFF-timedelta(days=1))
    select=select[np.isfinite(select[:,2])]
    cal=cal[np.isfinite(cal[:,2])]
    info=dict(train_end=str(TRAIN_END),selection_end=str(SELECT_END),calibration_end=str(CUTOFF-timedelta(days=1)),
              n_train=len(train),n_selection=len(select),n_calibration=len(cal),trials={},models={})
    for name in ["live","full","retention"]:
        target=ASSETS/f"{name}.txt"
        if name=="retention":
            model=fit_model(train,name,"binary")
            model.save_model(str(target))
            info["models"][name]={"loss":"binary"}
        else:
            trials={}
            for loss in ["regression","regression_l1"]:
                model=fit_model(train,name,loss)
                change=predict(model,features(select,name))
                trials[loss]=metrics(select[:,2],stream_count(select[:,0],change))
                if min(trials,key=lambda k:trials[k]["mae"])==loss:
                    model.save_model(str(target))
                print(name,loss,trials[loss],flush=True)
                del model
                gc.collect()
            info["trials"][name]=trials
            best=lgb.Booster(model_file=str(target))
            x=features(cal,name)
            err=np.abs(np.log1p(cal[:,2])-np.log1p(cal[:,0])-predict(best,x))
            widths=[float(np.quantile(err[band_groups(x)==k],.9,method="higher")) for k in range(4)]
            info["models"][name]=dict(loss=min(trials,key=lambda k:trials[k]["mae"]),widths=widths)
        info["models"][name]["sha256"]=hashlib.sha256(target.read_bytes()).hexdigest()
    (ASSETS/"models.json").write_text(json.dumps(info,indent=2))
    print("Saved development choices",flush=True)


def load_model(name):
    meta=json.loads((ASSETS/"models.json").read_text())["models"][name]
    path=ASSETS/f"{name}.txt"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta["sha256"]:
        raise ValueError("Trained model checksum changed")
    model=lgb.Booster(model_file=str(path))
    if model.feature_name()!=(FULL if name=="full" else LIVE):
        raise ValueError("Feature contract mismatch")
    return model,meta


def confirm(profile):
    models={k:load_model(k) for k in ("live","full","retention")}
    extract(profile,holdout=True)
    batch=period(CUTOFF,END)
    mask=np.isfinite(batch[:,2])
    y=batch[mask,2]
    origin=batch[mask,0]
    ret=predict(models["retention"][0],features(batch,"retention"))
    result=dict(start=str(CUTOFF),end=str(END),markets=len(MARKETS),candidates=len(batch),
        observed=len(y),persistence=metrics(y,origin),coverage=float(mask.mean()),
        duplicate_extras={s:json.loads((CACHE/f"extras-{s}.json").read_text()) for s in [str(START),str(CUTOFF)]},
        retention=dict(auc=float(roc_auc_score(mask,ret)),brier=float(brier_score_loss(mask,ret))))
    for name in ["live","full"]:
        model,meta=models[name]
        x=features(batch,name)
        # Forecast every origin, then score only labels that are actually reported.
        change=predict(model,x)[mask]
        p=stream_count(origin,change)
        lo,hi=bands(x[mask],origin,change,meta["widths"])
        common=np.isfinite(batch[mask,1])
        group=x[mask,0]
        result[name]=dict(metrics=metrics(y,p),improvement=float(1-np.abs(y-p).sum()/np.abs(y-origin).sum(dtype=float)),
            coverage_90=float(((lo<=y)&(y<=hi)).mean()),mean_width=float((hi-lo).mean()),
            shared=dict(model=metrics(y[common],p[common]),seasonal=metrics(y[common],batch[mask,1][common])),
            markets={m:dict(model=metrics(y[group==i],p[group==i]),yesterday=metrics(y[group==i],origin[group==i]))
                     for i,m in enumerate(MARKETS)})
        print(name,result[name]["metrics"],result[name]["improvement"],flush=True)
    REPORT.mkdir(exist_ok=True)
    (REPORT/"holdout.json").write_text(json.dumps(result,indent=2,allow_nan=False))

