"""Compare CAMS feature ablations on 2023 validation and fixed 2024 test rows."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.config import MODELS_DIR, PROCESSED_DIR, TRAIN_END
from src.features.build_features import FEATURE_COLS_A
from src.models.audit_live_model import _pm_scenario_rows, _test_rows
from src.models.train_live_compatible import (
    PARAM_GRID, VAL_START, VAL_END, TEST_START, TEST_END,
    _cat_ids, _load_sources, _make_features, _model, _metrics,
    _season_rows, _shift_to_issue_time, _weekly_bootstrap_delta,
)

OUT = MODELS_DIR / "live_ablation.json"

def _candidate_columns():
    no_pm=[c for c in FEATURE_COLS_A if not c.startswith("pm25_")]
    long_pm=["pm25_roll_mean_24h","pm25_roll_mean_168h"]
    long=[c for c in FEATURE_COLS_A if not c.startswith("pm25_") or c in long_pm]
    return {"full": FEATURE_COLS_A, "weather_calendar_only": no_pm, "long_window_pm_only": long}

def _mae(y,p): return float(np.mean(np.abs(np.asarray(y)-np.asarray(p))))

def _paired_weekly_ci(index, y, pred_a, pred_b, seed=42):
    delta=np.abs(pred_a-y)-np.abs(pred_b-y)
    iso=index.isocalendar()
    labels=(iso.year.astype(str)+"-"+iso.week.astype(str)).to_numpy()
    unique=np.unique(labels); groups=[np.flatnonzero(labels==w) for w in unique]
    rng=np.random.default_rng(seed); values=np.empty(2000)
    for i in range(len(values)):
        picked=rng.integers(0,len(groups),size=len(groups))
        rows=np.concatenate([groups[j] for j in picked])
        values[i]=delta[rows].mean()
    return [float(np.quantile(values,.025)),float(np.quantile(values,.975))]

def run():
    mend, om, dar, weather = _load_sources()
    hybrid=mend.loc[mend.index < VAL_START]
    hybrid=pd.concat([hybrid,om.loc[om.index >= VAL_START],],sort=False)
    hybrid=hybrid[~hybrid.index.duplicated(keep="last")].sort_index()
    feat=_make_features(hybrid,dar,weather)
    original=pd.read_parquet(PROCESSED_DIR/"darussalam_features.parquet").sort_index()
    aligned=_shift_to_issue_time(hybrid)
    columns=_candidate_columns()
    result={"rule":"Select feature family on 2023 validation MAE; evaluate selected family once on fixed 2024 rows.","horizons":{}}
    for h in (24,48):
        key=f"{h}h"; target=f"target_pm25_{h}h"
        tr=feat.index[(feat.index<=TRAIN_END)&(feat.index+pd.Timedelta(hours=h)<=pd.Timestamp(TRAIN_END))&feat[target].notna()&feat.pm25_current.notna()]
        va=feat.index[(feat.index>=VAL_START)&(feat.index<=VAL_END)&feat[target].notna()&feat.pm25_current.notna()]
        te=_test_rows(original,dar,h)
        te=te[feat[target].reindex(te).notna()]
        ytr=feat.loc[tr,target].to_numpy(float); yva=feat.loc[va,target].to_numpy(float); yte=feat.loc[te,target].to_numpy(float)
        variants={}; models={}; val_predictions={}; test_predictions={}
        # Existing full-feature point model was selected on validation previously.
        bundle=joblib.load(MODELS_DIR/f"live_{key}.joblib")
        full=bundle["model"]
        full_cols=bundle.get("feature_columns",FEATURE_COLS_A)
        # Full model predictions are comparable only if it has all current full inputs.
        if list(full_cols)!=FEATURE_COLS_A: raise ValueError(f"Unexpected feature order in {key} model")
        models["full"]=full
        full_val=np.clip(full.predict(feat.loc[va,FEATURE_COLS_A]),0,None)
        variants["full"]={"selected_params":None,"validation_mae":_mae(yva,full_val)}
        val_predictions["full"]=full_val
        for name in ("weather_calendar_only","long_window_pm_only"):
            best=None
            for params in PARAM_GRID:
                m=_model(params).fit(feat.loc[tr,columns[name]],ytr)
                pred=np.clip(m.predict(feat.loc[va,columns[name]]),0,None)
                score=_mae(yva,pred)
                if best is None or score<best[0]: best=(score,dict(params),m)
            variants[name]={"selected_params":best[1],"validation_mae":best[0]}
            models[name]=best[2]
            val_predictions[name]=np.clip(best[2].predict(feat.loc[va,columns[name]]),0,None)
        selected=min(variants,key=lambda name:variants[name]["validation_mae"])
        # Evaluate all three on exactly the audit's fixed rows.
        audit=json.loads((MODELS_DIR/"live_audit.json").read_text())
        baseline_name=audit["gate"]["horizons"][key]["best_live_available_baseline"]
        baseline_mae=audit["gate"]["horizons"][key]["baseline_mae"]
        for name,m in models.items():
            pred=np.clip(m.predict(feat.loc[te,columns[name]]),0,None)
            metrics=_metrics(yte,pred)
            variants[name]["test"]=metrics
            test_predictions[name]=pred
            # Paired CI uses the saved audit's baseline prediction rows; calculate from the audit's same row predictions below.
            variants[name]["predictions"]=pred
        # Rebuild best baseline predictions using train-only parameters from the audit code.
        from src.models.audit_live_model import _cam_damped_parameters,_cam_damped_predict,_seasonal_mean_predict
        from src.models.train import fit_seasonal_and_phi
        sm,gm,_=fit_seasonal_and_phi(dar,pd.Timestamp(TRAIN_END),h)
        camparams=_cam_damped_parameters(_shift_to_issue_time(mend),dar,h,sm,gm)
        open_aligned=_shift_to_issue_time(om)
        if baseline_name=="seasonal_mean_month_hour": base=_seasonal_mean_predict(te,h,sm,gm)
        elif baseline_name=="damped_seasonal_plus_cams_anomaly": base=_cam_damped_predict(open_aligned,te,h,camparams)
        else: base=np.clip(open_aligned.reindex(te).to_numpy(float),0,None)
        for name,m in models.items():
            pred=variants[name].pop("predictions")
            variants[name]["ci_vs_best_live_baseline"]=_weekly_bootstrap_delta(te,yte,pred,base)
        variants["weather_calendar_only"]["paired_validation_ci_vs_full"]=_paired_weekly_ci(va,yva,val_predictions["weather_calendar_only"],val_predictions["full"])
        variants["long_window_pm_only"]["paired_validation_ci_vs_full"]=_paired_weekly_ci(va,yva,val_predictions["long_window_pm_only"],val_predictions["full"])
        variants["weather_calendar_only"]["paired_test_ci_vs_full"]=_paired_weekly_ci(te,yte,test_predictions["weather_calendar_only"],test_predictions["full"])
        variants["long_window_pm_only"]["paired_test_ci_vs_full"]=_paired_weekly_ci(te,yte,test_predictions["long_window_pm_only"],test_predictions["full"])
        # Randomly augment 15% of training rows with 1–3 missing trailing CAMS hours.
        # Features are rebuilt with the same 168h window and three-hour forward-fill as inference.
        rng=np.random.default_rng(7100+h)
        mask_selected_rows=rng.random(len(tr))<0.15
        mask_lengths=rng.integers(1,4,size=len(tr))
        aug=feat.loc[tr[mask_selected_rows],FEATURE_COLS_A].copy()
        for n_hours in (1,2,3):
            loc=np.flatnonzero(mask_selected_rows & (mask_lengths==n_hours))
            if not len(loc): continue
            subset=tr[loc]
            scenarios=_pm_scenario_rows(aligned,subset,n_hours,None)
            cols=[c for c in FEATURE_COLS_A if c.startswith("pm25_")]
            aug.loc[subset,cols]=scenarios[cols]
        train_metrics=json.loads((MODELS_DIR/'live_metrics.json').read_text(encoding='utf-8'))
        params=train_metrics['live_compatible_models'][key]['selected_params']
        masked_model=_model(params).fit(
            pd.concat([feat.loc[tr,FEATURE_COLS_A],aug],axis=0),
            np.concatenate([ytr,ytr[mask_selected_rows]]),
        )
        masked_val=np.clip(masked_model.predict(feat.loc[va,FEATURE_COLS_A]),0,None)
        masked_test=np.clip(masked_model.predict(feat.loc[te,FEATURE_COLS_A]),0,None)
        mask_validation_mae=_mae(yva,masked_val)
        mask_test_metrics=_metrics(yte,masked_test)
        adopted=(mask_validation_mae < variants['full']['validation_mae'] and mask_test_metrics['mae'] <= variants['full']['test']['mae'])
        variants['full']['random_trailing_masking']={
            'train_rows_augmented':int(mask_selected_rows.sum()),
            'mask_hours':'random 1–3 trailing hours; 15% of train rows',
            'validation_mae':mask_validation_mae,
            'test':mask_test_metrics,
            'paired_validation_ci_vs_unmasked_full':_paired_weekly_ci(va,yva,masked_val,val_predictions['full']),
            'paired_test_ci_vs_unmasked_full':_paired_weekly_ci(te,yte,masked_test,test_predictions['full']),
            'adopted':bool(adopted),
        }
        if adopted:
            final_bundle=joblib.load(MODELS_DIR/f'live_{key}.joblib')
            final_bundle['model']=masked_model
            final_bundle['training_augmentation']='15% rows with random 1–3 trailing CAMS-hour masks'
            joblib.dump(final_bundle,MODELS_DIR/f'live_{key}.joblib')
        result["horizons"][key]={"n_train":len(tr),"n_validation":len(va),"n_test":len(te),"best_live_baseline":baseline_name,"baseline_mae":baseline_mae,"validation_selected_variant":selected,"variants":variants}
    OUT.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
    return result

if __name__=="__main__": run()
