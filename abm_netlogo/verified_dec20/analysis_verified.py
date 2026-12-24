"""Verify BehaviorSpace records and compute recording-level metrics. Phase 3 only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METRICS = ["queue-length","active-agents","cumulative-exits","entered-agents",
           "cumulative-entrances","desired-speed-m-s","min-spacing-m"]

def save(path, obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,allow_nan=False)

def verify_table(path, row, seeds, candidates):
    with path.open(encoding="utf-8-sig",errors="strict") as f:
        skip = next(i for i,line in enumerate(f) if line.startswith('"[run number]"') or line.startswith('[run number]'))
    data = pd.read_csv(path,skiprows=skip)
    assert set(METRICS+["[run number]","[step]","param-key","seed-value"]).issubset(data.columns)
    data["param-key"] = data["param-key"].astype(str).str.strip('"')
    expected = {(c["key"],s) for c in candidates for s in seeds}
    observed=set()
    records=[]
    folder=ROOT/row.input_path
    ref=pd.read_csv(folder/"reference.csv")
    arrival=pd.read_csv(folder/"arrivals.csv").tick.to_numpy()
    param_map={c["key"]:c for c in candidates}
    for _, group in data.groupby("[run number]"):
        g=group.sort_values("[step]")
        assert len(g)==row.ticks+1 and np.array_equal(g["[step]"],np.arange(row.ticks+1))
        assert all(g[c].nunique()==1 for c in ["param-key","seed-value","desired-speed-m-s","min-spacing-m"])
        param,seed=g["param-key"].iloc[0],int(g["seed-value"].iloc[0])
        assert (param,seed) in expected and (param,seed) not in observed
        observed.add((param,seed))
        assert np.isclose(g["desired-speed-m-s"].iloc[0],param_map[param]["desired_speed_m_s"])
        assert np.isclose(g["min-spacing-m"].iloc[0],param_map[param]["min_spacing_m"])
        q,active,exits,entered,gate=(g[k].to_numpy() for k in METRICS[:5])
        assert all(np.isfinite(a).all() and (a>=0).all() and (a==a.astype(int)).all()
                   for a in [q,active,exits,entered,gate])
        assert np.array_equal(entered,row.initial_agents+np.searchsorted(arrival,np.arange(row.ticks+1),side="left"))
        assert np.array_equal(active+exits,entered)
        assert (q<=active).all() and (gate<=entered).all()
        assert (np.diff(exits)>=0).all() and (np.diff(gate)>=0).all()
        assert gate[0]==0 and exits[0]==0
        q_mae=float(np.abs(q-ref.observed_queue.to_numpy()).mean())
        gate_mae=float(np.abs(gate-ref.observed_gate.to_numpy()).mean())
        objective=.5*q_mae/max(1,int(ref.observed_queue.max()))+.5*gate_mae/max(1,int(ref.observed_gate.iloc[-1]))
        observed_exit = row.observed_exit_count
        records.append(dict(input_id=row.input_id,recording=row.recording,split=row.split,
             kind=row.kind,method=row.method,param=param,seed=seed,width_m=row.width_m,
             neck_length_m=row.neck_length_m,ticks=row.ticks,duration_s=row.duration_s,
             initial_agents=row.initial_agents,scheduled_arrivals=row.scheduled_arrivals,
             admitted_total=int(entered[-1]),active_final=int(active[-1]),queue_final=int(q[-1]),
             queue_mae=q_mae,gate_cumulative_mae=gate_mae,objective=objective,
             simulated_gate_count=int(gate[-1]),observed_gate_count=row.observed_gate_count,
             simulated_gate_flow=float(gate[-1]/row.duration_s),observed_gate_flow=row.observed_gate_flow,
             gate_flow_abs_error=abs(float(gate[-1]/row.duration_s)-row.observed_gate_flow),
             simulated_exit_count=int(exits[-1]),observed_exit_count=observed_exit,
             exit_count_abs_error=(abs(int(exits[-1])-observed_exit) if pd.notna(observed_exit) else np.nan),
             source_file=path.relative_to(ROOT).as_posix()))
    assert observed==expected, (observed,expected)
    return pd.DataFrame(records)

def calibrate(attempt, train_metrics, protocol, manifest):
    train=manifest[(manifest.kind=="recording") & (manifest.split=="train")]
    seeds=protocol["fixed_seeds"]; candidates=protocol["parameter_candidates"]
    assert len(train)==8 and set(train_metrics.input_id)==set(train.input_id)
    assert len(train_metrics)==len(train)*len(seeds)*len(candidates)
    assert set(train_metrics.split)=={"train"}
    assert train_metrics.groupby(["input_id","param"]).seed.nunique().eq(len(seeds)).all()
    ranking=train_metrics.groupby(["param","input_id"],as_index=False).objective.mean().groupby("param",as_index=False).objective.mean()
    ranking=ranking.sort_values(["objective","param"])
    ranking.to_csv(attempt/"training_ranking.csv",index=False,mode="x")
    k=float(np.dot(train.width_m,train.observed_gate_flow)/np.dot(train.width_m,train.width_m))
    winner=next(c for c in candidates if c["key"]==ranking.param.iloc[0])
    freeze=dict(winner=winner,baseline_k=k,baseline_formula="Q=k*w",training_ids=sorted(train.input_id),
                seeds=seeds,training_runs=len(train_metrics),objective=protocol["calibration_objective"],
                validation_used_for_selection=False,test_used_for_selection=False)
    save(attempt/"frozen_calibration.json",freeze)
    return freeze

def summarize(attempt, metrics, freeze):
    assert len(metrics)==(4+5+5)*5
    assert metrics.groupby("input_id").seed.nunique().eq(5).all()
    metrics=metrics.copy()
    metrics["baseline_flow"]=freeze["baseline_k"]*metrics.width_m
    metrics["baseline_flow_abs_error"]=(metrics.baseline_flow-metrics.observed_gate_flow).abs()
    metrics.to_csv(attempt/"heldout_per_seed.csv",index=False,mode="x")
    keys=["input_id","recording","split","kind","method","width_m","neck_length_m","ticks","duration_s",
          "initial_agents","scheduled_arrivals","admitted_total","observed_gate_count","observed_gate_flow",
          "observed_exit_count","baseline_flow","baseline_flow_abs_error"]
    measures=["simulated_gate_count","simulated_gate_flow","gate_flow_abs_error","simulated_exit_count",
              "exit_count_abs_error","queue_mae","gate_cumulative_mae","objective","active_final"]
    out=metrics.groupby(keys,dropna=False)[measures].agg(["mean","std"]).reset_index()
    out.columns=["_".join(c).rstrip("_") if isinstance(c,tuple) else c for c in out.columns]
    out["n_seeds"]=5
    out["abs_error_of_mean_flow"]=(out.simulated_gate_flow_mean-out.observed_gate_flow).abs()
    out.to_csv(attempt/"heldout_recording_summary.csv",index=False,mode="x")
    test=out[(out.kind=="recording") & (out.split=="test")]
    val=out[(out.kind=="recording") & (out.split=="validation")]
    assert len(test)==5 and len(val)==4
    comparisons=[]
    for split, group in [("validation",val),("test",test)]:
        comparisons.append(dict(split=split,recordings=len(group),seeds_per_recording=5,
            abm_mae=float(group.abs_error_of_mean_flow.mean()),
            baseline_mae=float(group.baseline_flow_abs_error.mean()),baseline_k=freeze["baseline_k"]))
    pd.DataFrame(comparisons).to_csv(attempt/"baseline_comparison.csv",index=False,mode="x")
    sensitivity=out[out.kind=="cv_comparison"]
    assert len(sensitivity)==5
    sensitivity.to_csv(attempt/"C05_input_comparison.csv",index=False,mode="x")
