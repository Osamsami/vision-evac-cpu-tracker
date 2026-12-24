"""Overnight E: train-only shortlist, validation-only choice, disjoint test, then source sensitivity."""
from pathlib import Path
import sys, os, json, traceback
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from prepare_inputs import (ROOT, DEST, CV, COLAB, sha, json_new, valid_tracks,
    make_input, load_ground_truth, pixels_to_world)
from run_experiments import run_group, MODEL
from analysis_verified import save

def note(attempt, stage, error=None, **kw):
    with (attempt/"events.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,
                   error=error,**kw),default=str)+"\n")
    print(stage,error or "OK",kw,flush=True)

def safe_group(attempt,row,candidates,seeds,console,tag):
    try:
        return run_group(attempt,row,candidates,seeds,console,tag,None)
    except Exception as exc:
        note(attempt,tag,repr(exc),input_id=row.input_id,traceback=traceback.format_exc())
        return pd.DataFrame()

def write_csv(folder,name,data):
    data.to_csv(folder/name,index=False,mode="x")

def rank(metrics):
    return metrics.groupby(["param","input_id"],as_index=False).objective.mean().groupby(
        "param",as_index=False).objective.mean().sort_values(["objective","param"])

def summarize(attempt,metrics,freeze,name):
    if not len(metrics): return
    metrics=metrics.copy()
    metrics["baseline_flow"]=freeze["baseline_k"]*metrics.width_m
    metrics["baseline_flow_abs_error"]=(metrics.baseline_flow-metrics.observed_gate_flow).abs()
    write_csv(attempt,name+"_per_seed.csv",metrics)
    keys=["input_id","recording","split","kind","method","width_m","neck_length_m","ticks","duration_s",
          "initial_agents","scheduled_arrivals","admitted_total","observed_gate_count","observed_gate_flow",
          "observed_exit_count","baseline_flow","baseline_flow_abs_error"]
    measures=["simulated_gate_count","simulated_gate_flow","gate_flow_abs_error","simulated_exit_count",
              "exit_count_abs_error","queue_mae","gate_cumulative_mae","objective","active_final"]
    groups=metrics.groupby(keys,dropna=False)
    out=groups[measures].agg(["mean","std"]).reset_index()
    out.columns=["_".join(c).rstrip("_") if isinstance(c,tuple) else c for c in out.columns]
    count=groups.seed.nunique().reset_index(name="n_seeds")
    out=out.merge(count,on=keys,how="left",validate="one_to_one")
    assert out.n_seeds.eq(5).all()
    out["abs_error_of_mean_flow"]=(out.simulated_gate_flow_mean-out.observed_gate_flow).abs()
    write_csv(attempt,name+"_summary.csv",out)
    return out

def build_recordings(attempt,inventory,protocol):
    rows=[]
    for rec in inventory[inventory.abm_split.isin(["train","validation","test"])].itertuples():
        try:
            src=ROOT/rec.trajectory_path
            gt=valid_tracks(load_ground_truth(src))
            start,last=int(gt.frame.min()),int(gt.frame.max())
            if rec.run_id=="4D030": last=min(last,1529)
            ticks=min(protocol["calibration_max_ticks"], (last-start+1)//5)
            assert ticks>=protocol["min_ticks"], (rec.recording,ticks)
            make_input(attempt,rows,rec,"recording","petrack",src,gt,gt,start,ticks)
        except Exception as e: note(attempt,"recording_prepare",repr(e),recording=rec.recording)
    manifest=pd.DataFrame(rows)
    write_csv(attempt,"recording_input_manifest.csv",manifest)
    return manifest

def fine_tuned_clip(attempt,clip,rec):
    # Own new outputs only, exact export and ByteTrack settings, no model training.
    sys.path.insert(0,str(CV/"part_d_laptop"))
    import benchmark_cpu as b
    import cv2
    assert b.sha(b.MODEL)==json.loads((CV/"part_d_laptop/parity_20261219T163401400666Z/receipt.json").read_text())["onnx_sha256"]
    backend=b.OrtBackend()
    start,end=int(clip.start_frame),int(clip.end_frame)
    cap=cv2.VideoCapture(str(ROOT/rec.local_video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    assert int(cap.get(cv2.CAP_PROP_POS_FRAMES))==start
    rows=[]
    try:
        for f in range(start,end+1):
            ok,im=cap.read()
            if not ok or im.shape!=(3000,4000,3): raise RuntimeError(f"Source read failed {f}")
            im=im[b.ROI[1]:b.ROI[3],b.ROI[0]:b.ROI[2]]
            rows.extend((f,*x) for x in b.predict(im,backend))
    finally: cap.release()
    det=pd.DataFrame(rows,columns=b.DET)
    track=b.track(det,list(range(start,end+1)),b.COEF,b.F["tracker"],1)
    folder=attempt/"fine_tuned_clip_tracks";folder.mkdir(exist_ok=True)
    path=folder/(clip.clip_id+"_selected_onnx_tracks.csv")
    track.to_csv(path,index=False,mode="x")
    det.to_csv(folder/(clip.clip_id+"_detections.csv"),index=False,mode="x")
    json_new(folder/(clip.clip_id+"_provenance.json"),dict(model_sha256=b.sha(b.MODEL),
        hardware=b.HARDWARE,seed=123,tracker=b.F["tracker"],frames=[start,end],source=rec.local_video_path))
    return path

def build_comparison(attempt,inventory):
    clips=pd.read_csv(ROOT/"data/clips/legacy/clips_manifest.csv")
    rows=[]; mapping=CV/"mapping_train_only.json"
    coeff=np.asarray(json.loads(mapping.read_text(encoding="utf-8-sig"))["coefficients"])
    for clip in clips.itertuples():
        rec=next(inventory[inventory.recording==Path(clip.video).stem].itertuples())
        start,end=int(clip.start_frame),int(clip.end_frame)
        ticks=(end-start+1)//5
        gt_src=ROOT/rec.trajectory_path
        gt=valid_tracks(load_ground_truth(gt_src,start,end))
        sources={"petrack":gt_src,
            "video_wholeframe":ROOT/f"data/processed/cv/legacy/cv/full640_{clip.clip_id}.csv",
            "tiles3":ROOT/f"data/processed/cv/legacy/cv/tiles3_{clip.clip_id}.csv",
            "green_hat":ROOT/f"data/processed/cv/legacy/cv/hats_{clip.clip_id}.csv"}
        # C05 uses the exact same exported CPU model/seed from the accepted run.
        if clip.clip_id=="C05":
            path=CV/"part_d_laptop/dual_benchmark_20261219T163520439282Z/onnxruntime/stride1_repeat1/attempt_20261219T164015035660Z/tracks.csv"
            if path.is_file(): sources["fine_tuned_seed123"]=path
        if "fine_tuned_seed123" not in sources:
            try: sources["fine_tuned_seed123"]=fine_tuned_clip(attempt,clip,rec)
            except Exception as exc: note(attempt,"fine_tuned_clip",repr(exc),clip=clip.clip_id)
        for method,src in sources.items():
            try:
                if method=="petrack": table=gt
                else:
                    table=pd.read_csv(src).rename(columns={"track_id":"id"})
                    if method!="fine_tuned_seed123":
                        table[["x","y"]]=pixels_to_world(table[["x_px","y_px"]].to_numpy(),coeff)
                    table=valid_tracks(table)
                # Preserve true split and separate clip identity.
                make_input(attempt,rows,rec,"cv_comparison",method,src,table,gt,start,ticks,
                           mapping if method!="petrack" else None,clip_id=clip.clip_id)
            except Exception as exc: note(attempt,"comparison_prepare",repr(exc),clip=clip.clip_id,method=method)
    manifest=pd.DataFrame(rows)
    write_csv(attempt,"comparison_input_manifest.csv",manifest)
    return manifest

def main():
    attempt=DEST/("experiment_overnight_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    attempt.mkdir()
    protocol=json.loads((DEST/"protocol.json").read_text(encoding="utf-8-sig"))
    protocol.update(selection="train-only screening; top 2 candidates; validation-only choice; test once after freeze")
    protocol["comparison"]="5 historical C clips on 3 videos; separate split labels; same frozen parameters"
    json_new(attempt/"protocol_frozen.json",protocol)
    json_new(attempt/"inventory_receipt.json",dict(inventory_sha256=sha(DEST/"recording_inventory_split.csv"),
                 model_sha256=sha(MODEL)))
    inventory=pd.read_csv(DEST/"recording_inventory_split.csv",keep_default_na=False)
    seeds=protocol["fixed_seeds"]; candidates=protocol["parameter_candidates"]
    console=Path(os.environ["ProgramFiles"])/"NetLogo 7.0.4/NetLogo_Console.exe"
    manifest=build_recordings(attempt,inventory,protocol)
    train=manifest[manifest.split=="train"]; val=manifest[manifest.split=="validation"]; test=manifest[manifest.split=="test"]
    if not console.is_file() or len(train)!=8:
        note(attempt,"NetLogo unavailable or training inputs incomplete",str(console),training_inputs=len(train)); return
    smoke=safe_group(attempt,next(train.itertuples()),candidates[:1],seeds[:1],console,"smoke")
    if len(smoke)!=1:
        note(attempt,"smoke failed; calibration cannot be verified","skipped dependent runs"); return
    tm=pd.concat([safe_group(attempt,r,candidates,seeds,console,"training") for r in train.itertuples()],ignore_index=True)
    write_csv(attempt,"training_per_seed.csv",tm)
    if len(tm)!=200:
        note(attempt,"training incomplete","no valid shortlist",completed=len(tm)); return
    ranking=rank(tm)
    write_csv(attempt,"training_ranking.csv",ranking)
    shortlist=[next(c for c in candidates if c["key"]==key) for key in ranking.param.iloc[:2]]
    k=float(np.dot(train.width_m,train.observed_gate_flow)/np.dot(train.width_m,train.width_m))
    json_new(attempt/"training_shortlist.json",dict(candidates=shortlist,k=k,training_recordings=sorted(train.recording),
                   training_runs=len(tm),seeds=seeds))
    vm=pd.concat([safe_group(attempt,r,shortlist,seeds,console,"validation") for r in val.itertuples()],ignore_index=True)
    write_csv(attempt,"validation_selection_per_seed.csv",vm)
    if len(vm)!=40 or len(val)!=4:
        note(attempt,"validation incomplete","no verified selection; test skipped",completed=len(vm)); return
    vrank=rank(vm);write_csv(attempt,"validation_ranking.csv",vrank)
    winner=next(c for c in shortlist if c["key"]==vrank.param.iloc[0])
    freeze=dict(winner=winner,baseline_k=k,training_ids=sorted(train.input_id),
        validation_ids=sorted(val.input_id),seeds=seeds,training_runs=len(tm),validation_runs=len(vm),
        selection="validation-only selection among training shortlist",test_used_for_selection=False)
    json_new(attempt/"frozen_calibration.json",freeze)
    summarize(attempt,vm[vm.param==winner["key"]],freeze,"validation_selected")
    hm=pd.concat([safe_group(attempt,r,[winner],seeds,console,"test") for r in test.itertuples()],ignore_index=True)
    test_summary=summarize(attempt,hm,freeze,"test")
    if test_summary is not None and len(test_summary)==5 and len(hm)==25:
        write_csv(attempt,"baseline_comparison.csv",pd.DataFrame([dict(split="test",recordings=5,
            seeds_per_recording=5,abm_mae=float(test_summary.abs_error_of_mean_flow.mean()),
            baseline_mae=float(test_summary.baseline_flow_abs_error.mean()),baseline_k=k)]))
    else: note(attempt,"test incomplete","no aggregate baseline claim",completed=len(hm))
    comparison=build_comparison(attempt,inventory)
    if len(comparison):
        cm=pd.concat([safe_group(attempt,r,[winner],seeds,console,"source_comparison") for r in comparison.itertuples()],ignore_index=True)
        summarize(attempt,cm,freeze,"source_comparison")
    else: cm=pd.DataFrame()
    json_new(attempt/"completed.json",dict(training_runs=len(tm),validation_runs=len(vm),test_runs=len(hm),
        source_comparison_runs=len(cm),expected_source_comparison_runs=125,
        complete=len(hm)==25 and len(cm)==125))
    print("E RESULTS",attempt,flush=True)

if __name__=="__main__": main()
