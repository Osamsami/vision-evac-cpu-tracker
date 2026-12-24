"""Phase 3: immutable BehaviorSpace groups, 1 thread, training freeze before evaluation."""
import argparse, json, os, subprocess, time
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd
from analysis_verified import ROOT, METRICS, save, verify_table, calibrate, summarize

DEST=ROOT/"data/processed/netlogo/verified_dec20"
MODEL=Path(__file__).with_name("bottleneck_calibratable.nlogo")

def run_group(attempt, row, candidates, seeds, console, tag, deadline):
    base=attempt/"groups"/tag/row.input_id
    base.mkdir(parents=True,exist_ok=True)
    for previous in sorted(base.glob("attempt_*"),reverse=True):
        if (previous/"verified.json").is_file():
            return verify_table(previous/"behaviorspace.csv",row,seeds,candidates)
    if deadline is not None and time.monotonic()>=deadline:
        raise RuntimeError("Timebox reached before next group; no partial comparison is final.")
    folder=base/("attempt_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    folder.mkdir()
    root=ET.Element("experiments")
    exp=ET.SubElement(root,"experiment",name="bottleneck",repetitions="1",
                      sequentialRunOrder="true",runMetricsEveryStep="true",timeLimit=str(row.ticks))
    ET.SubElement(exp,"setup").text="setup"
    ET.SubElement(exp,"go").text="go"
    metrics=ET.SubElement(exp,"metrics")
    for name in METRICS:
        ET.SubElement(metrics,"metric").text=name
    constants=ET.SubElement(exp,"constants")
    for name, values in [("input-key",['"'+(ROOT/row.input_path).as_posix()+'"']),
                         ("param-key",['"'+c["key"]+'"' for c in candidates]),
                         ("seed-value",[str(s) for s in seeds])]:
        valueset=ET.SubElement(constants,"enumeratedValueSet",variable=name)
        for val in values: ET.SubElement(valueset,"value",value=val)
    config=folder/"experiment.xml"
    ET.ElementTree(root).write(config,encoding="utf-8",xml_declaration=True)
    path=folder/"behaviorspace.csv"
    cmd=[str(console),"--headless","--model",str(MODEL),"--setup-file",str(config),
         "--experiment","bottleneck","--table",str(path),"--threads","1"]
    print("START",tag,row.input_id,len(candidates)*len(seeds),"runs",flush=True)
    started=time.monotonic()
    with (folder/"console.log").open("x",encoding="utf-8") as log:
        subprocess.run(cmd,cwd=MODEL.parent,stdout=log,stderr=subprocess.STDOUT,check=True,
                       timeout=max(1,deadline-time.monotonic()) if deadline else None)
    result=verify_table(path,row,seeds,candidates)
    save(folder/"verified.json",dict(wall_s=time.monotonic()-started,
        verified_runs=len(result),ticks=row.ticks,seeds=seeds,candidates=candidates,command=cmd))
    print("VERIFIED",row.input_id,"seconds",round(time.monotonic()-started,1),flush=True)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("attempt",type=Path)
    p.add_argument("--confirm-phase3",action="store_true",required=True)
    p.add_argument("--netlogo-home",type=Path,default=Path(os.environ["ProgramFiles"])/"NetLogo 7.0.4")
    p.add_argument("--max-minutes",type=float)
    args=p.parse_args()
    attempt=args.attempt.resolve()
    assert attempt.parent==DEST and attempt.name.startswith("experiment_")
    console=args.netlogo_home/"NetLogo_Console.exe"
    assert console.is_file(),console
    protocol=json.loads((attempt/"protocol_frozen.json").read_text())
    manifest=pd.read_csv(attempt/"input_manifest.csv")
    assert manifest.input_id.is_unique
    train=manifest[(manifest.kind=="recording") & (manifest.split=="train")]
    candidates=protocol["parameter_candidates"]; seeds=protocol["fixed_seeds"]
    deadline=time.monotonic()+args.max_minutes*60 if args.max_minutes else None
    assert len(train)==8 and len(seeds)==5 and len(candidates)==5
    first=next(train.itertuples())
    run_group(attempt,first,candidates[:1],seeds[:1],console,"smoke",deadline)
    result=pd.concat([run_group(attempt,row,candidates,seeds,console,"training",deadline)
                     for row in train.itertuples()],ignore_index=True)
    if not (attempt/"training_per_seed.csv").exists():
        result.to_csv(attempt/"training_per_seed.csv",index=False,mode="x")
    frozen=attempt/"frozen_calibration.json"
    if frozen.exists():
        freeze=json.loads(frozen.read_text())
        assert freeze["training_ids"]==sorted(train.input_id) and freeze["seeds"]==seeds
    else:
        freeze=calibrate(attempt,result,protocol,manifest)
    hold=manifest[((manifest.kind=="recording") & manifest.split.isin(["validation","test"])) |
                  (manifest.kind=="cv_comparison")]
    assert len(hold)==14
    heldout=pd.concat([run_group(attempt,row,[freeze["winner"]],seeds,console,"heldout",deadline)
                       for row in hold.itertuples()],ignore_index=True)
    summarize(attempt,heldout,freeze)
    save(attempt/"completed.json",dict(training_runs=len(result),heldout_runs=len(heldout),smoke_runs=1,
        status="verified",model=str(MODEL.relative_to(ROOT))))
    print("ALL GROUPS VERIFIED",attempt,flush=True)

if __name__=="__main__":
    main()
