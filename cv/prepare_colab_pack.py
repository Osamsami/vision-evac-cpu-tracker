"""Generate a 0.19 m label variant from existing coordinates and pack local Colab inputs."""
from __future__ import annotations
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from evaluate_unified import ROOT, OUT, load_ground_truth, write_new
import generate_labels as labelgen
from verify_labels import verify_label_file

TIGHT_M=0.19


def tight_labels():
    manifest=pd.read_csv(OUT/"training_image_manifest_compact.csv")
    specs=pd.read_csv(ROOT/"data/splits/recordings.csv")
    coef=np.asarray(json.loads((OUT/"mapping_train_only.json").read_text())["coefficients"])
    gt={r.recording:{int(frame):g[["x","y"]].to_numpy() for frame,g in
         load_ground_truth(ROOT/r.trajectory_path).groupby("frame")}
         for r in specs.itertuples()}
    diagnostics=[]
    paths={}
    old_size=labelgen.HEAD_M
    try:
        labelgen.HEAD_M=TIGHT_M
        for (recording,frame),group in manifest.groupby(["recording","frame"],sort=False):
            xy=gt[recording][int(frame)]
            boxes,_,valid=labelgen.projected_boxes(xy,coef,4000,3000)
            dims=boxes[:,2:]-boxes[:,:2]
            diagnostics.append({"recording":recording,"split":group.split.iloc[0],"frame":frame,
                                "reference_positions":len(xy),"projected_boxes":len(boxes),
                                "rejected":int((~valid).sum()),"head_side_m":TIGHT_M,
                                "median_width_px":float(np.median(dims[:,0])) if len(dims) else np.nan,
                                "median_height_px":float(np.median(dims[:,1])) if len(dims) else np.nan})
            for idx,r in group.iterrows():
                rect=(r.source_x0,r.source_y0,r.source_x1,r.source_y1)
                cropped=labelgen.crop_boxes(boxes,rect)
                w,h=rect[2]-rect[0],rect[3]-rect[1]
                scaled=cropped*np.array([r.image_width/w,r.image_height/h,r.image_width/w,r.image_height/h])
                original=ROOT/r.petrack_label_path
                target=original.parent.parent.parent/"tight_labels"/r.split/original.name
                labelgen.save_labels(target,scaled,int(r.image_width),int(r.image_height))
                verify_label_file(target,len(scaled))
                paths[idx]=(target.relative_to(ROOT).as_posix(),len(scaled))
            if len(diagnostics)%100==0:
                print(f"Tight labels: {len(diagnostics)}/957 source frames",flush=True)
    finally:
        labelgen.HEAD_M=old_size
    manifest["tight_label_path"]=[paths[i][0] for i in manifest.index]
    manifest["tight_boxes"]=[paths[i][1] for i in manifest.index]
    write_new(manifest,OUT/"training_image_manifest_colab.csv")
    d=pd.DataFrame(diagnostics)
    write_new(d,OUT/"tight_label_quality_by_frame.csv")
    write_new(d.groupby(["recording","split"],as_index=False).agg(source_frames=("frame","count"),
              reference_positions=("reference_positions","sum"),projected_boxes=("projected_boxes","sum"),
              rejected=("rejected","sum"),median_frame_width_px=("median_width_px","median"),
              median_frame_height_px=("median_height_px","median")),OUT/"tight_label_summary.csv")
    write_new(manifest.groupby(["split","form"],as_index=False).agg(images=("image_path","count"),
               original_boxes=("petrack_boxes","sum"),tight_boxes=("tight_boxes","sum")),
               OUT/"box_variant_data_counts.csv")
    print("Prepared and checked tight labels without decoding any video.",flush=True)


def file_sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def pack():
    manifest=pd.read_csv(OUT/"training_image_manifest_colab.csv")
    spec=pd.read_csv(ROOT/"data/splits/recordings.csv")
    paths=set(manifest.image_path)|set(manifest.petrack_label_path)|set(manifest.tight_label_path)|set(manifest.hat_label_path)
    paths|=set(spec.trajectory_path)|set(spec.loc[spec.split.ne("train"),"video_path"])
    paths|={"data/splits/recordings.csv","cv/evaluate_unified.py","cv/colab_runtime.py",
            "cv/mapping.py","cv/evaluation.py","cv/test_evaluate_unified.py","data/weights/yolov8s.pt"}
    for name in ["training_image_manifest_colab.csv","recording_decode_counts.csv","sampled_frames.csv",
                 "mapping_train_only.json","tile_selection.json","label_quality_summary.csv",
                 "tight_label_summary.csv","box_variant_data_counts.csv","baseline_0p5.csv",
                 "baseline_summary.csv","model_sources.csv"]:
        paths.add((OUT/name).relative_to(ROOT).as_posix())
    paths=sorted(paths)
    destination=OUT/"visionevac_colab_data.zip"
    if destination.exists():
        raise FileExistsError(destination)
    archive_manifest=[]
    with zipfile.ZipFile(destination,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for i,relative in enumerate(paths,1):
            p=(ROOT/relative).resolve()
            if not p.is_relative_to(ROOT.resolve()) or not p.is_file():
                raise ValueError(relative)
            sha=file_sha(p)
            compress=zipfile.ZIP_STORED if p.suffix.lower() in {".jpg",".mp4"} else zipfile.ZIP_DEFLATED
            z.write(p,relative,compress_type=compress)
            archive_manifest.append({"path":relative,"bytes":p.stat().st_size,"sha256":sha})
            if i%2500==0: print(f"Data ZIP: {i}/{len(paths)} files",flush=True)
        z.writestr("pack_manifest.csv",pd.DataFrame(archive_manifest).to_csv(index=False))
    with zipfile.ZipFile(destination) as z:
        assert len(z.namelist())==len(paths)+1
        assert len(set(z.namelist()))==len(z.namelist())
        assert z.testzip() is None
        archived=pd.read_csv(z.open("pack_manifest.csv"))
        for r in archived.itertuples():
            with z.open(r.path) as f: assert hashlib.file_digest(f,"sha256").hexdigest()==r.sha256
    write_new(pd.DataFrame([{"file":destination.relative_to(ROOT).as_posix(),"bytes":destination.stat().st_size,
              "sha256":file_sha(destination),"files":len(paths)+1,
              "source_images":len(manifest),"tight_head_m":TIGHT_M}]),OUT/"colab_pack_receipt.csv")
    print(f"Verified local data ZIP: {destination}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pack-only",action="store_true")
    p.add_argument("--labels-only",action="store_true")
    a=p.parse_args()
    if not a.pack_only: tight_labels()
    if not a.labels_only: pack()
