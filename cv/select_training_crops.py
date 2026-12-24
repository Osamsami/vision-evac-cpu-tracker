"""Select the smallest complete fixed ROI cover from precomputed native tiles.

This avoids training twice on nearly coincident end-aligned rows while
preserving every generated JPEG and label for provenance.
"""
from itertools import combinations
import json
import numpy as np
import pandas as pd

from evaluate_unified import OUT, write_new


def choose_cover(rects, roi):
    x0,y0,x1,y1=roi
    # Rectangle edges partition the ROI into cells. Testing every cell's
    # midpoint exactly determines coverage without allocating image masks.
    xs=sorted({x0,x1,*[v for r in rects for v in (r[0],r[2]) if x0<v<x1]})
    ys=sorted({y0,y1,*[v for r in rects for v in (r[1],r[3]) if y0<v<y1]})
    points=np.array([(a+b)/2 for a,b in zip(xs,xs[1:])])
    ypoints=np.array([(a+b)/2 for a,b in zip(ys,ys[1:])])
    grid=np.stack(np.meshgrid(points,ypoints),-1).reshape(-1,2)
    masks=np.array([(grid[:,0]>=a)&(grid[:,0]<c)&(grid[:,1]>=b)&(grid[:,1]<d) for a,b,c,d in rects])
    for n in range(1,len(rects)+1):
        for idx in combinations(range(len(rects)),n):
            if masks[list(idx)].any(axis=0).all():
                return idx
    raise RuntimeError("The existing tiles do not cover the declared ROI")


def main():
    config=json.loads((OUT/"mapping_train_only.json").read_text())
    selected=choose_cover(config["tile_rectangles"],config["roi_xyxy"])
    names={f"t{i:02d}" for i in selected}
    table=pd.read_csv(OUT/"training_image_manifest.csv")
    compact=table.loc[table.form.eq("full") | table.tile.isin(names)].copy()
    assert compact.loc[compact.form.eq("crops")].groupby(["recording","frame"]).size().eq(len(names)).all()
    write_new(compact,OUT/"training_image_manifest_compact.csv")
    summary=compact.groupby(["split","form"],as_index=False).agg(images=("image_path","count"),
           petrack_boxes=("petrack_boxes","sum"),hat_boxes=("hat_boxes","sum"))
    write_new(summary,OUT/"training_data_counts_compact.csv")
    with (OUT/"tile_selection.json").open("x",encoding="utf-8") as f:
        json.dump({"all_tile_count":len(config["tile_rectangles"]),"selected_tile_ids":sorted(names),
                   "selected_rectangles":[config["tile_rectangles"][i] for i in selected],
                   "selection_rule":"minimum complete coverage of the fixed training ROI; geometry only, no labels or held-out performance used"},f,indent=2)
    print("Compact complete cover:",sorted(names), flush=True)


if __name__=="__main__":
    main()
