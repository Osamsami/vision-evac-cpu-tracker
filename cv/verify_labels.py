"""Check the recording split, generated labels, image manifests and review gate."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image

from evaluate_unified import ROOT, OUT, SPLITS


def verify_label_file(path, expected_count):
    rows = Path(path).read_text(encoding="utf-8").splitlines()
    assert len(rows) == expected_count, (path, len(rows), expected_count)
    for row in rows:
        cls,cx,cy,w,h = map(float,row.split())
        assert cls == 0 and w > 0 and h > 0, path
        assert all(np.isfinite([cx,cy,w,h])), path
        assert cx-w/2 >= -1e-7 and cy-h/2 >= -1e-7, path
        assert cx+w/2 <= 1+1e-7 and cy+h/2 <= 1+1e-7, path


def verify():
    splits = pd.read_csv(ROOT/"data/splits/recordings.csv")
    assert dict(zip(splits.recording,splits.split)) == SPLITS
    images = pd.read_csv(OUT/"training_image_manifest.csv")
    source = pd.read_csv(OUT/"sampled_frames.csv")
    counts = pd.read_csv(OUT/"recording_decode_counts.csv")
    review = pd.read_csv(OUT/"label_review_manifest.csv")
    quality = pd.read_csv(OUT/"label_quality_by_frame.csv")
    metadata = json.loads((OUT/"mapping_train_only.json").read_text())
    assert metadata["recording"] == next(stem for stem,split in SPLITS.items() if split=="train")
    assert len(metadata["fit_frames"]) > 0 and len(metadata["coefficients"]) == 10
    assert not source.duplicated(["recording","frame"]).any()
    assert not images.image_path.duplicated().any()
    assert source.frame.mod(5).eq(0).all()
    assert source.split.eq(source.recording.map(SPLITS)).all()
    assert images.split.eq(images.recording.map(SPLITS)).all()
    assert review.split.eq(review.recording.map(SPLITS)).all()
    assert len(review)==30 and review.groupby("split").size().eq(10).all()
    assert set(review.density_bucket)=={"low","medium","high"}
    assert (quality.petrack_projected_boxes + quality.positions_rejected == quality.petrack_positions).all()
    assert counts.loc[counts.split.eq("test"),"partial_video"].all()
    for row in counts.itertuples():
        subset=source.loc[source.recording.eq(row.recording)]
        assert len(subset)==row.sampled_images and subset.frame.max()<=row.usable_last_frame
    assert len(images.loc[images.form.eq("full")])==len(source)
    assert images.loc[images.form.eq("crops")].groupby(["recording","frame"]).size().eq(len(metadata["tile_rectangles"])).all()
    for idx,row in enumerate(images.itertuples(),1):
        p=ROOT/row.image_path
        assert p.resolve().is_relative_to((OUT/"label_data").resolve())
        with Image.open(p) as im:
            assert im.size == (row.image_width,row.image_height)
            assert im.format=="JPEG"
        verify_label_file(ROOT/row.petrack_label_path,row.petrack_boxes)
        verify_label_file(ROOT/row.hat_label_path,row.hat_boxes)
        if idx%1000==0:
            print(f"Verified {idx}/{len(images)} image and label pairs",flush=True)
    for row in review.itertuples():
        with Image.open(ROOT/row.review_path) as im:
            im.verify()
    for row in splits.itertuples():
        with Image.open(OUT/"label_checks"/f"{row.split}_{row.recording}_grid.jpg") as im:
            im.verify()
    print(f"Verified {len(source)} source samples, {len(images)} images, {len(review)} review panels and the training-only mapping.",flush=True)


if __name__=="__main__":
    verify()
