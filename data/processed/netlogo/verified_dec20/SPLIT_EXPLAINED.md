# Recording-level split explained

There are 24 local PeTrack trajectory recordings. Width and neck length are filename values converted from centimetres to metres; the motivation level h is the supplied label, rather than an inferred score.

- Exclude 4D220, 4D230, 4D240, 4D251 (h2 with special 025/050/075/100 suffixes), 4D290 (he_slow), 4D291 (he), and 4D310 (he). Their labels indicate distinct conditions whose exact meaning cannot be inferred from names alone; do not pool them with ordinary h0/h1/h2 trials or tune selection on their outcomes.
- ABM training (8): 4D010, 4D050, 4D080, 4D090, 4D120, 4D130, 4D200, 4D300. Training-only simulation screening and training-only Q=k*w coefficient.
- ABM validation (4): 4D020, 4D040, 4D070, 4D110. Validation selects between the top two candidates screened on training. The validation score is therefore a selection score, not an independent generalization score.
- ABM test (5): 4D030, 4D060, 4D100, 4D210, 4D340. No test outcomes used for selection.
- CV uses only three local videos: 4D010 train, 4D020 validation, 4D030 test. These same recording assignments are unchanged in ABM. The other recordings have trajectories but no local video.
- The three local videos support five existing C windows: C01/C02 (4D010), C03/C04 (4D020), C05 (4D030). Use the same frozen parameters for all source comparisons. Report them with the correct split, without pooling them as independent held-out clips. 4D030 has a 1530-frame usable prefix and was historically explored; it is not a blind test. Historical windows were selected from known trajectory outcomes. Compare source sensitivity, not prospective generalization.

Full metadata: recording_inventory_split.csv in this directory. Same 0.50 m rule for CV position matching; ABM flow is a count of crossings through the geometry-specific entrance x=0 m.
