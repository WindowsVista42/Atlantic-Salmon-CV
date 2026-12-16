# Fish keypoints

Six points per fish, placed head to tail. They were defined with expert input. The reference photo has one red line per point:

![6 keypoint positions](fish%20annotation%20keypoints.png)

1. snout tip: front of the head
2. head / gill cover: back of the head
3. front body: widest part, a bit ahead of mid-length
4. rear body: near the anal fin
5. caudal peduncle: narrowest part before the tail
6. tail fork: the notch of the tail

Each point goes inside the fish. Picture a plane cutting the fish at right angles to its length at the red line, and put
the point at the centre of that cross-section, not on the skin. The depth sensor sees the skin, so it reads nearer than the
label.

The old 4-point sessions are still on disk but are not used for training, because points 2 and 4 don't exist in them. The list
is defined in `scripts/atlantic_salmon_cv/annotations.py` (annotation tool) and `fish_model.py` (model), and the tool refuses to
resume a session whose list differs.

`notebooks/annotation_lengths.ipynb` and the architecture diagram scripts still assume 4 points.
