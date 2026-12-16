# Fish annotator

`scripts/fish_annotator.py` is a desktop tool (DearPyGui) for fixing up the model's skeletons on a recording and for
confirming the labels you made in VR. It writes the labels that training reads.

```
uv run --group train python scripts/fish_annotator.py --svo <recording.svo2> --start
```

Weights default to `outputs/fishnet/fishnet_main_1f.pt`, and the calibration and depth mode default to the ones the weights
were trained with. You can also pick them with the buttons and press Start session. Use `3f` weights if you want the temporal
model to make the predictions.

## What you see

Left: the frame with the skeleton as draggable points, and the fork length in cm. This view sets where a point is in the image.
Right: the point cloud from above, x to the right and distance from the camera up, centred on the fish. This view sets x and z.
Both update while you drag. Hover over a point to highlight it and see its name, click and drag to move it. While you hold a
point it goes see-through. By default the top-down drag moves the point freely in x and z (so it also shifts in the image);
"top-down drag: depth only" keeps it on its camera ray so it only changes distance.

The bar under the views is the whole list of frames to go through, grey for not reviewed, green confirmed, blue empty and
orange needs VR. Click it to jump. Zoom with the wheel over a view, or turn off "zoom to the fish" to see everything.

## Keys

| key | does |
|---|---|
| A / D | previous / next unreviewed frame |
| Shift + A / D | previous / next frame in the list, whatever its state |
| Space | the prediction is right: confirm, go to the next unreviewed frame |
| E | no fish here: mark empty and go on |
| Q | send to VR (bad read, or a fish the model missed) and go on |
| Z / X | undo / redo; it takes you back to the frame |

Dragging a point confirms the frame with your edit, so you don't need Space after it. You can't add or remove fish: if the
model got the number of fish wrong, press Q.

## The list of frames

It is built from three kinds of frame and grows while the scan runs.

- **vr**: every frame from your VR sessions of this recording (including the ones you marked empty). They start as
  not reviewed.
- **model**: scanned frames where the model sees a fish at or above the threshold (0.3 by default). Overlapping skeletons are
  merged first: two predictions closer than 100 mm on average keep only the higher scoring one. In a run of fish frames the list
  keeps one about every 30 frames (a second), and never within 15 frames of a frame that is already listed, so the model's frames
  after one of your VR labels come about a second later, for as long as the fish is predicted.
- **probe**: in stretches with nothing listed nearby, one frame per 30 frames, the scanned frame where the model's best score is
  highest, which is the one it is least sure is empty. Space or E marks a probe empty. Q means there is a fish: it goes to the
  VR list. All three numbers are sliders in the window.

How the scan works: while you work, a background thread runs the model on every 5th frame of the recording, in order, and saves
the predictions to `outputs/annotator/<key>.scan.json`. Reading a frame takes about 33 ms (NEURAL_PLUS depth included) and the model
about 20 ms, so a 25,000 frame recording is scanned in the background while you review. Frames you are about to see are read
first and the next few unreviewed frames are prefetched. The scan is a cache: it is redone if the weights change, and it is
safe to delete.

## What is saved

One working file per recording, `outputs/annotator/<recording>__<calibration>__<depth mode>.json`, saved after every decision. It is
created on the first Start session and imports your VR labels at that point (the VR files are never changed; importing again
only adds frames that are not in the file yet). Each frame has a state:

- not reviewed: a VR label waiting for you; never used for training
- confirmed: you checked it (and fixed it if needed); used for training
- empty: you checked there is no fish; used for training as a negative
- needs VR: a bad read, or a fish the model missed; kept out of training until you fix it in VR

"Export needs-VR list" writes `<key>.needs_vr.json` with those frames and the reason. The VR tool doesn't read that file yet.

## Training

`discover_sources` in `fishnet_data.py` uses the working file instead of the VR sessions for any recording that has one. Only
confirmed and empty frames are training data. So once you open a recording here, training on it uses only what you have
confirmed so far, and a recording you haven't opened still trains on its VR labels as before.

## Not verified

The window was driven by a script (simulated mouse drags, keys, undo, marks, the scan, the saved file) on a real recording,
but not by hand. Not tried: `3f` weights in the scan, other depth modes, corrupted frames in the recording, a recording with no VR
session, reopening a half-finished session.
