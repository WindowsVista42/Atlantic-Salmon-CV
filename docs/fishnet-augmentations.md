# FishNet augmentations

Code: `scripts/atlantic_salmon_cv/fishnet_aug.py`. Every probability and range below is a field of `AugCfg`, and the values are
first guesses. `AugCfg().enabled(photometric=False)` turns a group off.

Augmentation is applied to training clips only. The clean validation set has none, and a second validation pass uses a fixed
seed with augmentation, to measure robustness. For `3f`, geometry is one random map shared by all three frames, and the other
groups are partly shared and partly independent per frame.

Order: geometry, then photometric, then depth corruption, then particle specks and sensor noise on the RGB.

## Geometry

Only geometry changes the labels and K, and it does so exactly.

- Flip (p 0.5): label x is mirrored.
- Zoom 0.8x to 1.25x and shift up to 20% of the image: acts like a change of focal length, so K changes and z doesn't.
- Roll (p 0.6, within 15 degrees): rotates about the optical axis, and labels rotate about z. Needs fx = fy.
- Depth scale (p 0.5, 0.86x to 1.16x): scales the scene about the camera. The image stays the same, and every depth value and
  label z scales with it, so the fish gets longer or shorter in mm. This pushes the net to read the depth channel instead of
  memorising fish size.

Fish centres are kept inside the image, and if no draw works after ten tries the clip is left unchanged. Borders are grey in RGB
and invalid in depth, and depth is warped with nearest-neighbour sampling.

## Photometric (RGB only)

- Exposure +/-0.7 stops, contrast 0.75 to 1.3, gamma 0.7 to 1.4.
- Saturation 0.55 to 1.3, hue +/-8 degrees, small per-channel gain.
- Underwater colour cast (p 0.5): red cut to 0.5 to 1.0, green and blue slightly varied.
- Haze (p 0.5): a blue-green veil that gets stronger with depth, using the clean depth map.
- Uneven lighting (p 0.6): mostly top-to-bottom gradient, vignette, an optional lamp spot and slow patches.
- Caustics (p 0.25): thin bright lines that move between frames.
- Defocus blur (p 0.3) and motion blur (p 0.15).
- Sensor noise, std up to 0.025, and a small exposure flicker between the frames of a clip.

## Depth

The smooth noise is fractal value noise: random grids at several scales, upsampled and summed. It does the job simplex noise
would, without a dependency. A patch is where a smooth noise field is above a threshold, and the threshold is set so that a
chosen share of the image is covered.

- White noise (p 0.8): per-pixel, 0.2% to 2% of the depth.
- Patchy smooth noise (p 0.6): smooth noise of 1% to 6% applied only inside patches covering 10% to 60% of the image.
- Noise holes (p 0.6): patches covering 0.3% to 12% of the image set to invalid.
- Speckle holes (p 0.5): 0.1% to 3% of pixels set to invalid, sometimes grown to 3x3.
- Particles (p 0.6): 3 to 80 blobs of radius 1 to 5 px that drift up to 5 px per frame. 60% are holes. The rest are a false
  near depth of 0.25 to 1.5 m, kept only when nearer than the real surface. Each also appears as a bright speck in the RGB.
  This imitates particles in the water.
- Blocks and stripes (p 0.4): rectangles and thin full-width or full-height stripes of invalid depth, like stereo failures.
- Whole-channel dropout (p 0.02): all depth invalid, so the net has to fall back to RGB.
- Temporal sharing: 0 to 80% of the smooth-noise variance is the same across the frames of a clip.

On real frames, new holes cover a median of 2.2% of the image (90th percentile 10.6%, max 24%), and the median depth change
is about 0.5%.

## Not implemented

Pasting fish onto other backgrounds, erasing patches in RGB only, shifting depth against RGB, and dropping a history frame in
`3f` clips.
