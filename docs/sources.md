# Sources behind the project

What ideas the project took from outside work, where each one is used, and how well it was checked. BibTeX for everything marked with a key is in `references.bib` in this folder. A plain-language summary of each paper, written as a learning guide, is in `paper-summaries.md`.

## How the sources were checked

- **Read:** the paper was downloaded from arXiv and the passages the project relies on were found by searching its text. Not every page was read.
- **Metadata:** the authors, title, and DOI were checked through the publisher, arXiv, or PubMed record. The paper itself was not read in full.
- **Not verified:** a link was found but its details could not be confirmed.

Venue and year fields for the arXiv-first papers in `references.bib` were written from memory of the published versions. Check them before submitting.

## Papers behind the pose model

| Source (BibTeX key) | Idea | How it is used | Where in the repo | Checked |
|---|---|---|---|---|
| [CenterNet, Zhou et al. 2019](https://arxiv.org/abs/1904.07850) (`zhou2019objects`) | Center heatmap, penalty-reduced focal loss, 3x3 max-pool peak picking, stride-4 output, joint offsets regressed from the center, a depth head | The whole one-stage design. We changed it to 3D keypoints, with a log-depth per keypoint and a 3D loss | `scripts/atlantic_salmon_cv/fish_model.py` (`SkeletonNet`, `decode_maps`), `fishnet_data.py` (`make_targets`), `fishnet_train.py` (`fish_loss`) | Read |
| [ConvNeXt, Liu et al. 2022](https://arxiv.org/abs/2201.03545) (`liu2022convnet`) | Modern convnet with a patchify stem, separate downsampling layers, widths 96/192/384/768 for Tiny | The encoder, loaded through timm, with the first layer widened to 5 channels | `fish_model.py` (`timm.create_model`, `_widen_stem`) | Read |
| [Feature Pyramid Networks, Lin et al. 2017](https://arxiv.org/abs/1612.03144) (`lin2017feature`) | Top-down pathway with 1x1 lateral connections merged by addition | Merges the four encoder stages into one stride-4 map. We keep one output scale, where FPN predicts at every level | `fish_model.py` (`features()`) | Read |
| [Focal Loss, Lin et al. 2017](https://arxiv.org/abs/1708.02002) (`lin2017focal`) | Down-weight easy examples under extreme class imbalance | Heatmap loss, in the CenterNet form | `fishnet_train.py` (`fish_loss`) | Read |
| [AdamW](https://arxiv.org/abs/1711.05101) (`loshchilov2019decoupled`), [SGDR](https://arxiv.org/abs/1608.03983) (`loshchilov2017sgdr`), [GELU](https://arxiv.org/abs/1606.08415) (`hendrycks2016gaussian`) | Optimizer, cosine learning-rate decay, nonlinearity | Standard training setup: one cosine cycle with no restarts, GELU in the heads | `fishnet_train.py` (`train`), `fish_model.py` (heads) | Read |
| ImageNet (`deng2009imagenet`), [timm](https://github.com/huggingface/pytorch-image-models) (`wightman2019timm`) | Pretrained weights and the model library | The encoder starts from ImageNet weights, loaded through timm | `fish_model.py` | Not read |
| Hourglass (`newell2016stacked`), DLA (`yu2018deep`), CornerNet (`law2018cornernet`) | CenterNet's other backbones and its Gaussian-radius rule | Named for comparison in the writeup. We use none of them | not in the code | Not read |

## Pretraining

| Source (BibTeX key) | Idea | How it is used | Where | Checked |
|---|---|---|---|---|
| [SimMIM, Xie et al. 2022](https://arxiv.org/abs/2111.09886) (`xie2022simmim`) | Random block masking, regress the raw masked pixels with a light head and an L1 loss | The closest match to our autoencoder. Ours differs: 40x40 blocks, 50% masked, extra weight on non-background pixels, depth included | `rgbd_ae.py` (`AENet`, `ae_loss`) | Read |
| [Masked Autoencoders, He et al. 2022](https://arxiv.org/abs/2111.06377) (`he2022masked`) | Mask most of the image and reconstruct it | The general idea only. We do not use its encoder-without-mask-tokens design | `rgbd_ae.py` | Read |
| [ConvNeXt V2, Woo et al. 2023](https://arxiv.org/abs/2301.00808) (`woo2023convnext`) | Sparse-convolution masked autoencoder, to stop the network copying visible pixels from the masked region. On ImageNet-1K their ablation gives 83.7% with sparse convolutions and 79.3% without. They also describe an alternative: a binary mask before and after each dense convolution, with the same numerical effect | Considered and not used. We use plain ConvNeXt with dense convolutions on blanked inputs, the setup their ablation found worse. Untested on our data | not in the code | Read |
| [MultiMAE, Bachmann et al. 2022](https://arxiv.org/abs/2204.01678) (`bachmann2022multimae`) | Masked autoencoding of several modalities together (RGB, depth, semantic maps) with a transformer | Shows that masked pretraining on RGB plus depth already exists. We did not use it | not in the code | Abstract and first pages read |

### How original the autoencoder is

None of its parts is new. The recipe (random block masking, pixel regression with an L1 loss, light head) is SimMIM, and masked pretraining of RGB plus depth exists in MultiMAE. What is ours is the adaptation: the validity mask as an input channel, 40x40 blocks blanked across all five channels, extra weight on pixels that differ from a per-recording background (the tank is static and fish are a few percent of the pixels), and transfer of the encoder and pyramid into a CenterNet-style pose network. In the paper, describe it as an adaptation of SimMIM-style masked pretraining to RGB-D underwater video.

A possibly better option exists for the ConvNeXt part. ConvNeXt V2 reports that dense convolutions on a blanked image let the network leak information from masked regions, and fixes it with sparse convolutions or a mask before and after each dense convolution. We use plain dense convolutions. Whether this matters for pose from a few hundred labeled fish is untested. We also have no ablation against any alternative: the only evidence is that the autoencoder start beat the ImageNet start by modest, noisy margins. Cheap ablations on our own choices (mask ratio, block size, foreground weight) and the masked-convolution variant are listed as possible future experiments.

## Partial annotation (the "no fish here" mask)

| Source (BibTeX key) | Idea | How it is used | Where | Checked |
|---|---|---|---|---|
| [OpenPose, Cao et al.](https://arxiv.org/abs/1812.08008) (`cao2021openpose`) | A binary mask W that is zero where the annotation is missing, multiplied into the loss | Basis for masking the negative heatmap term | `fishnet_mask.py`, the `lm` mask in `fish_loss` | Read |
| [HigherHRNet, Cheng et al.](https://arxiv.org/abs/1908.10357) (`cheng2020higherhrnet`) | The same masked-heatmap-loss idea, in the released code | Found by search. The paper does not describe the mask. The repo's `lib/core/loss.py` multiplies the heatmap loss by one | same | Paper and code read |
| [Background Recalibration Loss, Zhang et al.](https://arxiv.org/abs/2002.05274) (`zhang2020solving`) | Unlabeled objects treated as background hurt detectors | Supporting evidence that the masking is needed | same | Read |

The capsule shape around each fish, with its width tapering by body position, is our own design. It was not taken from a paper.

## Fish and animal pose work

Found by search to check what already exists. These back the framing of the paper, not any code.

| Source (BibTeX key) | What it is | Checked |
|---|---|---|
| [Fish keypoint detection for offshore aquaculture, Frontiers in Marine Science 2025](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2025.1619457/full) (`li2025fish`) | 2D fish keypoints with a PCA shape constraint | Metadata |
| [Fish keypoint benchmark, IJCAI 2024](https://ijcai.org/proceedings/2024/816) (`liu2024benchmarking`) | Dataset and metric for 2D fish keypoints, 22 keypoints on several species | Metadata, first page read |
| [MFLD-net, Aquatic Ecology 2023](https://link.springer.com/article/10.1007/s10452-023-10044-8) (`saleh2023mfld`) | Lightweight fish landmark detection for morphometry. An earlier note of mine called this the "Lite-HRNet fish keypoint pipeline"; the DOI record gives the title MFLD-net | Metadata |
| [Automatic recognition of fish species and length with underwater stereo vision, Fishes 2022](https://doi.org/10.3390/fishes7060326) (`deng2022automatic`) | Keypoints R-CNN for species and length from a stereo system | Metadata |
| [Underwater Plectropomus leopardus measurement, Scientific Reports 2025](https://doi.org/10.1038/s41598-025-08863-w) (`liu2025automated`) | Automated phenotype measurement through a cylinder | Metadata |
| [Growth monitoring of small freshwater fish via stereo vision, arXiv 2026](https://arxiv.org/abs/2603.06421) (`seibold2026noninvasive`) | Refraction-aware stereo length estimation | Metadata |
| [DeepLabCut](https://doi.org/10.1038/s41593-018-0209-y) (`mathis2018deeplabcut`), [Anipose](https://doi.org/10.1016/j.celrep.2021.109730) (`karashchuk2021anipose`) | 2D animal pose, and multi-camera 3D triangulation on top of it | Metadata |
| [FishKeypoints, Zhang et al. 2026, Computers and Electronics in Agriculture](https://doi.org/10.1016/j.compag.2026.111852) (`zhang2026fishkeypoints`), PDF in `docs/Zhang_etal_2026.pdf` | The closest prior work: salmon keypoints from a stereo camera for length. Two stages: YOLOv8 oriented-box detection, then a YOLOv8 keypoint model on each cropped fish with the background blacked out, then passive stereo triangulation. Evaluated against a weight-length relationship and sonar. Its discussion names a single-step model and more keypoints for body curvature as future work | Read in full. See the comparison section below | Read |
| [A patent on 3D skeletons of aquatic animals](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12725351), [a Mediterranean netpen abstract on Zenodo](https://zenodo.org/records/7544190/files/Abstract_Voskakis.pdf) | Related work found in the first search | Not verified. Not in `references.bib` |

### How the FishKeypoints paper compares to this project

Same goal, different design. They detect each fish with an oriented box, crop it, find 2D keypoints (mouth, gill, fins, caudal fin) in the crop, then triangulate from a stereo pair. Length is the straight line from the mouth to the caudal fin. We predict six 3D keypoints directly from one RGB-D frame, with depth from the ZED SDK, and report fork and path length.

Things their paper says that apply to us:
- Their straight-line length underestimates bent fish and they suggest more keypoints along the body. Our six keypoints and path length address this.
- They name a single-step multi-task model as future work, noting it would need a large training set. Our partial-annotation mask and autoencoder pretraining are our answer to small labeled data, but we have not shown that it matches a two-stage design.
- They note that missing labels in crowded frames distort precision and recall, which is the problem our masked negatives address.
- Their measurements were stated as standard length against a fork-length reference. Our keypoints include the caudal peduncle, so a standard length could be computed too.

Their length results (about 39 +/- 13 cm and 56 +/- 27 cm against reference means of 41 and 63 cm) are population means against a weight-length curve, not per-fish errors, so they cannot be compared with our 4-7% error against human labels. In the paper, cite them as prior work and do not claim to be the first to estimate salmon length from keypoints.

## Depth and RGB-D pose work (humans, animals, fish)

Searched to answer "has this been done": humans, other animals, and fish. A search cannot prove that nothing exists, so the paper should say "to our knowledge, we found no prior work that..." and not claim there is none.

| Source (BibTeX key) | What it does | Relevance to us | Checked |
|---|---|---|---|
| [Shotton et al. 2011](https://doi.org/10.1109/CVPR.2011.5995316) (`shotton2011real`) | Kinect body tracking. Classifies every pixel of one depth image into a body part, then turns the part labels into 3D joint proposals. Runs at 200 frames per second | The segmentation-first route that our design drops. Human pose later moved to heatmaps and direct regression | Read |
| [V2V-PoseNet, Moon et al. 2018](https://arxiv.org/abs/1711.07399) (`moon2018v2v`) | 3D hand and human pose from one depth map by predicting a likelihood for every cell of a 3D voxel grid | Its abstract argues that regressing 3D coordinates from a 2D depth image is hard because of perspective distortion. We use a 2D depth channel and back-project with the camera intrinsics, which is a different route | Abstract and first page read |
| [RGBD-Dog, Kearney et al. 2020](https://arxiv.org/abs/2004.07788) (`kearney2020rgbd`) | Canine 3D pose from Kinect v2. A stacked hourglass network takes 256x256 depth images and predicts three heatmaps per joint (xy, yz, xz planes), from which the 3D joints are read. Trained on synthetic depth images rendered from motion-capture dogs with a Kinect noise model. A pose prior refines the result. At test time an RGB-derived mask is used to isolate the dog | The closest animal precedent for 3D pose directly from depth with a network. It also uses a mask step, which we do not | Read |
| [Deng et al. 2024 survey](https://arxiv.org/abs/2410.09312) (`deng2024multimodal`) | Survey of multi-modal animal pose estimation | Says RGB-D animal pose is promising but "has not yet been widely adopted", because of data and hardware limits. Lists RGB-D, thermal, and multi-sensor datasets. Its one-line description of RGBD-Dog (2D joints from RGB, lifted with a latent-variable model) does not match the paper itself, so follow the paper | Read the RGB-D and multi-modal sections |
| [Ma et al. 2025](https://doi.org/10.62617/mcb1545) (`ma2025fry`) | Grass carp fry, 20-100 mm, imaged from above with an RGB-D camera. 2D keypoints with a modified YOLOv8n-pose, lifted to 3D with the depth map, plus a biomechanics step | The closest fish use of RGB-D. It finds keypoints in 2D and looks up depth, where we predict 3D keypoints in one network | Abstract read |
| [Mei et al. 2021](https://arxiv.org/abs/2102.04639) (`mei2021absolute`) | Monocular absolute 3D fish pose and length from a 2D segmentation mask and a fish template, for longline fishing | A segmentation-based route to 3D fish pose, with no depth sensor | Abstract read |
| Tuna ([Martinez-Peiro et al. 2026](https://doi.org/10.1016/j.compag.2026.112072), `martinezpeiro2026tuna`) and sea bream ([Kylili et al. 2026](https://doi.org/10.1016/j.aquaeng.2026.102705), `kylili2026seabream`) | Stereo vision with keypoint detection for fish measurement | Same two-step pattern: 2D keypoints, then lift with stereo | Metadata only |
| Livestock: [Du et al. 2022](https://doi.org/10.1016/j.compag.2022.107059) (`du2022livestock`), [Lu et al. 2022](https://doi.org/10.1016/j.biosystemseng.2021.12.013) (`lu2022fusion`), [Yue et al. 2025](https://doi.org/10.1016/j.mlwa.2025.100662) (`yue2025cattle`) | Body measurement of cattle and pigs from depth cameras or Kinect, using 2D keypoints and point clouds | Same pattern in livestock | Metadata only |
| [Moon et al. 2019](https://doi.org/10.1109/ICCV.2019.01023) (`moon2019camera`) | Camera distance-aware 3D multi-person pose from a single RGB image: predicts a pixel position and a depth per person, then back-projects | Predicting pixel position and depth, then back-projecting with the camera matrix, is an established idea in human pose. Do not present it as new | Metadata only, not read |

Two corrections to earlier answers: the livestock paper I once attributed to "Luo et al. 2023" is actually Du et al. 2022, and the "Luo et al. 2023" paper that the survey describes (point-cloud keypoints plus a template mesh) was not identified. Do not cite it.

## Camera and tools

| Source | Used for | Where |
|---|---|---|
| [ZED depth modes documentation](https://www.stereolabs.com/docs/depth-sensing/depth-modes) (`stereolabs2024depthmodes`) | What NEURAL_LIGHT, NEURAL, and NEURAL_PLUS are | `rgbd_ae_light_small.ipynb`, `zed_io.py` |
| Stereolabs community posts: [custom OpenCV calibration makes depth wrong](https://community.stereolabs.com/t/zedx-mini-using-custom-opencv-calibration-makes-depth-wrong/9941), [depth sensing in water](https://community.stereolabs.com/t/the-problem-of-using-depth-sensing-module-in-water/2264), [underwater length accuracy](https://community.stereolabs.com/t/zed-2i-long-object-measurement-accuracy-issue-underwater/11344), [support article](https://support.stereolabs.com/hc/en-us/articles/360007395634) | Background for the underwater calibration work. The notes record that these are anecdotes, and that our own measurements are the reliable evidence | `docs/zed-calibration-notes.md` |
| [three.js](https://threejs.org) (`threejs`) with WebXR | The VR annotation tool, which runs in a headset browser with no install | `scripts/xr_web/` |

## What has no paper behind it

- **Underwater augmentation.** The haze, color cast, caustics, blur, and the fractal value noise used to corrupt depth come from my general knowledge. I did not consult underwater image-formation papers such as Sea-thru or the Jaffe-McGlamery model. Do not cite one for this.
- **Project work, not taken from a paper:** the five-channel input with a depth-validity mask, the block-wise train/validation split, the capsule-shaped loss mask, the GPU augmentation, and the speed measurements.

## Fetched but not used

The first session also fetched [a tom7 PDF](https://tom7.org/httpv/httpv.pdf) and a shared claude.ai conversation. Neither fed into any code or idea in the project.

## Notes on how the sources were found

- Most of the design (CenterNet, ConvNeXt, FPN, focal loss, the masked autoencoder) came from my own background knowledge during the sessions, and was checked against the downloaded papers afterward. It was not found by searching at the time.
- Two sets of web searches were run during the sessions: one for prior fish keypoint work (first session), and one for how pose and detection systems handle missing annotations (HigherHRNet, OpenPose, background recalibration). Everything else listed here was added afterward when you asked for the source list.
