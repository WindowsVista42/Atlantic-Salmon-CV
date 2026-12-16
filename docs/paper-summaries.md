# The papers behind this project, in plain terms

A short explanation of each paper we used, in an order that builds up the project. Each entry says what the paper does, then how it shows up in our work. BibTeX keys are in `references.bib`. The PDFs are in the `papers/` folder, named by first author, year, and topic. `sources.md` lists every source and how well I checked it.

I read the abstract of every paper and searched the text for the parts we rely on. I did not read every page.

## The pipeline in one picture

```
RGB-D frame (5 channels)
   -> ConvNeXt encoder            (ConvNeXt; starts from ImageNet, then from our masked autoencoder: MAE, SimMIM)
   -> feature pyramid             (FPN)
   -> three heads                 (CenterNet: heatmap, offsets, log-depth)
   -> peaks and back-projection   (CenterNet, plus the camera matrix)
   -> 3D keypoints -> length
Trained with: focal loss on the heatmap, a mask for unlabeled fish (OpenPose, HigherHRNet, BRL),
              AdamW, a cosine learning-rate schedule, GELU in the heads.
```

## 1. The model

### CenterNet, "Objects as Points" (Zhou et al. 2019)

Most object detectors propose thousands of candidate boxes and then sort out which are real. CenterNet does something simpler. It treats each object as a single point, the center of its box, and finds those points with a heatmap. The heatmap is a picture the network draws, with a bright spot wherever it thinks an object's center is. The picture is four times smaller than the input image, so each cell stands for a 4 by 4 block of pixels. A peak is any cell that is brighter than the eight cells around it. That one rule picks out the objects and removes duplicates, so there is no extra cleanup step.

Once you have the center, everything else is read off at that spot. Small extra outputs give the box size, the offset that fixes the rounding from the smaller grid, and for other tasks the depth or the positions of body joints. For human pose, the network predicts how far each joint is from the center. The heatmap is trained against a soft Gaussian blob placed on each true center. The loss is a version of the focal loss, described next, that goes easy on cells near a true center.

This is the base of our model. We keep the heatmap, the blobs, the 4x smaller grid, the small output heads, and the peak picking. We change what gets read at the peak. Instead of a box size, we read six keypoint offsets and a log-depth for each keypoint. We also add a loss on the final 3D positions. Two smaller differences: our heads use GELU where CenterNet uses ReLU, and we predict log-depth where CenterNet uses a different depth transform. Our "center" is the average of the six keypoints, since we have no box.

### Focal Loss for Dense Object Detection (Lin et al. 2017)

A detector that scores every location in an image runs into a problem. Almost every location is empty background, and the model finds those easy. Each easy location adds only a tiny loss. But there are so many of them, maybe a thousand for every real object, that together they swamp the loss from the few real objects. The model then learns to say "nothing here" everywhere.

The fix is simple. Take the normal loss and shrink it for examples the model already gets right. A confident correct answer counts for almost nothing, and a mistake still counts in full. The shrinking factor has a setting called gamma, and a larger gamma shrinks easy examples more. The paper also starts the model out believing objects are rare, so early training does not blow up. It uses the loss to build RetinaNet, a one-stage detector that finally matched the accuracy of two-stage ones.

Our heatmap has the same problem, since most of the image is empty water. So we use CenterNet's version of this loss. When the heatmap loss is high during training, it means the network is lighting up on water or missing a fish. Our heatmap starts out predicting about a 10% chance of a fish in each cell, which follows CenterNet. The focal loss paper itself suggests starting nearer 1%.

### Feature Pyramid Networks (Lin et al. 2017)

As an image goes through a deep network, it gets shrunk step by step. Early in the network the maps are large and precise about where things are, but they say little about what things are. Late in the network the maps are small and rich in meaning, but blurry about position. A feature pyramid combines the two so you get a large, precise map that also knows what it is looking at.

It builds the map from the top down. Start with the smallest, most meaningful map. Enlarge it to twice the size by copying each cell. Add the next larger map from the network, after a small convolution makes the channel counts match. Repeat until you reach the largest map, then run one 3x3 convolution over each result to smooth out the blockiness from enlarging. The paper does this at every level and uses 256 channels.

We use the same recipe with two changes. We keep only the final, largest map, because our heads read just one. And we use 128 channels, not 256. The four stages of our ConvNeXt encoder feed in, and the output is a 160 by 90 grid with 128 numbers in each cell. All three heads read that grid.

### A ConvNet for the 2020s, "ConvNeXt" (Liu et al. 2022)

For a few years, vision transformers beat ordinary convolutional networks, and many people assumed attention was the reason. This paper tests that. The authors start with a standard ResNet and change it one step at a time to look more like a transformer, checking the accuracy after each step. They change how the first layer cuts up the image, add depthwise convolutions, widen the middle of each block, use larger 7x7 filters, swap ReLU for GELU, use fewer activation and normalization layers, and switch BatchNorm to LayerNorm. They also put separate downsampling layers between stages.

After all those steps, the network matches or beats the Swin transformer, with no attention at all. The largest model reaches 87.8% top-1 accuracy on ImageNet. The lesson is that many of the transformer's gains came from design details a plain convolutional network could adopt.

ConvNeXt is our encoder. We load it through the timm library. The Tiny version has stages that are 96, 192, 384, and 768 channels wide, and the small Femto version has 48, 96, 192, and 384. The first layer takes the image in, and we widen it from three channels to five so it can read depth and the validity mask. The pretrained RGB weights stay, and the new channels start at zero. Most of the encoder's weights are in the last two stages, which is why a much smaller model still does most of the same work at high resolution.

### AdamW, SGDR, and GELU

These three are small pieces of the training setup.

AdamW (Loshchilov and Hutter 2019) fixes a flaw in how weight decay was combined with the Adam optimizer. Weight decay gently pulls weights toward zero to prevent overfitting. In Adam, the usual way of adding it interacted badly with the optimizer's adaptive step sizes. AdamW applies the decay directly to the weights instead. That makes the decay setting independent of the learning rate, and Adam generalizes better. We use it with a decay of 0.0001.

SGDR (Loshchilov and Hutter 2017) proposed lowering the learning rate along a cosine curve, a smooth slide from the starting value down to a small one. The paper also adds restarts, where the rate jumps back up and slides down again. We use one slide with no restarts. The short warm-up at the start and the 5% floor at the end are our own additions.

GELU (Hendrycks and Gimpel 2016) is a smooth version of ReLU. ReLU turns every negative number into zero with a sharp corner at zero. GELU multiplies each number by the chance that a random bell-curve value falls below it. The result is nearly the same shape without the sharp corner. ConvNeXt uses it, and so do our heads.

## 2. Pretraining on our own unlabeled video

### Masked Autoencoders, "MAE" (He et al. 2022)

MAE teaches a network about images without any labels. Hide most of an image, then ask the network to fill in what is missing. To do that well, the network has to learn what objects and scenes look like. The paper hides 75% of the image, in small square patches chosen at random. That is a lot, and it is deliberate. With so much hidden, the network cannot just copy from the neighbors. It has to understand the content.

The paper's design is also efficient. The main network only sees the patches that are visible. A small decoder then puts placeholder tokens where the hidden patches go, and rebuilds the whole picture. The loss is the squared error, counted only on the hidden patches. Training is about three times faster than if the encoder saw everything. After pretraining, the encoder is reused for other tasks and works better than one pretrained with labels.

Our autoencoder uses the same idea: hide part of a frame, rebuild it, and keep the encoder. We do not use the efficient design. Our encoder sees the whole frame with blank squares in it, and we hide 50% of 40 by 40 pixel blocks, not 75% of small patches.

### SimMIM (Xie et al. 2022)

SimMIM asks which parts of masked pretraining actually matter, and finds that most of the complexity does not. It tests several choices. Random masking works well with fairly large squares, around 32 pixels, over a wide range of how much is hidden. Smaller squares need much more hidden. Predicting the raw pixel values directly is just as good as predicting codes from a learned dictionary. And the output layer can be a single linear layer. A basic version of all this reaches 83.8% on ImageNet.

This is the closest match to our autoencoder. We hide blocks, predict raw pixels with an L1 loss, and use a small output head. Our 40 pixel blocks are close to the size the paper found works. What we add is depth and the validity mask as extra channels, and extra loss weight on pixels that differ from the background. Our camera does not move and the fish cover only a few percent of each frame. Without that extra weight, the network would mostly learn the empty background.

### ConvNeXt V2 (Woo et al. 2023)

The authors tried pretraining ConvNeXt with a masked autoencoder and got worse results than expected. Their explanation is that convolutional networks cheat. A masked image still has a grid layout, and ordinary convolutions let the hidden spots pick up hints from their neighbors. The network ends up copying instead of predicting.

Their fix is to use sparse convolutions in the encoder, so it only processes the visible pixels. They also add a new layer called Global Response Normalization, which makes channels compete with each other. On ImageNet, the sparse version scores 83.7% and the ordinary version 79.3%. They release models from a tiny 3.7 million weight version up to a huge one.

We did not use it. Our autoencoder uses ordinary convolutions on a blanked image, which is the setup this paper found worse. We also started from ImageNet-trained ConvNeXt weights, not the V2 ones. We do not know if this matters for pose on a few hundred labeled fish, because we never tested it. That is the biggest open question about our pretraining.

### MultiMAE (Bachmann et al. 2022)

MultiMAE extends masked pretraining to several kinds of input at once. The input can be an RGB image plus depth, and the network has to reconstruct all of them from the visible pieces. So it learns to predict one kind of data from another, for example depth from color. To avoid needing a dataset with all of these, the authors create the extra data automatically, by running other trained networks on ordinary images. The same pretrained network then works whether or not depth is available later.

It shows that masked pretraining on RGB with depth already exists, so we cannot claim that idea as new. Ours differs in being convolutional and small, using real depth from the camera, training on our own recordings, and then handing the encoder to a keypoint network.

## 3. Training with incomplete labels

### OpenPose (Cao et al. 2019)

OpenPose finds the poses of many people in an image in real time. Its main idea is the Part Affinity Field, which is a set of arrows along each limb. The arrows say which detected joints belong to the same person. That lets it work bottom-up, finding all the joints first and then grouping them, so the running time barely grows with the number of people.

For our purposes, one line in its training setup matters. The loss is multiplied by a mask that is zero wherever the annotation is missing. If a person was not labeled, the network is not punished for finding them. That is the idea behind our "no fish here" mask. Only the area around labeled fish counts as empty.

### HigherHRNet (Cheng et al. 2020)

Small people in an image are hard for pose methods because the heatmaps are too coarse to place their joints precisely. HigherHRNet builds a sharper, higher-resolution heatmap and trains with a loss at several resolutions. At test time it combines the heatmaps from different resolutions. It reaches 70.5% AP on COCO and does especially well on crowded scenes.

The paper does not talk about masking the loss. But the authors' released code multiplies the heatmap loss by a mask for regions that were not annotated. We cite it as one more example that this masking is normal practice in multi-person pose.

### Background Recalibration Loss (Zhang et al. 2020)

This paper studies what happens when most real objects in a dataset are unlabeled. Training then treats those objects as background, and the detector learns to ignore real things. Earlier fixes worked with two-stage detectors. This paper proposes a new loss for one-stage detectors, adapted from the focal loss. It adjusts the loss from regions that are probably unlabeled objects. The authors test it by deleting labels from two standard datasets on purpose.

This is the same problem we have with unlabeled fish. Our fix is simpler and uses geometry. We ignore the empty-water term everywhere except near labeled fish, instead of adjusting it with a threshold.

## 4. Depth and RGB-D pose work

### Shotton et al. 2011, Kinect body tracking

This is the system behind the Xbox Kinect. It predicts the 3D positions of body joints from one depth image. It does not predict the joints directly. Instead it labels every pixel with the body part it belongs to, such as head, left hand, or right knee. It does this with a decision forest, a set of simple yes-or-no tests on nearby depth values. The forest was trained on hundreds of thousands of synthetic depth images. Then the labeled pixels are turned into 3D points, and the joint positions come from where each part's pixels cluster. It runs at 200 frames per second.

This is the segmentation-first approach that our design avoids. You label the pixels first, then work out the joints. Human pose later moved toward predicting heatmaps and joint positions directly, which is where CenterNet sits. The paper is also an early example of training a depth-based pose system on synthetic data.

### V2V-PoseNet (Moon et al. 2018)

V2V-PoseNet estimates 3D hand and body pose from one depth image. The authors object to the usual method of feeding a depth image to a network and having it output coordinates. They give two reasons. A depth image is distorted by perspective, so the same 3D pose can look very different depending on where it is in the frame. And going straight from an image to coordinates is a hard thing for a network to learn.

Their answer is to turn the depth image into a 3D grid of small cubes called voxels. A 3D network then predicts how likely each keypoint is to be in each cube. It placed first in a 2017 hand pose challenge. Our approach is different. We keep the 2D image, predict a pixel position and a depth for each keypoint, and then convert to 3D with the camera matrix. Their perspective argument is the main objection a reviewer might raise about using depth as an image channel.

### RGBD-Dog (Kearney et al. 2020)

RGBD-Dog estimates the 3D pose of dogs from a Kinect depth camera. The authors recorded many breeds with several Kinects and a motion-capture system that gave exact 3D joint positions. They used that data to make many synthetic depth images, with the Kinect's typical noise added. A stacked hourglass network takes a 256 by 256 depth image and predicts three heatmaps per joint, one for each pair of axes. The 3D joint positions come from reading those heatmaps. A model of plausible dog poses, built from the capture data, then corrects the result. At test time, a mask made from the color image separates the dog from the background.

It is the closest animal example of a network that predicts 3D joints straight from depth. It also trains with a sensor noise model, which is close to what our depth augmentation does. The differences are that we have no mask step, we handle several animals at once through the center heatmap, our input includes color and a validity mask, our labels are real ones from the VR tool, and our 3D positions come from back-projection with the camera matrix.

### Deng et al. 2024, animal pose survey

This survey covers animal pose estimation that uses more than ordinary color images: depth, thermal cameras, LiDAR, and others. In the sections I read, it says RGB-D is a promising direction for animals but is not widely used. The reasons it gives are limited datasets and the cost of the hardware. It also points to human pose work, where color is often combined with depth or LiDAR.

We use it to support the claim that RGB-D animal pose is under-explored. Treat it as a pointer into the literature. Its one-line description of RGBD-Dog did not match the paper itself, so I would check the original before citing any detail from the survey.

## 5. Fish measurement

### FishKeypoints (Zhang et al. 2026)

This is the closest prior work to our task. It measures salmon in sea cages with a stereo camera, in two stages. First, a YOLOv8 detector finds each fish with a rotated box. Each fish is then cropped out, with the background painted black, and a second model finds keypoints on the cropped fish: mouth, gill, fins, and tail. The keypoints from the left and right camera views are matched up, and triangulation gives their 3D positions. Length is the straight line from the mouth to the tail fin. The detector was trained on 497 images containing 6,922 labeled fish, and the keypoint model on 975 cropped fish.

They discard keypoints that sit more than 4 pixels higher in one view than the other, since that signals a bad match. They only trust lengths for fish within 1.5 m of the camera in the first trial and 2.5 m in the second. There was no measured length for each individual fish. They compared the estimates with a curve relating weight to length. They got about 39 cm with a spread of 13 against an expected 41, and about 56 cm with a spread of 27 against an expected 63.

Their discussion lines up with our design. They say the straight-line length undercounts bent fish and suggest more keypoints along the body, which is why we use six and report path length. They name a single-step model as future work, and note it would need a lot of training data. They also point out that missing labels in crowded scenes distort the evaluation, which is the problem our masked loss addresses. Their numbers cannot be compared with ours. Theirs are averages across fish against a curve. Ours are errors for each fish against human labels.

### Ma et al. 2025, fish fry (abstract read)

This study measures the length of very small grass carp, 20 to 100 mm long, photographed from above with an RGB-D camera. A modified YOLOv8n-pose model finds keypoints in the 2D color image. The depth image then supplies the third coordinate for each one. A step based on fish biomechanics is added to the measurement.

It is the nearest fish work that uses RGB-D. It follows the same two-step pattern as most fish work: find keypoints in 2D, then look up the depth. We predict the 3D keypoints in one network.

### Mei et al. 2021 (abstract read)

Mei and coauthors estimate the 3D pose and length of fish hauled in on longlines, using a single ordinary camera. The fish are badly twisted, which makes it hard. The method has three stages. A detector and a segmentation network outline the fish. A flat 3D fish template is then fitted to that outline by minimizing the distance between the two shapes. A final calculation places the fish in absolute 3D space. It needs no depth sensor and no 3D labels.

It is a segmentation-based route to 3D fish pose, the opposite of what we do. It gets 3D from a shape template fitted to the outline. We get it from a depth sensor.

## Not summarized

I only have titles and publication details for these, so I can't say what their methods do: tuna keypoints with stereo (Martinez-Peiro et al. 2026), sea bream weight with stereo (Kylili et al. 2026), livestock body measurement (Du et al. 2022, Lu et al. 2022, Yue et al. 2025), camera distance-aware 3D pose (Moon et al. 2019), and the other fish papers in `sources.md`. DeepLabCut and Anipose are listed for context only.

## What is ours and what is borrowed

Borrowed: the one-stage heatmap and offset design, the encoder, the feature pyramid, the focal loss, the masked pretraining recipe, and the idea of masking unlabeled regions.

Ours: applying these to 3D keypoints from RGB-D underwater video, the five-channel input with a validity mask, the capsule-shaped loss mask, the autoencoder changes (depth channel and background weighting), the depth and color augmentation, the GPU augmentation, and the VR annotation tool.

Not shown: that any of our choices beat the alternatives. We have no comparison against a segmentation-first pipeline, and none against the sparse-convolution autoencoder.
