# GFCT: Global Hypothesis-Guided Fragment Completion Transformer for Aerial Lane Detection

GFCT addresses lane detection in UAV imagery, where wide road coverage brings dense lane layouts, thin markings, and frequent interruptions from vehicles, shadows, and overpasses. It connects global lane structure with local image evidence to recover lane markings through dense segmentation. The paper also introduces **UAVLane**, a benchmark for evaluating lane detection from aerial viewpoints.

## Method

[![GFCT architecture: global lane hypotheses, corridor fragment completion, and conditional segmentation](assets/figures/gfct-architecture.png)](assets/pdf/GFCT.pdf)

*Overview of GFCT. [View the full architecture in PDF](assets/pdf/GFCT.pdf).*

GFCT follows three stages:

1. **Global lane hypotheses.** Learnable queries attend to multi-scale image features to predict coarse lane trajectories and establish lane-specific representations.
2. **Corridor fragment completion.** Features sampled around each trajectory form an ordered fragment sequence. Transformer attention exchanges evidence within each lane, strengthening weak fragments and refining their centers and local presence estimates.
3. **Conditional segmentation.** Query FiLM and Fragment FiLM jointly condition detailed image features. Refined centers and local presence estimates form a Gaussian lane guide that provides spatial guidance for dense mask prediction.

This design allows visible portions of a lane to support ambiguous portions while preserving the spatial detail needed for thin aerial markings.

## UAVLane

UAVLane contains **2,000 annotated highway images** at **1920 × 1080** resolution, split into **1,300 training** and **700 test** images. Captured at heights of **20–120 m**, it includes up to **14 lane markings per frame**, with diverse lane layouts, curves, ramps, dense traffic, fog, shadows, and partial occlusions.

[![UAVLane examples with lane annotations in varied aerial scenes](assets/figures/uavlane-examples.png)](assets/figures/uavlane-examples.png)

*Representative UAVLane images with lane annotations in red, illustrating varied viewing scales, road layouts, and visibility conditions.*

## Results

Results reported in the paper are shown below. All values are percentages; higher is better.

| Backbone | UAVLane pixel-level F1 | UAVLane F1@2px | TuSimple accuracy | CULane overall F1 |
| :--- | ---: | ---: | ---: | ---: |
| ResNet-34 | 78.85 | 88.39 | 96.69 | 76.1 |
| DLA-34 | 80.35 | **90.36** | 96.84 | 75.9 |
| ConvNeXt V2-Tiny | **81.12** | 90.29 | **96.93** | **77.1** |

On UAVLane, pixel-level F1 measures foreground recovery, while F1@2px evaluates row-wise centerline matching within a two-pixel horizontal tolerance. GFCT improves pixel-level F1 over the strongest compared baseline by **2.58 percentage points**, while its DLA-34 variant achieves the highest F1@2px among the compared methods. Results on TuSimple and CULane also demonstrate competitive performance in vehicle-view scenes.

## Qualitative Results

### UAVLane

[![UAVLane comparison: input, ground truth, FlipNet, CLRNet, and GFCT](assets/figures/uavlane-results.png)](assets/figures/uavlane-results.png)

*From left to right: input image, ground truth, FlipNet, CLRNet, and GFCT. The examples show how GFCT preserves lane coverage and alignment in dense aerial layouts, including fog and overpass occlusion.*

### CULane

[![CULane comparison: input, ground truth, RESA, FlipNet, and GFCT](assets/figures/culane-results.png)](assets/figures/culane-results.png)

*From left to right: input image, ground truth, RESA, FlipNet, and GFCT. The examples illustrate lane continuity under nighttime illumination, traffic, occlusion, and curved-road geometry. Click either comparison figure to inspect the details.*
