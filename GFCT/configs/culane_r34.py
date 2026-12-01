"""GFCT with ResNet-34 on CULane."""

import math
import os

backbone = dict(
    type='ResNetWrapper',
    resnet='resnet34',
    pretrained=True,
    replace_stride_with_dilation=[False, True, True],
    out_conv=True,
    fea_stride=8,
)

evaluator = dict(type='CULane')

optimizer = dict(type='sgd', lr=0.025, weight_decay=1e-4, momentum=0.9)
epochs = 16
batch_size = 8
total_iter = (88880 // batch_size) * epochs
scheduler = dict(type='LambdaLR', lr_lambda=lambda _iter: math.pow(
    1 - _iter / total_iter, 0.9))

loss_type = 'focal_dice'
seg_loss_weight = 2.0
# Dice constrains whole-lane overlap; Focal concentrates gradients on thin,
# occluded and otherwise difficult pixels without background domination.
focal_gamma = 2.0
focal_weight = 0.5
focal_background_weight = 0.25
eval_ep = 4
save_ep = 4
bg_weight = 0.4
seed = 3407

img_norm = dict(mean=[103.939, 116.779, 123.68], std=[1., 1., 1.])
img_height = 288
img_width = 800
cut_height = 240

dataset_path = os.environ.get('CULANE_ROOT', '../CULane')
dataset = dict(
    train=dict(type='CULane', img_path=dataset_path, data_list='train_gt.txt'),
    val=dict(type='CULane', img_path=dataset_path, data_list='test.txt'),
    test=dict(type='CULane', img_path=dataset_path, data_list='test.txt'),
)

workers = 12
num_classes = 5
ignore_label = 255
log_interval = 500

# All experimental switches are explicit so that this file remains the sole baseline.
occlusion_aug = dict(enabled=False)
boundary_aux = dict(enabled=False, loss_weight=0.1, pos_weight_cap=20.0)
msca = dict(enabled=False)
consistency = dict(enabled=False)

# Inference-only.  Switch extrapolate to True to evaluate the fitted curve at
# all 18 CULane rows; False limits it to the reliable observed y range.
postprocess = dict(
    enabled=True,
    type='curve_fit',
    existence_threshold=0.50,
    point_threshold=0.20,
    center_radius=4,
    fit_degree=3,
    max_irls_iterations=3,
    min_points_for_quadratic=3,
    min_points_for_cubic=5,
    min_output_points=2,
    extrapolate=False,
)


# GFCT overrides of the shared CULane data and runtime settings.
"""GFCT: global lane hypotheses condition dense segmentation."""
import math



net = dict(type='GFCT')
trainer = dict(type='GFCTTrainer')

# Only the ImageNet-pretrained feature extractor uses the reduced learning
# rate.  The multi-scale projections/fusion under ``backbone`` are randomly
# initialized and must learn with the full base rate.  The pretrained ResNet-34 body is under ``impl.backbone.model``.
optimizer = dict(
    _delete_=True,
    type='adamw',
    lr=3e-4,
    weight_decay=1e-2,
    betas=[0.9, 0.999],
    backbone_lr_mult=0.33,
    backbone_lr_prefixes=['impl.backbone.model'],
    no_decay_keywords=['norm', 'bn', 'bias', '_scale'])

# Pin GFCT's training protocol here for this standalone configuration.
# These values assume the effective training batch remains eight.
# The two peak learning rates are 3e-4 (new modules) and 9.9e-5 (ImageNet body).
epochs = 12
batch_size = 8
total_iter = (88880 // batch_size) * epochs
scheduler = dict(
    _delete_=True,
    type='LambdaLR',
    lr_lambda=lambda iteration: math.pow(
        max(0.0, 1 - iteration / total_iter), 0.9))
# Keep warmup close to one percent of the shortened 12-epoch schedule.
warmup_period = 1200
grad_clip = 1.0
loss_type = 'focal_dice'
seg_loss_weight = 2.0
eval_epochs = [6, 8, 10, 12]
save_ep = 4

# cv2.imread returns raw BGR pixels.  Convert them to RGB and use the raw-255
# equivalent of torchvision's ImageNet normalization so the pretrained
# ResNet-34 sees the input distribution for which its weights were trained.
img_norm = dict(
    _delete_=True,
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True)

# Use ResNet-34 multi-scale features and Focal+Dice loss while
# replacing candidate matching, association and center-prior decoding.
gfct = dict(
    _delete_=True,
    channels=128,
    adapter_channels=96,
    strips=18,
    depth=3,
    heads=4,
    mlp_ratio=4.0,
    dropout=0.0,
    max_center_shift=0.20,
    corridor_samples=7,
    corridor_radius=0.12,
    # Keep the 1/4-resolution decoder as wide as the 128-channel semantic,
    # query and fragment representations.  This avoids compressing their
    # FiLM-conditioned detail features to 64 channels before mask prediction.
    detail_channels=128,
    guide_sigma_pixels=10.0,
    loss=dict(
        presence_weight=0.20,
        center_weight=0.20,
        center_beta=0.02,
        line_iou_weight=0.50,
        line_half_width_pixels=15.0,
        focal_gamma=2.0,
        focal_weight=0.5,
        focal_background_weight=0.25))
