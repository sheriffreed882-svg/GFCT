"""GFCT UAVLane binary segmentation with a ResNet-34 backbone."""

import math
import os

_base_ = 'culane_r34.py'

net = dict(type='GFCT')
trainer = dict(type='GFCTUAVTrainer')
evaluator = dict(
    _delete_=True,
    type='UAVLaneBinary',
    threshold=0.5,
    # The standard foreground pixel F1 selects the best checkpoint.  The
    # row-wise centerline score is reported separately and uses an explicit
    # 2-pixel tolerance (about 4.3 pixels in the 1920-wide source image).
    primary_metric='pixel_f1',
    centerline_tolerance_pixels=2.0,
    row_step=1)

dataset_path = os.environ.get('UAVLANE_ROOT', '../UAVLane')
val_sequences = [

]
dataset = dict(
    _delete_=True,
    train=dict(
        type='UAVLane', img_path=dataset_path, data_list='train',
        val_sequences=val_sequences),
    val=dict(
        type='UAVLane', img_path=dataset_path, data_list='val',
        val_sequences=val_sequences))

# 1920x1080 -> 896x504 with four-pixel vertical letterbox padding.
img_width = 896
img_height = 512
cut_height = 0
batch_size = 4
workers = 4
num_classes = 16 + 1
ignore_label = 255
log_interval = 10

uavlane = dict(line_width=8, anchor_extent=0.95)

# The split currently has 209 training annotations (53 updates per epoch).
# Validate frequently on this small split and retain the best Pixel F1 model.
epochs = 100
steps_per_epoch = math.ceil(209 / batch_size)
total_iter = steps_per_epoch * epochs
warmup_period = 200
eval_epochs = list(range(5, epochs + 1, 5))
save_ep = 10

optimizer = dict(
    _delete_=True,
    type='adamw',
    lr=3e-4,
    weight_decay=1e-2,
    betas=[0.9, 0.999],
    backbone_lr_mult=0.1,
    backbone_lr_prefixes=['impl.backbone.model'],
    no_decay_keywords=['norm', 'bn', 'bias', '_scale'])
scheduler = dict(
    _delete_=True,
    type='LambdaLR',
    lr_lambda=lambda iteration: math.pow(
        max(0.0, 1.0 - iteration / total_iter), 0.9))

loss_type = 'focal_dice'
seg_loss_weight = 2.0
grad_clip = 1.0

gfct = dict(
    _delete_=True,
    channels=128,
    adapter_channels=96,
    strips=18,
    depth=3,
    heads=4,
    mlp_ratio=4.0,
    dropout=0.0,
    hypothesis_extent=0.95,
    max_center_shift=0.08,
    corridor_samples=7,
    corridor_radius=0.04,
    detail_channels=128,
    guide_sigma_pixels=8.0,
    lane_chunk_size=4,
    loss=dict(
        presence_weight=0.20,
        center_weight=0.20,
        center_beta=0.02,
        line_iou_weight=0.50,
        line_half_width_pixels=8.0,
        focal_gamma=2.0,
        focal_weight=0.5,
        focal_background_weight=0.25))
