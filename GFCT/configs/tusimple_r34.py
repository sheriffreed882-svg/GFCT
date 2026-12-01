"""GFCT R34 on the preprocessed TuSimple train+val split."""

import math
import os

_base_ = 'culane_r34.py'

# Inherit GFCT's RGB ImageNet normalization, AdamW parameter groups,
# 128-channel representation/detail decoder and 96-channel adapters.
net = dict(type='GFCT')
trainer = dict(type='GFCTTrainer')
evaluator = dict(_delete_=True, type='Tusimple', thresh=0.60)
postprocess = dict(_delete_=True, enabled=False)

# The image root contains clips/ and seg_label/list/; the JSON is separate.
dataset_path = os.environ.get('TUSIMPLE_ROOT', '../Tusimple/train_set')
test_json_file = os.environ.get('TUSIMPLE_TEST_JSON', '../Tusimple/test_label.json')
dataset = dict(
    _delete_=True,
    train=dict(type='TuSimple', img_path=dataset_path,
               data_list='train_val_gt.txt'),
    val=dict(type='TuSimple', img_path=dataset_path, data_list='test_gt.txt'),
    test=dict(type='TuSimple', img_path=dataset_path, data_list='test_gt.txt'))

img_height = 368
img_width = 640
cut_height = 160
num_classes = 7  # Six semantic lane slots plus background.
ignore_label = 255
seg_label = 'seg_label'
tusimple_lane_aware_flip = True

# Standard generated train_val_gt.txt contains 3626 samples. The loader
# keeps the last partial batch, so use ceil rather than floor division.
# Update train_samples if using a custom training split.
train_samples = 3626
batch_size = 8
epochs = 100
steps_per_epoch = math.ceil(train_samples / batch_size)
total_iter = steps_per_epoch * epochs
warmup_period = 500
scheduler = dict(
    _delete_=True,
    type='LambdaLR',
    lr_lambda=lambda iteration: math.pow(
        max(0.0, 1.0 - iteration / total_iter), 0.9))
# Runner checks membership in eval_epochs; it must be an iterable of
# completed (1-based) epoch numbers, not a scalar interval.
eval_epochs = list(range(5, epochs + 1, 5))
save_ep = 20
log_interval = 100

# Preserve GFCT's 18 strips and auxiliary objectives; scale horizontal
# pixel widths from the 800-wide CULane input to the 640-wide input.
gfct = dict(
    guide_sigma_pixels=8.0,
    loss=dict(line_half_width_pixels=12.0))
