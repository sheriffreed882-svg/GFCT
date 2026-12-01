"""Binary-mask and row-center metrics for UAVLane."""

import json
import os

import cv2
import numpy as np
import torch
from torch import nn

from runner.logger import get_logger
from runner.registry import EVALUATOR


def _run_centers(row):
    """Return the center of every contiguous foreground run in one row."""
    padded = np.pad(row.astype(np.int8), (1, 1))
    transitions = np.diff(padded)
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1) - 1
    return (starts + ends).astype(np.float32) * 0.5


def _maximum_matches(predicted, target, tolerances):
    """Maximum-cardinality one-to-one matching with distance-prioritized DFS."""
    edges = [np.flatnonzero(np.abs(predicted - center) <= tolerance)
             for center, tolerance in zip(target, tolerances)]
    edges = [indices[np.argsort(np.abs(predicted[indices] - target[index]))]
             for index, indices in enumerate(edges)]
    owner = np.full(len(predicted), -1, dtype=np.int32)

    def augment(target_index, visited):
        for prediction_index in edges[target_index]:
            if visited[prediction_index]:
                continue
            visited[prediction_index] = True
            if owner[prediction_index] < 0 or augment(
                    owner[prediction_index], visited):
                owner[prediction_index] = target_index
                return True
        return False

    matches = 0
    # Constrained targets are assigned first, which also makes the result less
    # sensitive to lane order in crowded distant rows.
    for target_index in sorted(range(len(target)), key=lambda i: len(edges[i])):
        matches += int(augment(target_index, np.zeros(len(predicted), dtype=bool)))
    return matches


@EVALUATOR.register_module
class UAVLaneBinary(nn.Module):
    """Accumulate standard pixel metrics and row-wise centerline F1."""

    def __init__(self, cfg):
        super().__init__()
        settings = cfg.evaluator
        self.cfg = cfg
        self.threshold = float(settings.get('threshold', 0.5))
        # Use a fixed and explicitly reported tolerance.  This makes the
        # centerline score reproducible and prevents it from being mistaken
        # for ordinary pixel F1.
        self.centerline_tolerance = float(settings.get(
            'centerline_tolerance_pixels',
            settings.get('maximum_tolerance_pixels', 3.0)))
        self.row_step = max(1, int(settings.get('row_step', 1)))
        self.primary_metric = str(settings.get('primary_metric', 'pixel_f1'))
        if self.primary_metric not in ('pixel_f1', 'pixel_iou',
                                       'centerline_f1'):
            raise ValueError(
                'UAVLane primary_metric must be pixel_f1, pixel_iou or '
                'centerline_f1')
        self.logger = get_logger('resa')
        self.view = bool(getattr(cfg, 'view', False))
        self.view_dir = os.path.join(cfg.work_dir, 'vis')
        if self.view:
            os.makedirs(self.view_dir, exist_ok=True)
        self.reset()

    def reset(self):
        self.pixel_true_positive = 0
        self.pixel_false_positive = 0
        self.pixel_false_negative = 0
        self.centerline_true_positive = 0
        self.centerline_false_positive = 0
        self.centerline_false_negative = 0

    def _letterbox_image(self, image):
        """Apply the validation geometry without normalizing the BGR image."""
        source_height, source_width = image.shape[:2]
        target_width = int(self.cfg.img_width)
        target_height = int(self.cfg.img_height)
        scale = min(target_width / source_width,
                    target_height / source_height)
        resized_width = max(1, int(round(source_width * scale)))
        resized_height = max(1, int(round(source_height * scale)))
        image = cv2.resize(
            image, (resized_width, resized_height),
            interpolation=cv2.INTER_CUBIC)
        left = (target_width - resized_width) // 2
        right = target_width - resized_width - left
        top = (target_height - resized_height) // 2
        bottom = target_height - resized_height - top
        return cv2.copyMakeBorder(
            image, top, bottom, left, right, cv2.BORDER_REPLICATE)

    @staticmethod
    def _overlay(image, mask, color, alpha=0.65):
        result = image.copy()
        color_layer = np.empty_like(result)
        color_layer[:] = color
        result[mask] = cv2.addWeighted(
            result, 1.0 - alpha, color_layer, alpha, 0)[mask]
        return result

    def _visualize(self, predicted_mask, image_path, image_name):
        image = cv2.imread(image_path)
        if image is None:
            self.logger.warning(
                'Skip UAVLane visualization; failed to read %s', image_path)
            return
        image = self._letterbox_image(image)
        if image.shape[:2] != predicted_mask.shape:
            self.logger.warning(
                'Skip UAVLane visualization due to shape mismatch for %s: '
                'image=%s mask=%s', image_path, image.shape[:2],
                predicted_mask.shape)
            return

        prediction = self._overlay(
            image, predicted_mask, (0, 0, 255))
        relative = os.path.splitext(str(image_name))[0] + '.jpg'
        output_path = os.path.join(self.view_dir, relative)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        if not cv2.imwrite(output_path, prediction):
            self.logger.warning(
                'Failed to write UAVLane visualization: %s', output_path)

    def evaluate(self, dataset, output, batch):
        del dataset
        probability = output.get('binary_seg')
        if probability is None:
            probability = output['binary_seg_logits'].sigmoid()
        prediction = (probability[:, 0] >= self.threshold).detach().cpu().numpy()
        target = (batch['binary_label'] > 0.5).detach().cpu().numpy()
        valid = (batch['label'] != self.cfg.ignore_label).detach().cpu().numpy()

        prediction &= valid
        target &= valid
        self.pixel_true_positive += int(
            np.logical_and(prediction, target).sum())
        self.pixel_false_positive += int(
            np.logical_and(prediction, ~target).sum())
        self.pixel_false_negative += int(
            np.logical_and(~prediction, target).sum())
        image_paths = batch['meta']['full_img_path']
        image_names = batch['meta']['img_name']
        for sample_index, (predicted_mask, target_mask) in enumerate(
                zip(prediction, target)):
            if self.view:
                self._visualize(
                    predicted_mask, image_paths[sample_index],
                    image_names[sample_index])
            for row_index in range(0, predicted_mask.shape[0], self.row_step):
                predicted_centers = _run_centers(predicted_mask[row_index])
                target_centers = _run_centers(target_mask[row_index])
                tolerances = np.full(
                    len(target_centers), self.centerline_tolerance,
                    dtype=np.float32)
                matched = _maximum_matches(
                    predicted_centers, target_centers, tolerances)
                self.centerline_true_positive += matched
                self.centerline_false_positive += (
                    len(predicted_centers) - matched)
                self.centerline_false_negative += (
                    len(target_centers) - matched)

    def summarize(self):
        pixel_precision = self.pixel_true_positive / max(
            self.pixel_true_positive + self.pixel_false_positive, 1)
        pixel_recall = self.pixel_true_positive / max(
            self.pixel_true_positive + self.pixel_false_negative, 1)
        pixel_f1 = 2.0 * pixel_precision * pixel_recall / max(
            pixel_precision + pixel_recall, 1e-12)
        pixel_iou = self.pixel_true_positive / max(
            self.pixel_true_positive + self.pixel_false_positive +
            self.pixel_false_negative, 1)

        centerline_precision = self.centerline_true_positive / max(
            self.centerline_true_positive + self.centerline_false_positive, 1)
        centerline_recall = self.centerline_true_positive / max(
            self.centerline_true_positive + self.centerline_false_negative, 1)
        centerline_f1 = 2.0 * centerline_precision * centerline_recall / max(
            centerline_precision + centerline_recall, 1e-12)
        result = {
            'pixel_iou': pixel_iou,
            'pixel_precision': pixel_precision,
            'pixel_recall': pixel_recall,
            'pixel_f1': pixel_f1,
            'centerline_precision': centerline_precision,
            'centerline_recall': centerline_recall,
            'centerline_f1': centerline_f1,
            'centerline_matching': {
                'tolerance_pixels': self.centerline_tolerance,
                'row_step': self.row_step,
                'tp': self.centerline_true_positive,
                'fp': self.centerline_false_positive,
                'fn': self.centerline_false_negative,
            },
            'pixel_confusion': {
                'tp': self.pixel_true_positive,
                'fp': self.pixel_false_positive,
                'fn': self.pixel_false_negative,
            },
            'primary_metric': self.primary_metric,
        }
        self.logger.info(
            'UAVLane pixel IoU: %.6f, Precision: %.6f, Recall: %.6f, '
            'F1: %.6f', pixel_iou, pixel_precision, pixel_recall, pixel_f1)
        self.logger.info(
            'UAVLane centerline @ %.1f px - Precision: %.6f, Recall: %.6f, '
            'F1: %.6f', self.centerline_tolerance, centerline_precision,
            centerline_recall, centerline_f1)
        if self.view:
            self.logger.info(
                'UAVLane visualizations saved to: %s', self.view_dir)
        os.makedirs(self.cfg.work_dir, exist_ok=True)
        with open(os.path.join(self.cfg.work_dir, 'uavlane_metrics.json'),
                  'w', encoding='utf-8') as handle:
            json.dump(result, handle, indent=2)
        primary_value = result[self.primary_metric]
        self.logger.info(
            'UAVLane checkpoint metric %s: %.6f',
            self.primary_metric, primary_value)
        self.reset()
        return primary_value
