"""LabelMe loader for the UAVLane aerial lane dataset."""

import json
import os.path as osp
from pathlib import Path

import cv2
import numpy as np
import torch

import utils.transforms as tf
from .registry import DATASETS


class UAVLaneResize(object):
    """Aspect-ratio preserving resize with symmetric replicate padding."""

    def __init__(self, width, height):
        self.width = int(width)
        self.height = int(height)

    def __call__(self, sample):
        image, label = sample
        source_height, source_width = image.shape[:2]
        scale = min(self.width / source_width, self.height / source_height)
        resized_width = max(1, int(round(source_width * scale)))
        resized_height = max(1, int(round(source_height * scale)))
        image = cv2.resize(
            image, (resized_width, resized_height), interpolation=cv2.INTER_CUBIC)
        label = cv2.resize(
            label, (resized_width, resized_height), interpolation=cv2.INTER_NEAREST)

        left = (self.width - resized_width) // 2
        right = self.width - resized_width - left
        top = (self.height - resized_height) // 2
        bottom = self.height - resized_height - top
        image = cv2.copyMakeBorder(
            image, top, bottom, left, right, cv2.BORDER_REPLICATE)
        label = cv2.copyMakeBorder(
            label, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
        return image, label


class UAVLaneTrainTransform(object):
    """Apply identical geometry to image, slot mask and existence targets."""

    def __init__(self, width, height, num_lanes):
        self.rotation = tf.GroupRandomRotation(degree=(-2, 2))
        self.flip = tf.LaneAwareHorizontalFlip(num_lanes=num_lanes)
        self.resize = UAVLaneResize(width, height)

    def __call__(self, sample):
        image, label, existence = sample
        image, label = self.rotation((image, label))
        image, label, existence = self.flip((image, label, existence))
        image, label = self.resize((image, label))
        return image, label, existence


@DATASETS.register_module
class UAVLane(torch.utils.data.Dataset):
    """Read LabelMe centerlines and create fixed-anchor lane-slot masks.

    ``data_list`` may be ``train``/``val`` for a sequence-level split, or a
    text file below ``UAVLane/list`` containing relative JSON paths.  Every
    GFCT receives slot labels for trajectory supervision.  A binary model can
    instead rasterize every line directly as foreground without lane slots.
    """

    def __init__(self, img_path, data_list, val_sequences=None, cfg=None):
        self.cfg = cfg
        self.img_path = osp.abspath(img_path)
        self.data_list = data_list
        self.is_training = 'train' in osp.basename(str(data_list)).lower()
        self.settings = getattr(cfg, 'uavlane', {})
        self.binary_only = bool(self.settings.get(
            'binary_only', cfg.num_classes == 2))
        self.num_lanes = int(self.settings.get(
            'num_lanes', cfg.num_classes - 1))
        self.val_sequences = set(val_sequences or [])
        self.line_width = int(self.settings.get('line_width', 8))
        self.anchor_extent = float(self.settings.get('anchor_extent', 0.95))
        if self.num_lanes < 1:
            raise ValueError('UAVLane requires at least one foreground lane slot')
        if self.line_width < 1:
            raise ValueError('uavlane.line_width must be positive')

        self.normalize = tf.GroupNormalize(
            mean=(cfg.img_norm['mean'],), std=(cfg.img_norm['std'],),
            bgr_to_rgb=bool(cfg.img_norm.get('bgr_to_rgb', False)))
        self.transform = (UAVLaneTrainTransform(
            cfg.img_width, cfg.img_height, self.num_lanes)
            if self.is_training else UAVLaneResize(
                cfg.img_width, cfg.img_height))
        self.annotation_paths = self._annotations()
        self.full_img_path_list = [self._image_path(path)
                                   for path in self.annotation_paths]
        # LabelMe stores a large base64 ``imageData`` field in every JSON.
        # Parse it once at dataset construction and retain only lane geometry;
        # repeatedly decoding the full JSON in every epoch is needlessly slow.
        self.annotation_records = [self._annotation_record(path)
                                   for path in self.annotation_paths]
        self.img_name_list = [osp.relpath(path, self.img_path)
                              for path in self.full_img_path_list]

    def _annotations(self):
        list_file = Path(self.img_path) / 'list' / str(self.data_list)
        if list_file.is_file():
            annotations = []
            for line in list_file.read_text(encoding='utf-8').splitlines():
                relative = line.strip().split()[0] if line.strip() else ''
                if relative:
                    annotations.append(Path(self.img_path) / relative)
        else:
            annotations = sorted(Path(self.img_path).glob('*/*.json'))
            if not self.val_sequences:
                raise ValueError(
                    'val_sequences is required when a UAVLane list file is absent')
            if self.is_training:
                annotations = [path for path in annotations
                               if path.parent.name not in self.val_sequences]
            else:
                annotations = [path for path in annotations
                               if path.parent.name in self.val_sequences]
        if not annotations:
            raise RuntimeError('No UAVLane annotations found for ' + str(self.data_list))
        missing = [str(path) for path in annotations if not path.is_file()]
        if missing:
            raise FileNotFoundError('Missing UAVLane annotation: ' + missing[0])
        return [str(path) for path in annotations]

    @staticmethod
    def _read_annotation(path):
        with open(path, encoding='utf-8') as handle:
            return json.load(handle)

    def _annotation_record(self, path):
        annotation = self._read_annotation(path)
        lanes = []
        for shape_index, shape in enumerate(annotation.get('shapes', [])):
            shape_type = shape.get('shape_type')
            if shape_type != 'linestrip':
                raise ValueError(
                    'Unsupported UAVLane shape_type {!r} in {} at shape {}'.format(
                        shape_type, path, shape_index))
            points = np.asarray(shape.get('points', []), dtype=np.float32)
            if points.shape != (len(points), 2) or len(points) < 2:
                raise ValueError(
                    'UAVLane linestrip {} in {} needs at least two xy points'.format(
                        shape_index, path))
            lanes.append(points)
        if not self.binary_only and len(lanes) > self.num_lanes:
            raise ValueError(
                '{} contains {} lanes but only {} slots are configured'.format(
                    path, len(lanes), self.num_lanes))
        return {
            'imageWidth': int(annotation.get('imageWidth', 1920)),
            'imageHeight': int(annotation.get('imageHeight', 1080)),
            'lanes': lanes,
        }

    @staticmethod
    def _image_path(annotation_path):
        stem = osp.splitext(annotation_path)[0]
        for extension in ('.jpg', '.JPG', '.jpeg', '.png'):
            candidate = stem + extension
            if osp.isfile(candidate):
                return candidate
        raise FileNotFoundError(
            'No image with the same stem as annotation: ' + annotation_path)

    @staticmethod
    def _reference_x(points):
        """Use the lowest visible endpoint, where perspective separation is best."""
        maximum_y = max(point[1] for point in points)
        candidates = [point[0] for point in points
                      if abs(point[1] - maximum_y) < 1e-4]
        return float(np.mean(candidates))

    def _assign_slots(self, lanes, image_width):
        """Monotonically match lane reference positions to fixed x anchors."""
        lane_positions = np.asarray([
            2.0 * self._reference_x(points) / max(image_width - 1, 1) - 1.0
            for points in lanes], dtype=np.float64)
        order = np.argsort(lane_positions)
        lane_positions = lane_positions[order]
        anchors = np.linspace(
            -self.anchor_extent, self.anchor_extent, self.num_lanes)
        lane_count = len(lanes)
        if lane_count > self.num_lanes:
            raise ValueError(
                '{} visible lanes exceed {} configured slots'.format(
                    lane_count, self.num_lanes))

        cost = np.full((lane_count + 1, self.num_lanes + 1), np.inf)
        assigned = np.zeros_like(cost, dtype=np.bool_)
        cost[0, :] = 0.0
        for lane_index in range(1, lane_count + 1):
            for anchor_index in range(1, self.num_lanes + 1):
                skip = cost[lane_index, anchor_index - 1]
                take = (cost[lane_index - 1, anchor_index - 1] +
                        (lane_positions[lane_index - 1] -
                         anchors[anchor_index - 1]) ** 2)
                if take < skip:
                    cost[lane_index, anchor_index] = take
                    assigned[lane_index, anchor_index] = True
                else:
                    cost[lane_index, anchor_index] = skip

        slot_indices = np.empty(lane_count, dtype=np.int64)
        lane_index, anchor_index = lane_count, self.num_lanes
        while lane_index:
            if assigned[lane_index, anchor_index]:
                slot_indices[lane_index - 1] = anchor_index - 1
                lane_index -= 1
            anchor_index -= 1
        return order, slot_indices

    def _targets(self, annotation):
        image_width = annotation['imageWidth']
        image_height = annotation['imageHeight']
        lanes = annotation['lanes']

        if self.binary_only:
            ordered_lanes = lanes
            lane_ids = [1] * len(lanes)
        else:
            order, slots = self._assign_slots(lanes, image_width)
            ordered_lanes = [lanes[int(index)] for index in order]
            lane_ids = slots + 1
        label = np.zeros((image_height, image_width), dtype=np.uint8)
        existence = np.zeros(self.num_lanes, dtype=np.float32)
        for lane, lane_id in zip(ordered_lanes, lane_ids):
            points = lane.copy()
            points[:, 0] = np.clip(points[:, 0], 0, image_width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, image_height - 1)
            cv2.polylines(
                label, [np.rint(points).astype(np.int32)], False,
                int(lane_id), thickness=self.line_width,
                lineType=cv2.LINE_8)
            existence[int(lane_id) - 1] = 1.0
        return label, existence

    def __len__(self):
        return len(self.annotation_paths)

    def __getitem__(self, index):
        annotation_path = self.annotation_paths[index]
        image_path = self.full_img_path_list[index]
        image = cv2.imread(image_path)
        if image is None:
            raise RuntimeError('Failed to read UAVLane image: ' + image_path)
        image = image.astype(np.float32)
        annotation = self.annotation_records[index]
        label, existence = self._targets(annotation)
        if image.shape[:2] != label.shape:
            raise ValueError(
                'UAVLane image/annotation size mismatch for ' + annotation_path)

        if self.is_training:
            image, label, existence = self.transform(
                (image, label, existence))
        else:
            image, label = self.transform((image, label))
        image, = self.normalize((image,))

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous().float()
        label_tensor = torch.from_numpy(label).contiguous().long()
        data = {
            'img': image_tensor,
            'label': label_tensor,
            'binary_label': (label_tensor > 0).float(),
            'meta': {
                'full_img_path': image_path,
                'img_name': self.img_name_list[index],
                'annotation_path': annotation_path,
                'sequence': Path(annotation_path).parent.name,
                'frame_id': Path(annotation_path).stem.rsplit('_frame_', 1)[-1],
            },
        }
        if not self.binary_only:
            # Reversing an existence vector may leave negative NumPy strides.
            data['exist'] = torch.from_numpy(np.asarray(existence).copy()).float()
        return data
