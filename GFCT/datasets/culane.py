import os
import os.path as osp
import numpy as np
import utils.transforms as tf
from .base_dataset import BaseDataset
from .registry import DATASETS
import cv2


class CULaneTrainTransform(object):
    """Keep image, semantic lane IDs and existence labels synchronized."""

    def __init__(self, width, height, num_lanes):
        self.rotation = tf.GroupRandomRotation(degree=(-2, 2))
        self.flip = tf.LaneAwareHorizontalFlip(num_lanes=num_lanes)
        self.resize = tf.SampleResize((width, height))

    def __call__(self, sample):
        image, label, existence = sample
        image, label = self.rotation((image, label))
        image, label, existence = self.flip((image, label, existence))
        image, label = self.resize((image, label))
        return image, label, existence


@DATASETS.register_module
class CULane(BaseDataset):
    def __init__(self, img_path, data_list, cfg=None):
        super().__init__(img_path, data_list, cfg=cfg)
        self.ori_imgh = 590
        self.ori_imgw = 1640

    def init(self):
        with open(osp.join(self.list_path, self.data_list)) as f:
            for line in f:
                line_split = line.strip().split(" ")
                self.img_name_list.append(line_split[0])
                self.full_img_path_list.append(self.img_path + line_split[0])
                if not self.is_training:
                    continue
                self.label_list.append(self.img_path + line_split[1])
                self.exist_list.append(
                    np.array([int(line_split[2]), int(line_split[3]),
                              int(line_split[4]), int(line_split[5])]))

    def transform_train(self):
        return CULaneTrainTransform(
            self.cfg.img_width, self.cfg.img_height,
            self.cfg.num_classes - 1)

    def apply_train_transform(self, img, label, exist):
        return self.transform((img, label, exist))

    def view(self, img, coords, file_path=None, mode='binary', probmaps=None,
             line_thickness=6):
        """Save a CULane prediction without the legacy point markers.

        ``binary`` renders the dense semantic prediction as a black/white
        mask. ``instance`` renders decoded lanes as continuous colored
        polylines on a black canvas. The coordinates remain the exact ones
        written to the CULane ``.lines.txt`` evaluation files.
        """
        if mode == 'binary':
            if probmaps is None:
                raise ValueError('probmaps are required for binary view mode')
            prediction = np.argmax(probmaps, axis=0) > 0
            crop_height = img.shape[0] - self.cfg.cut_height
            resized = cv2.resize(
                prediction.astype(np.uint8) * 255,
                (img.shape[1], crop_height),
                interpolation=cv2.INTER_NEAREST)
            visualization = np.zeros(img.shape[:2], dtype=np.uint8)
            visualization[self.cfg.cut_height:, :] = resized
        elif mode == 'instance':
            visualization = np.zeros(img.shape, dtype=np.uint8)
            # OpenCV uses BGR. Keep the palette high-contrast on black and
            # deterministic across images.
            colors = (
                (255, 0, 0),
                (0, 255, 0),
                (0, 0, 255),
                (0, 255, 255),
                (255, 0, 255),
                (255, 255, 0),
            )
            for lane_index, coord in enumerate(coords):
                points = np.asarray([
                    (int(x), int(y)) for x, y in coord if x >= 0 and y >= 0
                ], dtype=np.int32)
                if len(points) < 2:
                    continue
                cv2.polylines(
                    visualization, [points.reshape(-1, 1, 2)], False,
                    colors[lane_index % len(colors)],
                    thickness=int(line_thickness), lineType=cv2.LINE_AA)
        else:
            raise ValueError('Unsupported CULane view mode: {}'.format(mode))

        if file_path is not None:
            directory = osp.dirname(file_path)
            if directory and not osp.exists(directory):
                os.makedirs(directory, exist_ok=True)
            cv2.imwrite(file_path, visualization)
        return visualization

    def probmap2lane(self, probmaps, exists, pts=18):
        postprocess_cfg = getattr(self.cfg, 'postprocess', {})
        if postprocess_cfg.get('enabled', False):
            postprocess_type = postprocess_cfg.get('type', 'viterbi')
            if postprocess_type == 'curve_fit':
                return self._probmap2lane_curve_fit(probmaps, exists, pts,
                                                    postprocess_cfg)
            if postprocess_type != 'viterbi':
                raise ValueError('Unsupported CULane postprocess type: {}'.format(
                    postprocess_type))
            return self._probmap2lane_viterbi(probmaps, exists, pts,
                                              postprocess_cfg)
        return self._probmap2lane_argmax(probmaps, exists, pts)

    def _probmap2lane_argmax(self, probmaps, exists, pts=18):
        """Original RESA decoding kept for exact backward compatibility."""
        coords = []
        probmaps = probmaps[1:, ...]
        exists = exists > 0.5
        for probmap, exist in zip(probmaps, exists):
            if exist == 0:
                continue
            probmap = cv2.blur(probmap, (9, 9), borderType=cv2.BORDER_REPLICATE)
            thr = 0.3
            coordinate = np.zeros(pts)
            cut_height = self.cfg.cut_height
            for i in range(pts):
                line = probmap[round(
                    self.cfg.img_height-i*20/(self.ori_imgh-cut_height)*self.cfg.img_height)-1]

                if np.max(line) > thr:
                    coordinate[i] = np.argmax(line)+1
            if np.sum(coordinate > 0) < 2:
                continue
    
            img_coord = np.zeros((pts, 2))
            img_coord[:, :] = -1
            for idx, value in enumerate(coordinate):
                if value > 0:
                    img_coord[idx][0] = round(value*self.ori_imgw/self.cfg.img_width-1)
                    img_coord[idx][1] = round(self.ori_imgh-idx*20-1)
    
            img_coord = img_coord.astype(int)
            coords.append(img_coord)

        return coords

    @staticmethod
    def _peak_candidates(probability_line, top_k, threshold, min_distance):
        """Return separated local probability peaks as ``(x, confidence)``."""
        line = probability_line
        local_maxima = np.where(
            (line >= np.r_[line[0], line[:-1]]) &
            (line >= np.r_[line[1:], line[-1]]) &
            (line >= threshold))[0]
        if len(local_maxima) == 0:
            local_maxima = np.array([int(np.argmax(line))])

        ordered = local_maxima[np.argsort(line[local_maxima])[::-1]]
        candidates = []
        for x in ordered:
            if all(abs(int(x) - existing_x) >= min_distance
                   for existing_x, _ in candidates):
                candidates.append((int(x), float(line[x])))
            if len(candidates) == top_k:
                break
        return candidates

    @staticmethod
    def _viterbi_path(candidates_per_row, width, continuity_weight,
                      curvature_weight):
        """Find a high-probability path with smooth first and second motion."""
        scores = [np.log(np.array([p for _, p in candidates_per_row[0]]) + 1e-8)]
        back_pointers = [np.full(len(candidates_per_row[0]), -1, dtype=np.int32)]

        for row_index in range(1, len(candidates_per_row)):
            current_candidates = candidates_per_row[row_index]
            previous_candidates = candidates_per_row[row_index - 1]
            current_scores = np.full(len(current_candidates), -np.inf)
            current_back_pointer = np.full(len(current_candidates), -1,
                                           dtype=np.int32)

            for current_index, (current_x, current_probability) in enumerate(current_candidates):
                best_score = -np.inf
                best_previous_index = -1
                for previous_index, (previous_x, _) in enumerate(previous_candidates):
                    transition_cost = continuity_weight * abs(
                        current_x - previous_x) / float(width)
                    candidate_score = scores[-1][previous_index] - transition_cost
                    if row_index >= 2:
                        previous_previous_index = back_pointers[-1][previous_index]
                        previous_previous_x = candidates_per_row[row_index - 2][
                            previous_previous_index][0]
                        curvature_cost = curvature_weight * abs(
                            current_x - 2 * previous_x + previous_previous_x) / float(width)
                        candidate_score -= curvature_cost
                    if candidate_score > best_score:
                        best_score = candidate_score
                        best_previous_index = previous_index
                current_scores[current_index] = best_score + np.log(current_probability + 1e-8)
                current_back_pointer[current_index] = best_previous_index
            scores.append(current_scores)
            back_pointers.append(current_back_pointer)

        candidate_index = int(np.argmax(scores[-1]))
        path = []
        for row_index in range(len(candidates_per_row) - 1, -1, -1):
            path.append(candidates_per_row[row_index][candidate_index])
            candidate_index = back_pointers[row_index][candidate_index]
        return list(reversed(path))

    @staticmethod
    def _fill_short_internal_gaps(points, max_gap):
        """Linearly fill only short gaps with two reliable in-image endpoints."""
        filled = points.copy()
        point_index = 0
        while point_index < len(points):
            if points[point_index] > 0:
                point_index += 1
                continue
            gap_start = point_index
            while point_index < len(points) and points[point_index] <= 0:
                point_index += 1
            gap_end = point_index
            gap_length = gap_end - gap_start
            if (gap_length <= max_gap and gap_start > 0 and gap_end < len(points)
                    and points[gap_start - 1] > 0 and points[gap_end] > 0):
                left_x, right_x = points[gap_start - 1], points[gap_end]
                for offset in range(gap_length):
                    filled[gap_start + offset] = (
                        left_x + (right_x - left_x) * (offset + 1) /
                        float(gap_length + 1))
        return filled

    def _probmap2lane_viterbi(self, probmaps, exists, pts, cfg):
        """Continuity-aware CULane decoder used only when explicitly enabled.

        It deliberately does not extrapolate the beginning/end of a lane.  This
        prevents a short high-confidence segment around a CULane crossroad from
        becoming a long false-positive lane.
        """
        coords = []
        candidate_threshold = cfg.get('candidate_threshold', 0.05)
        confidence_threshold = cfg.get('confidence_threshold', 0.3)
        top_k = int(cfg.get('top_k', 5))
        min_peak_distance = int(cfg.get('min_peak_distance', 8))
        continuity_weight = float(cfg.get('continuity_weight', 4.0))
        curvature_weight = float(cfg.get('curvature_weight', 1.5))
        max_gap = int(cfg.get('max_interpolation_gap', 2))

        probmaps = probmaps[1:, ...]
        exists = exists > cfg.get('existence_threshold', 0.5)
        sample_rows = [round(
            self.cfg.img_height - i * 20 / (self.ori_imgh - self.cfg.cut_height)
            * self.cfg.img_height) - 1 for i in range(pts)]

        for probmap, exist in zip(probmaps, exists):
            if not exist:
                continue
            probmap = cv2.blur(probmap, (9, 9), borderType=cv2.BORDER_REPLICATE)
            candidates = [self._peak_candidates(
                probmap[row], top_k, candidate_threshold, min_peak_distance)
                for row in sample_rows]
            path = self._viterbi_path(candidates, self.cfg.img_width,
                                      continuity_weight, curvature_weight)
            coordinate = np.zeros(pts, dtype=np.float32)
            for point_index, (x, probability) in enumerate(path):
                if probability >= confidence_threshold:
                    coordinate[point_index] = x + 1
            coordinate = self._fill_short_internal_gaps(coordinate, max_gap)
            if np.sum(coordinate > 0) < 2:
                continue

            img_coord = np.full((pts, 2), -1, dtype=np.int32)
            for point_index, x in enumerate(coordinate):
                if x > 0:
                    img_coord[point_index][0] = round(
                        x * self.ori_imgw / self.cfg.img_width - 1)
                    img_coord[point_index][1] = round(
                        self.ori_imgh - point_index * 20 - 1)
            coords.append(img_coord)
        return coords

    @staticmethod
    def _robust_polynomial_fit(y_values, x_values, confidences, max_degree,
                               max_iterations):
        """Confidence-weighted polynomial fit with Huber IRLS outlier rejection."""
        if len(y_values) < 2:
            return None

        degree = min(max_degree, len(y_values) - 1)
        y_center = (float(y_values.min()) + float(y_values.max())) / 2.0
        y_scale = max((float(y_values.max()) - float(y_values.min())) / 2.0,
                      1.0)
        normalized_y = (y_values - y_center) / y_scale
        weights = np.sqrt(np.clip(confidences, 1e-6, None))
        coefficients = None

        for _ in range(max_iterations):
            try:
                coefficients = np.polyfit(normalized_y, x_values, degree,
                                          w=weights)
            except (np.linalg.LinAlgError, ValueError):
                return None
            residuals = x_values - np.polyval(coefficients, normalized_y)
            median_residual = np.median(residuals)
            robust_scale = 1.4826 * np.median(
                np.abs(residuals - median_residual))
            if robust_scale < 1e-3:
                break
            huber_delta = 1.5 * robust_scale
            huber_weights = np.minimum(1.0, huber_delta /
                                       (np.abs(residuals) + 1e-6))
            weights = np.sqrt(np.clip(confidences * huber_weights, 1e-6,
                                      None))

        return coefficients, y_center, y_scale

    @staticmethod
    def _subpixel_row_center(probability_line, peak_x, radius):
        """Use a local probability centroid instead of an integer argmax."""
        left = max(0, peak_x - radius)
        right = min(len(probability_line), peak_x + radius + 1)
        weights = probability_line[left:right]
        total_weight = weights.sum()
        if total_weight <= 1e-8:
            return float(peak_x)
        positions = np.arange(left, right, dtype=np.float32)
        return float(np.dot(positions, weights) / total_weight)

    def _probmap2lane_curve_fit(self, probmaps, exists, pts, cfg):
        """Decode lanes by fitting a robust curve to each segmentation map.

        ``extrapolate=False`` emits only points between the lowest and highest
        reliable observations.  ``True`` evaluates the same fitted curve at all
        CULane sample rows, allowing lane completion beyond observed endpoints.
        """
        coords = []
        point_threshold = float(cfg.get('point_threshold', 0.20))
        existence_threshold = float(cfg.get('existence_threshold', 0.50))
        center_radius = int(cfg.get('center_radius', 4))
        max_degree = int(cfg.get('fit_degree', 3))
        max_iterations = int(cfg.get('max_irls_iterations', 3))
        extrapolate = bool(cfg.get('extrapolate', False))
        min_quadratic_points = int(cfg.get('min_points_for_quadratic', 3))
        min_cubic_points = int(cfg.get('min_points_for_cubic', 5))
        min_output_points = int(cfg.get('min_output_points', 2))

        probmaps = probmaps[1:, ...]
        sample_rows = np.array([round(
            self.cfg.img_height - i * 20 / (self.ori_imgh - self.cfg.cut_height)
            * self.cfg.img_height) - 1 for i in range(pts)], dtype=np.float32)

        for probmap, exist in zip(probmaps, exists):
            if exist <= existence_threshold:
                continue
            probmap = cv2.blur(probmap, (9, 9), borderType=cv2.BORDER_REPLICATE)
            observed_indices, observed_x, observed_confidence = [], [], []
            for point_index, row in enumerate(sample_rows.astype(np.int32)):
                probability_line = probmap[row]
                peak_x = int(np.argmax(probability_line))
                peak_confidence = float(probability_line[peak_x])
                if peak_confidence < point_threshold:
                    continue
                observed_indices.append(point_index)
                observed_x.append(self._subpixel_row_center(
                    probability_line, peak_x, center_radius))
                observed_confidence.append(peak_confidence)

            if len(observed_indices) < min_output_points:
                continue
            observed_indices = np.asarray(observed_indices, dtype=np.int32)
            observed_x = np.asarray(observed_x, dtype=np.float32)
            observed_confidence = np.asarray(observed_confidence, dtype=np.float32)
            if len(observed_indices) < min_quadratic_points:
                degree = 1
            elif len(observed_indices) < min_cubic_points:
                degree = min(2, max_degree)
            else:
                degree = max_degree
            fitted = self._robust_polynomial_fit(
                sample_rows[observed_indices], observed_x, observed_confidence,
                degree, max_iterations)
            if fitted is None:
                continue
            coefficients, y_center, y_scale = fitted

            if extrapolate:
                output_indices = np.arange(pts)
            else:
                output_indices = np.arange(observed_indices.min(),
                                           observed_indices.max() + 1)
            normalized_output_y = (sample_rows[output_indices] - y_center) / y_scale
            fitted_x = np.polyval(coefficients, normalized_output_y)
            coordinate = np.zeros(pts, dtype=np.float32)
            valid_x = (fitted_x >= 0) & (fitted_x < self.cfg.img_width)
            coordinate[output_indices[valid_x]] = fitted_x[valid_x] + 1.0
            if np.sum(coordinate > 0) < min_output_points:
                continue

            img_coord = np.full((pts, 2), -1, dtype=np.int32)
            for point_index, x in enumerate(coordinate):
                if x > 0:
                    img_coord[point_index][0] = round(
                        x * self.ori_imgw / self.cfg.img_width - 1)
                    img_coord[point_index][1] = round(
                        self.ori_imgh - point_index * 20 - 1)
            coords.append(img_coord)
        return coords
