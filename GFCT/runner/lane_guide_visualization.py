"""Save GFCT lane guides and their discrete fragment centers."""

from pathlib import Path, PurePosixPath

import cv2
import numpy as np


def _relative_png_name(image_name):
    name = str(image_name).replace('\\', '/').lstrip('/')
    parts = PurePosixPath(name).parts
    if not parts or '..' in parts or ':' in parts[0]:
        raise ValueError('Invalid validation image name: {}'.format(image_name))
    return Path(*parts).with_suffix('.png')


def _validation_canvas(image_path, is_culane, input_size, cut_height):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError('Cannot read validation image: {}'.format(
            image_path))
    if is_culane:
        if not 0 <= cut_height < image.shape[0]:
            raise ValueError('cut_height must be within the image height')
        return image, cut_height

    # Match UAVLaneResize and the UAVLane evaluator's prediction overlay.
    height, width = input_size
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(
        image, (resized_width, resized_height), interpolation=cv2.INTER_CUBIC)
    left = (width - resized_width) // 2
    top = (height - resized_height) // 2
    return cv2.copyMakeBorder(
        resized, top, height - resized_height - top,
        left, width - resized_width - left, cv2.BORDER_REPLICATE), 0


def _guide_heatmap(guide, canvas_size, cut_height):
    height, width = canvas_size
    intensity = np.zeros((height, width), dtype=np.uint8)
    intensity[cut_height:] = np.rint(cv2.resize(
        guide, (width, height - cut_height),
        interpolation=cv2.INTER_LINEAR) * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(intensity, cv2.COLORMAP_JET)
    heatmap[intensity == 0] = 0
    return heatmap


def _center_pixel(center, strip, strips, width, height, cut_height):
    x = (float(center) + 1.0) * width / 2.0 - 0.5
    y = cut_height + (strip + 0.5) * (height - cut_height) / strips - 0.5
    if not np.isfinite(x) or not np.isfinite(y) or \
            x < -0.5 or x > width - 0.5 or \
            y < cut_height or y >= height:
        return None
    return (max(0, min(width - 1, round(x))), round(y))


def _draw_fragment_centers(canvas, coarse, refined, presence, existence,
                           cut_height, threshold):
    """Draw only predicted-present centers inside the retained image area."""
    height, width = canvas.shape[:2]
    strips, lanes = refined.shape
    for lane in range(lanes):
        if existence is not None and existence[lane] < 0.5:
            continue
        hue = int(180 * lane / lanes)
        color = tuple(int(channel) for channel in cv2.cvtColor(
            np.uint8([[[hue, 225, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
        last_visible_point = None
        for strip in range(strips):
            if presence[strip, lane] < threshold:
                continue
            coarse_point = _center_pixel(
                coarse[strip, lane], strip, strips, width, height, cut_height)
            refined_point = _center_pixel(
                refined[strip, lane], strip, strips, width, height, cut_height)
            if coarse_point is not None:
                cv2.drawMarker(
                    canvas, coarse_point, color, cv2.MARKER_TILTED_CROSS,
                    markerSize=9, thickness=1, line_type=cv2.LINE_AA)
            if refined_point is None:
                continue
            cv2.circle(canvas, refined_point, 4, (0, 0, 0), -1,
                       lineType=cv2.LINE_AA)
            cv2.circle(canvas, refined_point, 2, color, -1,
                       lineType=cv2.LINE_AA)
            last_visible_point = refined_point
        if last_visible_point is not None and width >= 64 and \
                height - cut_height >= 64:
            label_origin = (min(width - 30, last_visible_point[0] + 5),
                            max(cut_height + 12, last_visible_point[1] - 6))
            cv2.putText(canvas, str(lane + 1), label_origin,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3,
                        cv2.LINE_AA)
            cv2.putText(canvas, str(lane + 1), label_origin,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                        cv2.LINE_AA)


def _save_png(root, relative_name, image):
    destination = root / relative_name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), image):
        raise OSError('Failed to save visualization: {}'.format(destination))


def save_lane_guide_batch(output, batch, cfg):
    """Save guide heatmaps, fragment points, and their aligned overlay.

    The 0..1 scale is fixed across images and experiments. CULane predictions
    are displayed on the original image canvas below ``cut_height``; UAVLane
    binary predictions use the resized, letterboxed network canvas.
    """
    required = ('lane_guide', 'fragment_coarse_centers', 'fragment_centers',
                'fragment_presence_logits')
    missing = [name for name in required if name not in output]
    if missing:
        raise ValueError(
            '--view-lane-guide requires model outputs: {}'.format(
                ', '.join(missing)))
    guides = output['lane_guide']
    if guides.ndim != 4 or guides.shape[0] != len(batch['meta']['img_name']):
        raise ValueError('lane_guide must have shape [batch, lanes, H, W]')
    coarse = output['fragment_coarse_centers']
    refined = output['fragment_centers']
    presence = output['fragment_presence_logits']
    expected_shape = (guides.shape[0], coarse.shape[1], guides.shape[1])
    if coarse.ndim != 3 or tuple(coarse.shape) != expected_shape or \
            tuple(refined.shape) != expected_shape or \
            tuple(presence.shape) != expected_shape:
        raise ValueError(
            'fragment centers and presence must have shape '
            '[batch, strips, lanes]')

    # The maximum preserves the strongest lane prior at each location. Avoid
    # per-image normalization, which would make a weak guide appear strong.
    combined = guides.detach().float().clamp(0, 1).amax(dim=1).cpu().numpy()
    coarse = coarse.detach().float().cpu().numpy()
    refined = refined.detach().float().cpu().numpy()
    presence = presence.detach().float().sigmoid().cpu().numpy()
    existence = output.get('exist')
    if existence is not None:
        if tuple(existence.shape) != (guides.shape[0], guides.shape[1]):
            raise ValueError('exist must have shape [batch, lanes]')
        existence = existence.detach().float().cpu().numpy()
    output_root = Path(cfg.work_dir) / 'vis'
    is_culane = cfg.dataset.val.type == 'CULane'
    threshold = float(getattr(cfg, 'view_fragment_presence_threshold', 0.5))

    for index, image_name in enumerate(batch['meta']['img_name']):
        image, cut_height = _validation_canvas(
            batch['meta']['full_img_path'][index], is_culane,
            batch['img'].shape[-2:], int(getattr(cfg, 'cut_height', 0)))
        heatmap = _guide_heatmap(
            combined[index], image.shape[:2], cut_height)
        centers_image = image.copy()
        guide_centers_image = heatmap.copy()
        for canvas in (centers_image, guide_centers_image):
            _draw_fragment_centers(
                canvas, coarse[index], refined[index], presence[index],
                None if existence is None else existence[index],
                cut_height, threshold)
        if cut_height:
            centers_image[:cut_height] = image[:cut_height]
            guide_centers_image[:cut_height] = heatmap[:cut_height]

        relative_name = _relative_png_name(image_name)
        _save_png(output_root / 'lane_guide', relative_name, heatmap)
        _save_png(output_root / 'fragment_centers', relative_name,
                  centers_image)
        _save_png(output_root / 'lane_guide_centers', relative_name,
                  guide_centers_image)
