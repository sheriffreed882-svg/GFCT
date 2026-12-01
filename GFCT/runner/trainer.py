"""Training losses for the shared GFCT model."""
import itertools
import torch
from torch import nn
import torch.nn.functional as F
from .registry import TRAINER

def dice_loss(input, target):
    input = input.contiguous().view(input.size()[0], -1)
    target = target.contiguous().view(target.size()[0], -1).float()

    a = torch.sum(input * target, 1)
    b = torch.sum(input * input, 1) + 0.001
    c = torch.sum(target * target, 1) + 0.001
    d = (2 * a) / (b + c)
    return (1-d).mean()


def multiclass_focal_loss(logits, label, ignore_label, gamma=2.0,
                          background_weight=0.25):
    """Pixel-wise focal loss for segmentation logits with ignored pixels masked."""
    valid = label != ignore_label
    safe_label = label.masked_fill(~valid, 0)
    log_probability = F.log_softmax(logits, dim=1)
    log_pt = log_probability.gather(1, safe_label.unsqueeze(1)).squeeze(1)
    focal = -(1.0 - log_pt.exp()).pow(gamma) * log_pt
    class_weight = logits.new_ones(logits.shape[1])
    class_weight[0] = background_weight
    focal = focal * class_weight[safe_label]
    if not valid.any():
        return logits.sum() * 0.0
    return focal[valid].mean()


class _LossBase(nn.Module):
    """Main segmentation loss plus GT-derived fragment supervision."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.loss_type = cfg.loss_type
        loss_cfg = cfg.gfct.get('loss', {})
        self.fragment_cls_weight = float(loss_cfg.get('fragment_cls_weight', 0.2))
        self.center_weight = float(loss_cfg.get('center_weight', 0.2))
        self.direction_weight = float(loss_cfg.get('direction_weight', 0.1))
        self.association_weight = float(loss_cfg.get('association_weight', 0.1))
        self.seed_cls_weight = float(loss_cfg.get('seed_cls_weight', 0.0))
        self.match_class_weight = float(loss_cfg.get('match_class_weight', 1.0))
        self.match_center_weight = float(loss_cfg.get('match_center_weight', 2.0))
        self.fragment_background_weight = float(
            loss_cfg.get('background_weight', 0.25))
        self.focal_gamma = float(loss_cfg.get('focal_gamma', 2.0))
        self.focal_weight = float(loss_cfg.get('focal_weight', 0.5))
        self.focal_background_weight = float(
            loss_cfg.get('focal_background_weight', 0.25))
        # ExistHead already applies sigmoid and therefore returns probabilities.
        self.criterion_exist = nn.BCELoss()
        self._permutations = {}

    def _main_losses(self, output, batch):
        label = batch['label'].long()
        if self.loss_type in ('dice_loss', 'focal_dice'):
            safe_label = label.masked_fill(label == self.cfg.ignore_label, 0)
            target = F.one_hot(
                safe_label, num_classes=self.cfg.num_classes).permute(0, 3, 1, 2)
            probability = F.softmax(output['seg'], dim=1)
            if (label == self.cfg.ignore_label).any():
                valid = (label != self.cfg.ignore_label).unsqueeze(1)
                probability = probability * valid
                target = target * valid
            dice = dice_loss(probability[:, 1:], target[:, 1:])
            if self.loss_type == 'focal_dice':
                focal = multiclass_focal_loss(
                    output['seg'], label, self.cfg.ignore_label,
                    gamma=self.focal_gamma,
                    background_weight=self.focal_background_weight)
                seg_loss = dice + self.focal_weight * focal
            else:
                seg_loss = dice
        else:
            weights = output['seg'].new_ones(self.cfg.num_classes)
            weights[0] = self.cfg.bg_weight
            seg_loss = F.cross_entropy(
                output['seg'], label, weight=weights,
                ignore_index=self.cfg.ignore_label)
        exist_loss = 0.1 * self.criterion_exist(
            output['exist'], batch['exist'].float())
        return seg_loss, exist_loss

    def _fragment_targets(self, label, strips):
        """Derive per-strip lane centers and tangents from segmentation labels."""
        batch, height, width = label.shape
        lanes = self.cfg.num_classes - 1
        centers = label.new_zeros((batch, strips, lanes, 2), dtype=torch.float32)
        valid = torch.zeros((batch, strips, lanes), dtype=torch.bool,
                            device=label.device)
        x_coordinates = torch.linspace(-1.0, 1.0, width, device=label.device)
        y_coordinates = torch.linspace(-1.0, 1.0, height, device=label.device)

        for strip in range(strips):
            start = strip * height // strips
            end = (strip + 1) * height // strips
            strip_label = label[:, start:end]
            for lane_index in range(lanes):
                mask = strip_label == (lane_index + 1)
                mass = mask.sum(dim=(1, 2)).float()
                valid[:, strip, lane_index] = mass > 0
                x_sum = (mask.float() * x_coordinates.view(1, 1, width)).sum(
                    dim=(1, 2))
                y_sum = (mask.float() * y_coordinates[start:end].view(
                    1, end - start, 1)).sum(dim=(1, 2))
                centers[:, strip, lane_index, 0] = x_sum / mass.clamp(min=1.0)
                centers[:, strip, lane_index, 1] = y_sum / mass.clamp(min=1.0)

        directions = torch.zeros_like(centers)
        direction_valid = torch.zeros_like(valid)
        if strips > 1:
            # One-sided tangents at the boundaries, central tangents elsewhere.
            forward_valid = valid[:, :-1] & valid[:, 1:]
            forward = centers[:, 1:] - centers[:, :-1]
            directions[:, :-1] = torch.where(
                forward_valid.unsqueeze(-1), forward, directions[:, :-1])
            direction_valid[:, :-1] |= forward_valid
            backward_valid = valid[:, 1:] & valid[:, :-1]
            backward = centers[:, 1:] - centers[:, :-1]
            directions[:, 1:] = torch.where(
                backward_valid.unsqueeze(-1), backward, directions[:, 1:])
            direction_valid[:, 1:] |= backward_valid
            if strips > 2:
                central_valid = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
                central = centers[:, 2:] - centers[:, :-2]
                directions[:, 1:-1] = torch.where(
                    central_valid.unsqueeze(-1), central, directions[:, 1:-1])
                direction_valid[:, 1:-1] |= central_valid
        directions = F.normalize(directions, dim=-1, eps=1e-6)
        return centers, directions, valid, direction_valid

    def _permutation_indices(self, candidates, targets, device):
        key = (candidates, targets)
        if key not in self._permutations:
            self._permutations[key] = torch.tensor(
                list(itertools.permutations(range(candidates), targets)),
                dtype=torch.long)
        return self._permutations[key].to(device=device)

    def _match(self, logits, coordinates, target_centers, target_valid,
               target_directions, direction_valid):
        """Exact small-set matching, at most 6P4 assignments per strip."""
        batch, strips, candidates, _ = logits.shape
        class_target = torch.zeros(
            (batch, strips, candidates), dtype=torch.long, device=logits.device)
        center_target = torch.zeros_like(coordinates)
        direction_target = torch.zeros_like(coordinates)
        matched = torch.zeros_like(class_target, dtype=torch.bool)
        matched_direction = torch.zeros_like(class_target, dtype=torch.bool)
        lane_ids = torch.zeros_like(class_target)
        log_probability = F.log_softmax(logits, dim=-1)

        for batch_index in range(batch):
            for strip_index in range(strips):
                gt_indices = torch.nonzero(
                    target_valid[batch_index, strip_index], as_tuple=False).flatten()
                target_count = int(gt_indices.numel())
                if target_count == 0:
                    continue
                gt_classes = gt_indices + 1
                class_cost = -log_probability[
                    batch_index, strip_index, :, gt_classes]
                center_cost = torch.cdist(
                    coordinates[batch_index, strip_index],
                    target_centers[batch_index, strip_index, gt_indices], p=1)
                cost = (self.match_class_weight * class_cost +
                        self.match_center_weight * center_cost)
                permutations = self._permutation_indices(
                    candidates, target_count, logits.device)
                columns = torch.arange(target_count, device=logits.device)
                permutation_cost = cost[permutations, columns].sum(dim=1)
                selected = permutations[permutation_cost.argmin()]

                class_target[batch_index, strip_index, selected] = gt_classes
                lane_ids[batch_index, strip_index, selected] = gt_classes
                center_target[batch_index, strip_index, selected] = \
                    target_centers[batch_index, strip_index, gt_indices]
                direction_target[batch_index, strip_index, selected] = \
                    target_directions[batch_index, strip_index, gt_indices]
                matched[batch_index, strip_index, selected] = True
                matched_direction[batch_index, strip_index, selected] = \
                    direction_valid[batch_index, strip_index, gt_indices]
        return (class_target, center_target, direction_target, matched,
                matched_direction, lane_ids)

    @staticmethod
    def _association_loss(logits, lane_ids):
        batch, strips, candidates = lane_ids.shape
        flat_ids = lane_ids.reshape(batch, strips * candidates)
        strip_ids = torch.arange(strips, device=lane_ids.device).repeat_interleave(
            candidates)
        different_strip = strip_ids[:, None] != strip_ids[None, :]
        foreground = flat_ids > 0
        valid_pair = (foreground[:, :, None] & foreground[:, None, :] &
                      different_strip.unsqueeze(0))
        same_lane = flat_ids[:, :, None] == flat_ids[:, None, :]
        positive = valid_pair & same_lane
        negative = valid_pair & ~same_lane
        zero = logits.new_zeros(())
        positive_loss = (F.binary_cross_entropy_with_logits(
            logits[positive], torch.ones_like(logits[positive]))
            if positive.any() else zero)
        negative_loss = (F.binary_cross_entropy_with_logits(
            logits[negative], torch.zeros_like(logits[negative]))
            if negative.any() else zero)
        return positive_loss + negative_loss

    def forward(self, net, batch):
        output = net(batch['img'])
        required = {'fragment_logits', 'fragment_coords',
                    'fragment_direction', 'fragment_assoc'}
        if not required.issubset(output):
            missing = sorted(required.difference(output))
            raise KeyError(f'GFCT auxiliary outputs are missing: {missing}')

        seg_loss, exist_loss = self._main_losses(output, batch)
        logits = output['fragment_logits']
        coordinates = output['fragment_coords']
        directions = output['fragment_direction']
        target_data = self._fragment_targets(batch['label'].long(), logits.shape[1])
        matched_data = self._match(
            logits, coordinates, target_data[0], target_data[2],
            target_data[1], target_data[3])
        (class_target, center_target, direction_target, matched,
         matched_direction, lane_ids) = matched_data

        fragment_class_weights = logits.new_ones(self.cfg.num_classes)
        fragment_class_weights[0] = self.fragment_background_weight
        class_loss = F.cross_entropy(
            logits.reshape(-1, self.cfg.num_classes), class_target.reshape(-1),
            weight=fragment_class_weights)
        if self.seed_cls_weight > 0.0:
            seed_logits = output.get('fragment_seed_logits')
            if seed_logits is None:
                raise KeyError('seed_cls_weight requires fragment_seed_logits')
            seed_class_loss = F.cross_entropy(
                seed_logits.reshape(-1, self.cfg.num_classes),
                class_target.reshape(-1), weight=fragment_class_weights)
        else:
            seed_class_loss = logits.new_zeros(())
        center_loss = (F.smooth_l1_loss(
            coordinates[matched], center_target[matched])
            if matched.any() else coordinates.new_zeros(()))
        direction_loss = ((1.0 - (directions[matched_direction] *
                                   direction_target[matched_direction]).sum(-1)).mean()
                          if matched_direction.any() else directions.new_zeros(()))
        association_loss = self._association_loss(
            output['fragment_assoc'], lane_ids)
        post_association_logits = output.get('fragment_assoc_post')
        post_association_loss = (
            self._association_loss(post_association_logits, lane_ids)
            if post_association_logits is not None else logits.new_zeros(()))
        graph = output.get('fragment_graph')
        graph_peak = (graph.max(dim=-1).values.mean()
                      if graph is not None else logits.new_zeros(()))

        loss = seg_loss * self.cfg.seg_loss_weight + exist_loss
        loss = loss + (
            self.fragment_cls_weight * class_loss +
            self.seed_cls_weight * seed_class_loss +
            self.center_weight * center_loss +
            self.direction_weight * direction_loss +
            self.association_weight * association_loss)
        return {
            'loss': loss,
            'loss_stats': {
                'seg_loss': seg_loss,
                'exist_loss': exist_loss,
                'fragment_cls_loss': class_loss,
                'fragment_seed_cls_loss': seed_class_loss,
                'fragment_center_loss': center_loss,
                'fragment_direction_loss': direction_loss,
                'fragment_assoc_loss': association_loss,
                'fragment_assoc_post_loss': post_association_loss,
                'fragment_graph_peak': graph_peak,
            },
        }


@TRAINER.register_module
class GFCTTrainer(_LossBase):
    """Final mask plus trajectory presence, position and LineIoU losses."""

    def __init__(self, cfg):
        super().__init__(cfg)
        loss = cfg.gfct.loss
        self.presence_weight = float(loss.get('presence_weight', 0.20))
        self.center_weight = float(loss.get('center_weight', 0.20))
        self.line_iou_weight = float(loss.get('line_iou_weight', 0.50))
        self.center_beta = float(loss.get('center_beta', 0.02))
        self.line_half_width = (2 * float(loss.get('line_half_width_pixels', 15.0)) /
                                cfg.img_width)

    def trajectory_targets(self, label, strips):
        batch, height, width = label.shape
        lanes = self.cfg.num_classes - 1
        centers = torch.zeros(batch, strips, lanes, device=label.device)
        present = torch.zeros_like(centers, dtype=torch.bool)
        supervised = torch.zeros_like(centers, dtype=torch.bool)
        x = (torch.arange(width, device=label.device,
                          dtype=torch.float32) + 0.5) / width * 2 - 1
        for strip in range(strips):
            start, end = strip * height // strips, (strip + 1) * height // strips
            patch = label[:, start:end]
            complete = (patch != self.cfg.ignore_label).flatten(1).all(1)
            for lane in range(lanes):
                mask = patch == lane + 1
                mass = mask.sum((1, 2))
                valid = mass > 0
                present[:, strip, lane] = valid
                # A partial ignore region cannot prove absence, but a positive
                # lane pixel remains a valid target.
                supervised[:, strip, lane] = complete | valid
                centers[:, strip, lane] = (
                    (mask.float() * x.view(1, 1, width)).sum((1, 2)) /
                    mass.clamp_min(1))
        return centers, present, supervised

    def line_iou_loss(self, prediction, target, valid):
        if not valid.any():
            return prediction.sum() * 0
        distance = (prediction[valid] - target[valid]).abs()
        intersection = (2 * self.line_half_width - distance).clamp_min(0)
        union = 2 * self.line_half_width + distance
        return 1 - (intersection / union.clamp_min(1e-6)).mean()

    def forward(self, net, batch):
        output = net(batch['img'])
        seg_loss, exist_loss = self._main_losses(output, batch)
        centers = output['fragment_centers']
        presence_logits = output['fragment_presence_logits']
        target, present, supervised = self.trajectory_targets(
            batch['label'].long(), centers.shape[1])
        presence_loss = (F.binary_cross_entropy_with_logits(
            presence_logits[supervised], present[supervised].float())
            if supervised.any() else presence_logits.sum() * 0)
        center_loss = (F.smooth_l1_loss(
            centers[present], target[present], beta=self.center_beta)
            if present.any() else centers.sum() * 0)
        line_iou = self.line_iou_loss(centers, target, present)
        loss = (self.cfg.seg_loss_weight * seg_loss + exist_loss +
                self.presence_weight * presence_loss +
                self.center_weight * center_loss +
                self.line_iou_weight * line_iou)
        with torch.no_grad():
            predicted = (presence_logits.sigmoid() >= 0.5) & supervised
            actual = present & supervised
            true_positive = (predicted & actual).sum().float()
            center_mae = ((centers[present] - target[present]).abs().mean() *
                          batch['label'].shape[-1] / 2
                          if present.any() else centers.sum() * 0)
        return dict(loss=loss, loss_stats=dict(
            seg_loss=seg_loss, exist_loss=exist_loss,
            fragment_presence_loss=presence_loss,
            fragment_center_loss=center_loss,
            fragment_line_iou_loss=line_iou,
            fragment_center_mae_px=center_mae,
            fragment_exist_precision=(true_positive /
                predicted.sum().clamp_min(1)),
            fragment_exist_recall=(true_positive /
                actual.sum().clamp_min(1)),
            lane_guide_mean=output['lane_guide'].detach().mean()))


@TRAINER.register_module
class GFCTUAVTrainer(GFCTTrainer):
    """Train one binary mask while retaining local fragment supervision.

    Lane slots are used only to teach fragment trajectories.  In particular,
    this trainer deliberately has no whole-image, 16-way existence loss.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        loss = cfg.gfct.loss
        self.binary_focal_weight = float(loss.get('focal_weight', 0.5))
        self.binary_focal_gamma = float(loss.get('focal_gamma', 2.0))
        self.background_weight = float(
            loss.get('focal_background_weight', 0.25))

    @staticmethod
    def _binary_dice(probability, target, valid):
        probability = probability * valid
        target = target * valid
        intersection = (probability * target).flatten(1).sum(1)
        denominator = (probability.square() + target.square()).flatten(1).sum(1)
        return (1.0 - (2.0 * intersection + 1e-3) /
                (denominator + 1e-3)).mean()

    def _binary_focal(self, logits, target, valid):
        bce = F.binary_cross_entropy_with_logits(
            logits, target, reduction='none')
        probability = logits.sigmoid()
        pt = probability * target + (1.0 - probability) * (1.0 - target)
        class_weight = (target + (1.0 - target) * self.background_weight)
        focal = (1.0 - pt).pow(self.binary_focal_gamma) * bce * class_weight
        if not valid.any():
            return logits.sum() * 0.0
        return focal[valid].mean()

    def forward(self, net, batch):
        output = net(batch['img'])
        logits = output['binary_seg_logits'].squeeze(1)
        target_binary = batch['binary_label'].float()
        valid = batch['label'] != self.cfg.ignore_label
        probability = logits.sigmoid()
        dice = self._binary_dice(
            probability, target_binary, valid.float())
        focal = self._binary_focal(logits, target_binary, valid)
        segmentation = dice + self.binary_focal_weight * focal

        centers = output['fragment_centers']
        presence_logits = output['fragment_presence_logits']
        target, present, supervised = self.trajectory_targets(
            batch['label'].long(), centers.shape[1])
        presence_loss = (F.binary_cross_entropy_with_logits(
            presence_logits[supervised], present[supervised].float())
            if supervised.any() else presence_logits.sum() * 0.0)
        center_loss = (F.smooth_l1_loss(
            centers[present], target[present], beta=self.center_beta)
            if present.any() else centers.sum() * 0.0)
        line_iou = self.line_iou_loss(centers, target, present)
        loss = (self.cfg.seg_loss_weight * segmentation +
                self.presence_weight * presence_loss +
                self.center_weight * center_loss +
                self.line_iou_weight * line_iou)

        with torch.no_grad():
            predicted = (presence_logits.sigmoid() >= 0.5) & supervised
            actual = present & supervised
            true_positive = (predicted & actual).sum().float()
            precision = true_positive / predicted.sum().clamp_min(1)
            recall = true_positive / actual.sum().clamp_min(1)
            center_mae = ((centers[present] - target[present]).abs().mean() *
                          batch['label'].shape[-1] / 2
                          if present.any() else centers.sum() * 0.0)
        return dict(loss=loss, loss_stats=dict(
            binary_dice_loss=dice,
            binary_focal_loss=focal,
            fragment_presence_loss=presence_loss,
            fragment_center_loss=center_loss,
            fragment_line_iou_loss=line_iou,
            fragment_center_mae_px=center_mae,
            fragment_precision=precision,
            fragment_recall=recall,
            lane_guide_mean=output['lane_guide'].detach().mean()))
