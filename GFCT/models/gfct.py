"""GFCT R34 lane model for TuSimple, CULane and UAVLane."""
import torch
from torch import nn
import torch.nn.functional as F
from . import resnet as resnet_module
from .registry import NET

class MultiScaleLaneBackbone(nn.Module):
    """ResNet C2/C3/C4 adapter with a common 1/8 output resolution."""

    def __init__(self, cfg, channels):
        super().__init__()
        backbone_cfg = cfg.backbone
        in_channels = list(backbone_cfg.get('in_channels', [64, 128, 256, 512]))
        if in_channels[3] <= 0:
            raise ValueError('GFCT requires a ResNet backbone with layer4 enabled')
        constructor = getattr(resnet_module, backbone_cfg.resnet)
        self.model = constructor(
            pretrained=backbone_cfg.pretrained,
            replace_stride_with_dilation=backbone_cfg.replace_stride_with_dilation,
            in_channels=in_channels,
        )
        expansion = self.model.expansion
        adapter_channels = int(cfg.gfct.get('adapter_channels', channels // 2))
        self.projections = nn.ModuleList([
            self._projection(in_channels[1] * expansion, adapter_channels),
            self._projection(in_channels[2] * expansion, adapter_channels),
            self._projection(in_channels[3] * expansion, adapter_channels),
        ])
        self.fusion = nn.Sequential(
            nn.Conv2d(adapter_channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _projection(input_channels, output_channels):
        return nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, image, return_low_level=False):
        model = self.model
        feature = model.maxpool(model.relu(model.bn1(model.conv1(image))))
        feature = model.layer1(feature)
        low_level = feature
        c2 = model.layer2(feature)
        c3 = model.layer3(c2)
        c4 = model.layer4(c3)
        target_size = c2.shape[-2:]
        stages = []
        for projection, stage in zip(self.projections, (c2, c3, c4)):
            stage = projection(stage)
            if stage.shape[-2:] != target_size:
                stage = F.interpolate(stage, size=target_size, mode='bilinear',
                                      align_corners=False)
            stages.append(stage)
        fused = self.fusion(torch.cat(stages, dim=1))
        return (fused, low_level) if return_low_level else fused


class PositionBlock(nn.Module):
    def __init__(self, channels, heads, ratio, dropout):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.position_bias = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, heads))
        self.projection = nn.Linear(channels, channels)
        self.mlp = nn.Sequential(nn.Linear(channels, int(channels * ratio)), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(int(channels * ratio), channels))
        self.dropout = nn.Dropout(dropout)
        self.attention_scale = nn.Parameter(torch.full((channels,), 0.1))
        self.mlp_scale = nn.Parameter(torch.full((channels,), 0.1))

    def forward(self, tokens, coords):
        b, n, c = tokens.shape
        q, k, v = self.qkv(self.norm1(tokens)).reshape(
            b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        delta = coords[:, :, None] - coords[:, None, :]
        geometry = torch.cat((delta, delta.norm(dim=-1, keepdim=True)), -1)
        bias = self.position_bias(geometry).permute(0, 3, 1, 2)
        attention = self.dropout((q @ k.transpose(-1, -2) / (c // self.heads)**0.5 + bias).softmax(-1))
        update = (attention @ v).transpose(1, 2).reshape(b, n, c)
        tokens = tokens + self.attention_scale * self.projection(update)
        return tokens + self.mlp_scale * self.mlp(self.norm2(tokens))


class GlobalLaneHypotheses(nn.Module):
    """Create one globally informed query and coarse trajectory per lane ID."""

    def __init__(self, channels, lanes, strips, heads, dropout):
        super().__init__()
        self.lanes = lanes
        self.strips = strips
        self.queries = nn.Parameter(torch.empty(lanes, channels))
        self.coordinate_projection = nn.Sequential(
            nn.Linear(2, channels), nn.GELU(), nn.Linear(channels, channels))
        self.memory_norm = nn.LayerNorm(channels)
        self.query_norm = nn.LayerNorm(channels)
        self.cross_attention = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True)
        self.relation_norm = nn.LayerNorm(channels)
        self.lane_attention = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True)
        self.scene_projection = nn.Sequential(
            nn.Linear(channels, channels), nn.GELU(), nn.Linear(channels, channels))
        self.output_norm = nn.LayerNorm(channels)
        self.trajectory = nn.Linear(channels, strips)
        self.exist = nn.Linear(channels, 1)

        nn.init.normal_(self.queries, std=0.02)
        nn.init.zeros_(self.trajectory.weight)
        # Left-to-right slot priors only initialize the hypotheses; attention
        # predicts an image-dependent curve for every slot.
        initial_x = torch.linspace(-0.65, 0.65, lanes)
        self.register_buffer('initial_x', initial_x)
        nn.init.zeros_(self.trajectory.bias)

    def forward(self, feature):
        batch, _, height, width = feature.shape
        y = torch.linspace(-1, 1, height, device=feature.device,
                           dtype=feature.dtype)
        x = torch.linspace(-1, 1, width, device=feature.device,
                           dtype=feature.dtype)
        gy, gx = torch.meshgrid(y, x, indexing='ij')
        coordinates = torch.stack((gx, gy), -1).reshape(1, height * width, 2)
        memory = feature.flatten(2).transpose(1, 2)
        memory = self.memory_norm(
            memory + self.coordinate_projection(coordinates))
        queries = self.queries.unsqueeze(0).expand(batch, -1, -1)
        update, _ = self.cross_attention(
            self.query_norm(queries), memory, memory, need_weights=False)
        scene = self.scene_projection(feature.mean((2, 3))).unsqueeze(1)
        queries = queries + update + scene
        # Inter-lane interaction is deliberately restricted to four global
        # hypotheses. Dense/fragment features remain lane-specific.
        relation, _ = self.lane_attention(
            self.relation_norm(queries), self.relation_norm(queries),
            self.relation_norm(queries), need_weights=False)
        queries = self.output_norm(queries + relation)
        residual = self.trajectory(queries).tanh()
        centers = (self.initial_x.view(1, self.lanes, 1) + residual).clamp(-1, 1)
        centers = centers.transpose(1, 2)
        existence_logits = self.exist(queries).squeeze(-1)
        return queries, centers, existence_logits


class CorridorFragmentSampler(nn.Module):
    """Sample local evidence around a globally predicted lane trajectory."""

    def __init__(self, samples=7, radius=0.12):
        super().__init__()
        if samples < 1 or radius <= 0:
            raise ValueError('corridor samples and radius must be positive')
        self.samples = int(samples)
        self.radius = float(radius)

    def forward(self, feature, centers):
        batch, channels, _, _ = feature.shape
        strips, lanes = centers.shape[1:]
        y = (torch.arange(strips, device=feature.device,
                          dtype=feature.dtype) + 0.5) / strips * 2 - 1
        offsets = torch.linspace(-self.radius, self.radius, self.samples,
                                 device=feature.device, dtype=feature.dtype)
        gx = centers.permute(0, 2, 1).unsqueeze(-1) + offsets
        gy = y.view(1, 1, strips, 1).expand(batch, lanes, strips, self.samples)
        grid = torch.stack((gx.clamp(-1, 1), gy), -1)
        expanded = feature[:, None].expand(-1, lanes, -1, -1, -1).reshape(
            batch * lanes, channels, *feature.shape[-2:])
        sampled = F.grid_sample(
            expanded, grid.reshape(batch * lanes, strips, self.samples, 2),
            mode='bilinear', padding_mode='border', align_corners=True)
        return sampled.mean(-1).transpose(1, 2).reshape(
            batch, lanes, strips, channels).permute(0, 2, 1, 3)


class HypothesisMaskDecoder(nn.Module):
    """Generate dense lane masks from pixels, queries and completed fragments."""

    def __init__(self, channels, low_channels, lanes, detail_channels,
                 guide_sigma_pixels, input_width):
        super().__init__()
        self.lanes = lanes
        self.sigma = 2 * float(guide_sigma_pixels) / float(input_width)
        self.high_projection = nn.Sequential(
            nn.Conv2d(channels, detail_channels, 1, bias=False),
            nn.BatchNorm2d(detail_channels), nn.ReLU(inplace=True))
        self.low_projection = nn.Sequential(
            nn.Conv2d(low_channels, detail_channels, 1, bias=False),
            nn.BatchNorm2d(detail_channels), nn.ReLU(inplace=True))
        self.detail_fusion = nn.Sequential(
            nn.Conv2d(2 * detail_channels, detail_channels, 3, padding=1,
                      bias=False), nn.BatchNorm2d(detail_channels),
            nn.ReLU(inplace=True))
        self.base_head = nn.Sequential(
            nn.Conv2d(detail_channels, detail_channels, 3, padding=1,
                      bias=False), nn.BatchNorm2d(detail_channels),
            nn.ReLU(inplace=True), nn.Conv2d(detail_channels, lanes + 1, 1))
        self.query_film = nn.Linear(channels, 2 * detail_channels)
        self.fragment_film = nn.Linear(channels, 2 * detail_channels)
        self.mask_head = nn.Sequential(
            nn.Conv2d(detail_channels + 1, detail_channels, 3, padding=1,
                      bias=False), nn.GroupNorm(8, detail_channels),
            nn.GELU(), nn.Conv2d(detail_channels, 1, 1))

    def line_guides(self, centers, presence, existence, height, width):
        centers = F.interpolate(
            centers.permute(0, 2, 1), size=height, mode='linear',
            align_corners=False)
        confidence = F.interpolate(
            presence.sigmoid().permute(0, 2, 1), size=height, mode='linear',
            align_corners=False)
        confidence = confidence * existence.sigmoid().unsqueeze(-1)
        x = (torch.arange(width, device=centers.device,
                          dtype=centers.dtype) + 0.5) / width * 2 - 1
        guide = torch.exp(-0.5 * (
            (x.view(1, 1, 1, width) - centers.unsqueeze(-1)) /
            self.sigma).square())
        return guide * confidence.unsqueeze(-1)

    def forward(self, high, low, queries, fragments, centers, presence,
                existence, output_size):
        high = F.interpolate(self.high_projection(high), size=low.shape[-2:],
                             mode='bilinear', align_corners=False)
        detail = self.detail_fusion(torch.cat((high, self.low_projection(low)), 1))
        base = self.base_head(detail)
        batch, detail_channels, height, width = detail.shape
        strip_context = fragments.permute(0, 2, 3, 1).reshape(
            batch * self.lanes, -1, fragments.shape[1])
        strip_context = F.interpolate(strip_context, size=height, mode='linear',
                                      align_corners=False)
        strip_context = strip_context.reshape(
            batch, self.lanes, -1, height).permute(0, 1, 3, 2)
        film = self.query_film(queries).unsqueeze(2) + \
            self.fragment_film(strip_context)
        scale, bias = film.chunk(2, -1)
        scale = scale.tanh().permute(0, 1, 3, 2).unsqueeze(-1)
        bias = bias.permute(0, 1, 3, 2).unsqueeze(-1)
        conditioned = detail[:, None] * (1 + 0.25 * scale) + 0.25 * bias
        guide = self.line_guides(
            centers, presence, existence, height, width)
        masks = self.mask_head(torch.cat((conditioned, guide.unsqueeze(2)), 2).reshape(
            batch * self.lanes, detail_channels + 1, height, width))
        masks = masks.reshape(batch, self.lanes, height, width)
        logits = torch.cat((base[:, :1], base[:, 1:] + masks), 1)
        return (F.interpolate(logits, size=output_size, mode='bilinear',
                              align_corners=False), guide)


class _GFCTMultiClass(nn.Module):
    """Global-hypothesis-first GFCT, retaining segmentation as final output."""

    backbone_class = MultiScaleLaneBackbone

    def __init__(self, cfg):
        super().__init__()
        g = cfg.gfct
        channels = int(g.get('channels', 128))
        heads = int(g.get('heads', 4))
        self.strips = int(g.get('strips', 18))
        self.lanes = cfg.num_classes - 1
        if channels % heads or self.strips < 2:
            raise ValueError('channels must divide heads and strips must be >= 2')
        self.backbone = self.backbone_class(cfg, channels)
        self.hypotheses = GlobalLaneHypotheses(
            channels, self.lanes, self.strips, heads,
            float(g.get('dropout', 0.0)))
        self.sampler = CorridorFragmentSampler(
            int(g.get('corridor_samples', 7)),
            float(g.get('corridor_radius', 0.12)))
        self.strip_embedding = nn.Parameter(
            torch.randn(self.strips, channels) * 0.02)
        self.geometry_projection = nn.Sequential(
            nn.Linear(2, channels), nn.GELU(), nn.Linear(channels, channels))
        self.blocks = nn.ModuleList([PositionBlock(
            channels, heads, float(g.get('mlp_ratio', 4.0)),
            float(g.get('dropout', 0.0)))
            for _ in range(int(g.get('depth', 3)))])
        self.fragment_norm = nn.LayerNorm(channels)
        self.center_refinement = nn.Linear(channels, 1)
        self.presence_head = nn.Linear(channels, 1)
        nn.init.zeros_(self.center_refinement.weight)
        nn.init.zeros_(self.center_refinement.bias)
        self.max_center_shift = float(g.get('max_center_shift', 0.20))
        # The R34 config may omit ``in_channels``;
        # MultiScaleLaneBackbone intentionally supports that legacy omission.
        # Keep the detail branch on the same compatible default.
        if hasattr(self.backbone, 'low_channels'):
            low_channels = int(self.backbone.low_channels)
        else:
            backbone_channels = list(cfg.backbone.get(
                'in_channels', [64, 128, 256, 512]))
            low_channels = (int(backbone_channels[0]) *
                            int(self.backbone.model.expansion))
        self.decoder = HypothesisMaskDecoder(
            channels, low_channels, self.lanes,
            int(g.get('detail_channels', 64)),
            float(g.get('guide_sigma_pixels', 10.0)), cfg.img_width)

    def forward(self, image):
        feature, low = self.backbone(image, return_low_level=True)
        queries, coarse_centers, existence_logits = self.hypotheses(feature)
        fragments = self.sampler(feature, coarse_centers)
        batch, strips, lanes, channels = fragments.shape
        y = (torch.arange(strips, device=feature.device,
                          dtype=feature.dtype) + 0.5) / strips * 2 - 1
        coords = torch.stack((coarse_centers,
                              y.view(1, strips, 1).expand_as(coarse_centers)), -1)
        fragments = (fragments + queries[:, None] +
                     self.strip_embedding[None, :, None] +
                     self.geometry_projection(coords))
        # Lane-wise completion connects upper/lower evidence through occlusion
        # without allowing another lane's fragments to contaminate the sequence.
        sequence = fragments.permute(0, 2, 1, 3).reshape(
            batch * lanes, strips, channels)
        sequence_coords = coords.permute(0, 2, 1, 3).reshape(
            batch * lanes, strips, 2)
        for block in self.blocks:
            sequence = block(sequence, sequence_coords)
        fragments = self.fragment_norm(sequence).reshape(
            batch, lanes, strips, channels).permute(0, 2, 1, 3)
        centers = (coarse_centers + self.max_center_shift *
                   self.center_refinement(fragments).squeeze(-1).tanh()).clamp(-1, 1)
        presence_logits = self.presence_head(fragments).squeeze(-1)
        seg, guides = self.decoder(
            feature, low, queries, fragments, centers, presence_logits,
            existence_logits, image.shape[-2:])
        return dict(
            seg=seg, exist=existence_logits.sigmoid(),
            lane_exist_logits=existence_logits, lane_query=queries,
            fragment_coarse_centers=coarse_centers,
            fragment_centers=centers,
            fragment_presence_logits=presence_logits,
            lane_guide=guides)


class UAVGlobalLaneHypotheses(nn.Module):
    """Produce latent lane trajectories without classifying global existence."""

    def __init__(self, channels, lanes, strips, heads, dropout,
                 initial_extent=0.95):
        super().__init__()
        self.lanes = lanes
        self.strips = strips
        self.queries = nn.Parameter(torch.empty(lanes, channels))
        self.coordinate_projection = nn.Sequential(
            nn.Linear(2, channels), nn.GELU(), nn.Linear(channels, channels))
        self.memory_norm = nn.LayerNorm(channels)
        self.query_norm = nn.LayerNorm(channels)
        self.cross_attention = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True)
        self.relation_norm = nn.LayerNorm(channels)
        self.lane_attention = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True)
        self.scene_projection = nn.Sequential(
            nn.Linear(channels, channels), nn.GELU(), nn.Linear(channels, channels))
        self.output_norm = nn.LayerNorm(channels)
        self.trajectory = nn.Linear(channels, strips)

        nn.init.normal_(self.queries, std=0.02)
        nn.init.zeros_(self.trajectory.weight)
        nn.init.zeros_(self.trajectory.bias)
        self.register_buffer(
            'initial_x', torch.linspace(-initial_extent, initial_extent, lanes))

    def forward(self, feature):
        batch, _, height, width = feature.shape
        y = torch.linspace(-1, 1, height, device=feature.device,
                           dtype=feature.dtype)
        x = torch.linspace(-1, 1, width, device=feature.device,
                           dtype=feature.dtype)
        gy, gx = torch.meshgrid(y, x, indexing='ij')
        coordinates = torch.stack((gx, gy), -1).reshape(1, height * width, 2)
        memory = feature.flatten(2).transpose(1, 2)
        memory = self.memory_norm(
            memory + self.coordinate_projection(coordinates))
        queries = self.queries.unsqueeze(0).expand(batch, -1, -1)
        update, _ = self.cross_attention(
            self.query_norm(queries), memory, memory, need_weights=False)
        scene = self.scene_projection(feature.mean((2, 3))).unsqueeze(1)
        queries = queries + update + scene
        normalized = self.relation_norm(queries)
        relation, _ = self.lane_attention(
            normalized, normalized, normalized, need_weights=False)
        queries = self.output_norm(queries + relation)
        residual = self.trajectory(queries).tanh()
        centers = (self.initial_x.view(1, self.lanes, 1) + residual).clamp(-1, 1)
        return queries, centers.transpose(1, 2)


class UAVBinaryMaskDecoder(nn.Module):
    """Merge locally present, fragment-conditioned lane masks into one mask."""

    def __init__(self, channels, low_channels, lanes, detail_channels,
                 guide_sigma_pixels, input_width, lane_chunk_size=4):
        super().__init__()
        self.lanes = lanes
        self.sigma = 2 * float(guide_sigma_pixels) / float(input_width)
        self.lane_chunk_size = max(1, int(lane_chunk_size))
        self.high_projection = nn.Sequential(
            nn.Conv2d(channels, detail_channels, 1, bias=False),
            nn.BatchNorm2d(detail_channels), nn.ReLU(inplace=True))
        self.low_projection = nn.Sequential(
            nn.Conv2d(low_channels, detail_channels, 1, bias=False),
            nn.BatchNorm2d(detail_channels), nn.ReLU(inplace=True))
        self.detail_fusion = nn.Sequential(
            nn.Conv2d(2 * detail_channels, detail_channels, 3, padding=1,
                      bias=False), nn.BatchNorm2d(detail_channels),
            nn.ReLU(inplace=True))
        self.base_head = nn.Sequential(
            nn.Conv2d(detail_channels, detail_channels, 3, padding=1,
                      bias=False), nn.BatchNorm2d(detail_channels),
            nn.ReLU(inplace=True), nn.Conv2d(detail_channels, 2, 1))
        self.query_film = nn.Linear(channels, 2 * detail_channels)
        self.fragment_film = nn.Linear(channels, 2 * detail_channels)
        self.mask_head = nn.Sequential(
            nn.Conv2d(detail_channels + 1, detail_channels, 3, padding=1,
                      bias=False), nn.GroupNorm(8, detail_channels),
            nn.GELU(), nn.Conv2d(detail_channels, 1, 1))

    def line_guides(self, centers, presence, height, width):
        centers = F.interpolate(
            centers.permute(0, 2, 1), size=height, mode='linear',
            align_corners=False)
        confidence = F.interpolate(
            presence.sigmoid().permute(0, 2, 1), size=height,
            mode='linear', align_corners=False)
        x = (torch.arange(width, device=centers.device,
                          dtype=centers.dtype) + 0.5) / width * 2 - 1
        guides = torch.exp(-0.5 * (
            (x.view(1, 1, 1, width) - centers.unsqueeze(-1)) /
            self.sigma).square())
        return guides * confidence.unsqueeze(-1), confidence

    def _lane_masks(self, detail, queries, strip_context, guides):
        batch, detail_channels, height, width = detail.shape
        masks = []
        for start in range(0, self.lanes, self.lane_chunk_size):
            end = min(start + self.lane_chunk_size, self.lanes)
            chunk = end - start
            film = (self.query_film(queries[:, start:end]).unsqueeze(2) +
                    self.fragment_film(strip_context[:, start:end]))
            scale, bias = film.chunk(2, -1)
            scale = scale.tanh().permute(0, 1, 3, 2).unsqueeze(-1)
            bias = bias.permute(0, 1, 3, 2).unsqueeze(-1)
            conditioned = (detail[:, None] * (1 + 0.25 * scale) +
                           0.25 * bias)
            mask_input = torch.cat(
                (conditioned, guides[:, start:end].unsqueeze(2)), dim=2)
            chunk_masks = self.mask_head(mask_input.reshape(
                batch * chunk, detail_channels + 1, height, width))
            masks.append(chunk_masks.reshape(batch, chunk, height, width))
        return torch.cat(masks, dim=1)

    def forward(self, high, low, queries, fragments, centers, presence,
                output_size):
        high = F.interpolate(
            self.high_projection(high), size=low.shape[-2:], mode='bilinear',
            align_corners=False)
        detail = self.detail_fusion(
            torch.cat((high, self.low_projection(low)), dim=1))
        base = self.base_head(detail)
        batch, _, height, width = detail.shape

        strip_context = fragments.permute(0, 2, 3, 1).reshape(
            batch * self.lanes, -1, fragments.shape[1])
        strip_context = F.interpolate(
            strip_context, size=height, mode='linear', align_corners=False)
        strip_context = strip_context.reshape(
            batch, self.lanes, -1, height).permute(0, 1, 3, 2)
        guides, presence_map = self.line_guides(
            centers, presence, height, width)
        masks = self._lane_masks(
            detail, queries, strip_context, guides)

        # Local presence replaces the brittle whole-image existence decision.
        # A max merge prevents duplicate queries from inflating foreground
        # probability while allowing every spatial location one owning query.
        lane_scores = (base[:, 1:2] + masks +
                       F.logsigmoid(presence_map).unsqueeze(-1))
        foreground = lane_scores.amax(dim=1, keepdim=True)
        binary_logits = torch.cat((base[:, :1], foreground), dim=1)
        binary_logits = F.interpolate(
            binary_logits, size=output_size, mode='bilinear',
            align_corners=False)
        mask_logits = F.interpolate(
            masks, size=output_size, mode='bilinear', align_corners=False)
        return binary_logits, guides, mask_logits


class _GFCTBinary(_GFCTMultiClass):
    """Non-invasive UAVLane GFCT variant with a binary final prediction."""

    def __init__(self, cfg):
        # Rebuild explicitly so the CULane existence and multiclass heads are
        # never instantiated in this variant.
        nn.Module.__init__(self)
        g = cfg.gfct
        channels = int(g.get('channels', 128))
        heads = int(g.get('heads', 4))
        self.strips = int(g.get('strips', 18))
        self.lanes = int(cfg.num_classes - 1)
        if channels % heads or self.strips < 2:
            raise ValueError('channels must divide heads and strips must be >= 2')
        self.backbone = self.backbone_class(cfg, channels)
        self.hypotheses = UAVGlobalLaneHypotheses(
            channels, self.lanes, self.strips, heads,
            float(g.get('dropout', 0.0)),
            float(g.get('hypothesis_extent', 0.95)))
        self.sampler = CorridorFragmentSampler(
            int(g.get('corridor_samples', 7)),
            float(g.get('corridor_radius', 0.04)))
        self.strip_embedding = nn.Parameter(
            torch.randn(self.strips, channels) * 0.02)
        self.geometry_projection = nn.Sequential(
            nn.Linear(2, channels), nn.GELU(), nn.Linear(channels, channels))
        self.blocks = nn.ModuleList([
            PositionBlock(
                channels, heads, float(g.get('mlp_ratio', 4.0)),
                float(g.get('dropout', 0.0)))
            for _ in range(int(g.get('depth', 3)))])
        self.fragment_norm = nn.LayerNorm(channels)
        self.center_refinement = nn.Linear(channels, 1)
        self.presence_head = nn.Linear(channels, 1)
        nn.init.zeros_(self.center_refinement.weight)
        nn.init.zeros_(self.center_refinement.bias)
        self.max_center_shift = float(g.get('max_center_shift', 0.08))

        if hasattr(self.backbone, 'low_channels'):
            low_channels = int(self.backbone.low_channels)
        else:
            backbone_channels = list(cfg.backbone.get(
                'in_channels', [64, 128, 256, 512]))
            low_channels = (int(backbone_channels[0]) *
                            int(self.backbone.model.expansion))
        self.decoder = UAVBinaryMaskDecoder(
            channels, low_channels, self.lanes,
            int(g.get('detail_channels', 128)),
            float(g.get('guide_sigma_pixels', 8.0)), cfg.img_width,
            int(g.get('lane_chunk_size', 4)))

    def forward(self, image):
        feature, low = self.backbone(image, return_low_level=True)
        queries, coarse_centers = self.hypotheses(feature)
        fragments = self.sampler(feature, coarse_centers)
        batch, strips, lanes, channels = fragments.shape
        y = (torch.arange(strips, device=feature.device,
                          dtype=feature.dtype) + 0.5) / strips * 2 - 1
        coords = torch.stack((
            coarse_centers,
            y.view(1, strips, 1).expand_as(coarse_centers)), dim=-1)
        fragments = (fragments + queries[:, None] +
                     self.strip_embedding[None, :, None] +
                     self.geometry_projection(coords))
        sequence = fragments.permute(0, 2, 1, 3).reshape(
            batch * lanes, strips, channels)
        sequence_coords = coords.permute(0, 2, 1, 3).reshape(
            batch * lanes, strips, 2)
        for block in self.blocks:
            sequence = block(sequence, sequence_coords)
        fragments = self.fragment_norm(sequence).reshape(
            batch, lanes, strips, channels).permute(0, 2, 1, 3)
        centers = (coarse_centers + self.max_center_shift *
                   self.center_refinement(fragments).squeeze(-1).tanh()).clamp(-1, 1)
        presence_logits = self.presence_head(fragments).squeeze(-1)
        seg, guides, mask_logits = self.decoder(
            feature, low, queries, fragments, centers, presence_logits,
            image.shape[-2:])
        binary_margin = seg[:, 1:2] - seg[:, :1]
        return {
            'seg': seg,
            'binary_seg_logits': binary_margin,
            'binary_seg': binary_margin.sigmoid(),
            'lane_query': queries,
            'fragment_coarse_centers': coarse_centers,
            'fragment_centers': centers,
            'fragment_presence_logits': presence_logits,
            'fragment_mask_logits': mask_logits,
            'lane_guide': guides,
        }


@NET.register_module
class GFCT(nn.Module):
    """Shared entry point; UAVLane uses the binary output head."""

    def __init__(self, cfg):
        super().__init__()
        self.impl = (_GFCTBinary(cfg) if cfg.dataset.train.type == 'UAVLane'
                     else _GFCTMultiClass(cfg))

    def forward(self, image):
        return self.impl(image)
