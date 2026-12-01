import torch


_optimizer_factory = {
    'adam': torch.optim.Adam,
    'adamw': torch.optim.AdamW,
    'sgd': torch.optim.SGD
}


def _matches_parameter_prefix(name, prefixes):
    """Match a parameter path, ignoring DataParallel's ``module.`` prefix."""
    if name.startswith('module.'):
        name = name[len('module.'):]
    return any(name == prefix or name.startswith(prefix + '.')
               for prefix in prefixes)


def build_optimizer(cfg, net):
    params = []
    lr = cfg.optimizer.lr
    weight_decay = cfg.optimizer.weight_decay
    optimizer_type = cfg.optimizer.type.lower()
    backbone_lr_mult = cfg.optimizer.get('backbone_lr_mult', 1.0)
    backbone_lr_prefixes = cfg.optimizer.get('backbone_lr_prefixes', None)
    if isinstance(backbone_lr_prefixes, str):
        backbone_lr_prefixes = [backbone_lr_prefixes]
    no_decay_keywords = tuple(
        keyword.lower()
        for keyword in cfg.optimizer.get('no_decay_keywords', []))

    for name, value in net.named_parameters():
        if not value.requires_grad:
            continue
        if backbone_lr_prefixes is None:
            # Preserve the historical behavior for configurations that have
            # not opted into precise pretrained-backbone matching.
            use_backbone_lr = 'backbone' in name
        else:
            use_backbone_lr = _matches_parameter_prefix(
                name, backbone_lr_prefixes)
        parameter_lr = lr * backbone_lr_mult if use_backbone_lr else lr
        lower_name = name.lower()
        parameter_weight_decay = weight_decay
        if any(keyword in lower_name for keyword in no_decay_keywords):
            parameter_weight_decay = 0.0
        params.append({
            'params': [value],
            'lr': parameter_lr,
            'weight_decay': parameter_weight_decay,
        })

    if 'adam' in optimizer_type:
        optimizer_kwargs = {}
        if 'betas' in cfg.optimizer:
            optimizer_kwargs['betas'] = tuple(cfg.optimizer.betas)
        optimizer = _optimizer_factory[optimizer_type](
            params, lr=lr, weight_decay=weight_decay, **optimizer_kwargs)
    else:
        optimizer = _optimizer_factory[optimizer_type](
            params, lr=lr, weight_decay=weight_decay,
            momentum=cfg.optimizer.momentum)

    return optimizer
