from utils import Registry, build_from_cfg

import torch
import random
import numpy as np
from functools import partial

DATASETS = Registry('datasets')


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _initialize_loader_worker(worker_id, seed_workers, opencv_threads):
    # Top-level callable: compatible with multiprocessing_context='spawn'.
    import cv2
    cv2.setNumThreads(opencv_threads)
    cv2.ocl.setUseOpenCL(False)
    if seed_workers:
        _seed_worker(worker_id)

def build(cfg, registry, default_args=None):
    if isinstance(cfg, list):
        modules = [
            build_from_cfg(cfg_, registry, default_args) for cfg_ in cfg
        ]
        return nn.Sequential(*modules)
    else:
        return build_from_cfg(cfg, registry, default_args)


def build_dataset(split_cfg, cfg):
    args = split_cfg.copy()
    args.pop('type')
    args = args.to_dict()
    args['cfg'] = cfg
    return build(split_cfg, DATASETS, default_args=args)

def build_dataloader(split_cfg, cfg, is_train=True):
    if is_train:
        shuffle = True
    else:
        shuffle = False

    dataset = build_dataset(split_cfg, cfg)

    generator = None
    seed = getattr(cfg, 'seed', None)
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    options = getattr(cfg, 'loader', {})
    kwargs = {}
    initializer = _seed_worker if seed is not None else None
    if options:
        import cv2
        threads = int(options.get('opencv_threads', 1))
        cv2.setNumThreads(threads)
        cv2.ocl.setUseOpenCL(False)
        initializer = partial(_initialize_loader_worker,
                              seed_workers=seed is not None, opencv_threads=threads)
        if cfg.workers > 0:
            kwargs.update(
                multiprocessing_context=options.get('multiprocessing_context', 'spawn'),
                prefetch_factor=int(options.get('prefetch_factor', 1)),
                persistent_workers=bool(options.get('persistent_workers', True)),
                timeout=float(options.get('timeout', 120)))
    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size = cfg.batch_size, shuffle = shuffle,
        num_workers = cfg.workers, pin_memory = False, drop_last = False,
        worker_init_fn=initializer,
        generator=generator, **kwargs)

    return data_loader
