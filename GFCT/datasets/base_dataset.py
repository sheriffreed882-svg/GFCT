import os.path as osp
import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
import torchvision
import utils.transforms as tf
from .registry import DATASETS


@DATASETS.register_module
class BaseDataset(Dataset):
    def __init__(self, img_path, data_list, list_path='list', cfg=None):
        self.cfg = cfg
        self.img_path = img_path
        self.list_path = osp.join(img_path, list_path)
        self.data_list = data_list
        self.is_training = ('train' in data_list)
        self.normalize = tf.GroupNormalize(
            mean=(self.cfg.img_norm['mean'], (0, )),
            std=(self.cfg.img_norm['std'], (1, )),
            bgr_to_rgb=bool(self.cfg.img_norm.get('bgr_to_rgb', False)))

        self.img_name_list = []
        self.full_img_path_list = []
        self.label_list = []
        self.exist_list = []

        self.transform = self.transform_train() if self.is_training else self.transform_val()

        self.init()

    def transform_train(self):
        raise NotImplementedError()

    def transform_val(self):
        val_transform = torchvision.transforms.Compose([
            tf.SampleResize((self.cfg.img_width, self.cfg.img_height)),
        ])
        return val_transform

    def apply_train_transform(self, img, label, exist):
        """Apply the default paired image/label training transform.

        Datasets with additional geometry-dependent targets can override this
        hook and transform all targets atomically.
        """
        if self.transform:
            img, label = self.transform((img, label))
        return img, label, exist

    def view(self, img, coords, file_path=None):
        for coord in coords:
            for x, y in coord:
                if x <= 0 or y <= 0:
                    continue
                x, y = int(x), int(y)
                cv2.circle(img, (x, y), 4, (255, 0, 0), 2)

        if file_path is not None:
            if not os.path.exists(osp.dirname(file_path)):
                os.makedirs(osp.dirname(file_path))
            cv2.imwrite(file_path, img)


    def init(self):
        raise NotImplementedError()


    def __len__(self):
        return len(self.full_img_path_list)

    def __getitem__(self, idx):
        img = cv2.imread(self.full_img_path_list[idx]).astype(np.float32)
        img = img[self.cfg.cut_height:, :, :]

        if self.is_training:
            label = cv2.imread(self.label_list[idx], cv2.IMREAD_UNCHANGED)
            if len(label.shape) > 2:
                label = label[:, :, 0]
            label = label.squeeze()
            label = label[self.cfg.cut_height:, :]
            exist = self.exist_list[idx]
            img, label, exist = self.apply_train_transform(img, label, exist)
            clean_img = img.copy()
            occ_mask = np.zeros(img.shape[:2], dtype=np.uint8)
            occlusion_cfg = getattr(self.cfg, 'occlusion_aug', None)
            if occlusion_cfg is not None and occlusion_cfg.get('enabled', False):
                augmenter = tf.RoadOcclusion(
                    probability=occlusion_cfg.get('probability', 0.5),
                    width_range=tuple(occlusion_cfg.get('width_range', (48, 192))),
                    height_range=tuple(occlusion_cfg.get('height_range', (24, 96))),
                    lower_start=occlusion_cfg.get('lower_start', 0.3),
                    noise_std=occlusion_cfg.get('noise_std', 5.0))
                img, occ_mask = augmenter(img)
            img, label = self.normalize((img, label))
            label = torch.from_numpy(label).contiguous().long()
        else:
            img, = self.transform((img,))
            img, = self.normalize((img,))

        img = torch.from_numpy(img).permute(2, 0, 1).contiguous().float()
        meta = {'full_img_path': self.full_img_path_list[idx],
                'img_name': self.img_name_list[idx]}

        data = {'img': img, 'meta': meta}
        if self.is_training:
            data.update({'label': label, 'exist': exist})
            consistency_cfg = getattr(self.cfg, 'consistency', None)
            if consistency_cfg is not None and consistency_cfg.get('enabled', False):
                clean_img, = self.normalize((clean_img,))
                data['img_clean'] = torch.from_numpy(clean_img).permute(
                    2, 0, 1).contiguous().float()
                data['occ_mask'] = torch.from_numpy(occ_mask).contiguous().float()
        return data
