import json
import logging
import numpy as np
import random
import torch.utils.data.dataset
import open3d as o3d
import utils.data_transforms
from utils.pointnet_util import pc_normalize
from enum import Enum, unique
from tqdm import tqdm
from utils.io import IO
import h5py


label_mapping_mn40 = {
    'airplane' : 0,
    'bathtub' : 1,
    'bed' : 2,
    'bench' : 3,
    'bookshelf' : 4,
    'bottle' : 5,
    'bowl' : 6,
    'car' : 7,
    'chair' : 8,
    'cone' : 9,
    'cup' : 10,
    'curtain' : 11,
    'desk' : 12,
    'door' : 13,
    'dresser' : 14,
    'flower_pot' : 15,
    'glass_box' : 16,
    'guitar' : 17,
    'keyboard' : 18,
    'lamp' : 19,
    'laptop' : 20,
    'mantel' : 21,
    'monitor' : 22,
    'night_stand' : 23,
    'person' : 24,
    'piano' : 25,
    'plant' : 26,
    'radio' : 27,
    'range_hood' : 28,
    'sink' : 29,
    'sofa' : 30,
    'stairs' : 31,
    'stool' : 32,
    'table' : 33,
    'tent' : 34,
    'toilet' : 35,
    'tv_stand' : 36,
    'vase' : 37,
    'wardrobe' : 38,
    'xbox' : 39,
}
label_mapping_sonn = {
    '00': 0,
    '01': 1,
    '02': 2,
    '03': 3,
    '04': 4,
    '05': 5,
    '06': 6,
    '07': 7,
    '08': 8,
    '09': 9,
    '10': 10,
    '11': 11,
    '12': 12,
    '13': 13,
    '14': 14,
}

def collate_fn_mn40(batch): # allocate batch size of data, and output one more dimension: labels
    taxonomy_ids = [] # will be size of B
    model_ids = []
    data = {}
    labels = [] # will be size of B

    for sample in batch:
        taxonomy_ids.append(sample[0])
        model_ids.append(sample[1])
        labels.append(label_mapping_mn40[sample[0]])
        _data = sample[2]
        for k, v in _data.items():
            if k not in data:
                data[k] = []
            data[k].append(v)

    for k, v in data.items(): #k: partial_cloud or gtcloud
        data[k] = torch.stack(v, 0) #B, 2048 or 16384, 3
        # data[k] = np.stack(v, 0) #B, 2048 or 16384, 3

    return taxonomy_ids, model_ids, data, labels


def collate_fn_sonn(batch): # allocate batch size of data, and output one more dimension: labels
    taxonomy_ids = [] # will be size of B
    model_ids = []
    data = {}
    labels = [] # will be size of B

    for sample in batch:
        taxonomy_ids.append(sample[0])
        model_ids.append(sample[1])
        labels.append(label_mapping_sonn[sample[0]])
        _data = sample[2]
        for k, v in _data.items():
            if k not in data:
                data[k] = []
            data[k].append(v)

    for k, v in data.items(): #k: partial_cloud or gtcloud
        data[k] = torch.stack(v, 0) #B, 2048 or 16384, 3

    return taxonomy_ids, model_ids, data, labels

class Dataset(torch.utils.data.dataset.Dataset):
    def __init__(self, options, file_list, transforms=None):
        self.options = options
        self.file_list = file_list
        self.transforms = transforms
        self.cache = dict()

    def __len__(self):
        return len(self.file_list)


    def __getitem__(self, idx):
        sample = self.file_list[idx]
        data = {}
        rand_idx = -1
        if 'n_renderings' in self.options:
            rand_idx = random.randint(0, self.options['n_renderings'] - 1) if self.options['shuffle'] else 0

        for ri in self.options['required_items']:
            file_path = sample['%s_path' % ri]
            if type(file_path) == list:
                file_path = file_path[rand_idx]
            data[ri] = IO.get(file_path).astype(np.float32)

        if self.transforms is not None:
            data = self.transforms(data)

        return sample['taxonomy_id'], sample['taxonomy_id'], data


class ModelNet40TopDataLoader(object):
    def __init__(self, cfg):
        self.cfg = cfg
        with open(cfg.DATASETS.MODELNET.CATEGORY_FILE_PATH) as f:
            self.dataset_categories = np.loadtxt(f, dtype=str)

    def get_subset(self, subset):
        file_list = self._get_file_list(self.cfg, subset)
        transforms = self._get_transforms(self.cfg, subset)
        return Dataset({
            'required_items': ['gtcloud'],
            'shuffle': subset == subset
        }, file_list, transforms)

    def _get_transforms(self, cfg, subset):
        if subset == 'train':
            return utils.data_transforms.Compose([
                {
                'callback': 'UpSamplePoints',
                'parameters': {
                    'n_points': cfg.DATASET.N_POINTS},
                'objects': ['gtcloud']},
                {
                'callback': 'Normalize',
                'objects': ['gtcloud']},
                {
                'callback': 'RandomMirrorPoints',
                'objects': ['gtcloud']},
                {
                'callback': 'RandomRotatePoints',
                'objects': ['gtcloud']},
                {
                'callback': 'ScalePoints',
                'parameters': {
                    'scale': None},
                'objects': ['gtcloud']},
                {
                'callback': 'ToTensor',
                'objects': ['gtcloud']}
                ])
        else:
            return utils.data_transforms.Compose([
                {
                'callback': 'UpSamplePoints',
                'parameters': {
                    'n_points': cfg.DATASET.N_POINTS},
                'objects': ['gtcloud']},
                {
                'callback': 'Normalize',
                'objects': ['gtcloud']},
                # {
                # 'callback': 'RandomRotatePoints',
                # 'objects': ['gtcloud']},
                {
                'callback': 'ToTensor',
                'objects': ['gtcloud']}
                ])

    def _get_file_list(self, cfg, subset):
        """Prepare file list for the dataset"""
        file_list = []

        for taxonomy_id in self.dataset_categories:
            # logging.info('Collecting files of Taxonomy [Name=%s]' % taxonomy_id)
            samples = np.loadtxt(cfg.DATASETS.MODELNET.SPLIT_PATH  % subset, dtype=str)

            for s in tqdm(samples, leave=False):
                category_name = s.split('_')[0]
                if category_name in taxonomy_id:
                    if cfg.TRAIN.UNIFORM:
                        gt_path = cfg.DATASETS.MODELNET.GT_POINTS_PATH % ('uniform', subset, taxonomy_id, s)
                    else:
                        gt_path = cfg.DATASETS.MODELNET.GT_POINTS_PATH % ('random', subset, taxonomy_id, s)
                    file_list.append({'taxonomy_id': taxonomy_id,
                                      'sample_id': s,
                                      'gtcloud_path': gt_path})

        logging.info('Complete collecting files of the dataset. Total files: %d' % len(file_list))
        return file_list


class DatasetSE(torch.utils.data.dataset.Dataset):
    def __init__(self, data_list, transforms=None, if_name=True):
        self.coord = data_list[0]
        self.label = data_list[1]
        self.name = data_list[2]
        self.if_name = if_name
        print('Data:', self.coord.shape, self.label.shape)
        self.transforms = transforms
        self.cache = dict()

    def __len__(self):
        return len(self.name)

    def __getitem__(self, idx):
        coord = self.coord[idx]
        label = np.array(self.label[idx])
        name = self.name[idx]
        if self.if_name:
            info = name.split('_')
            if len(info) == 2:
                category_name = info[0]
            else:
                category_name = '_'.join(info[:-1])
        else: category_name = name
        # print(category_name)
        data = {}
        data['gtcloud'] = coord

        if self.transforms is not None:
            data = self.transforms(data)

        return category_name, name, data, label


class ModelNet40SEDataLoader(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg

    def load_data(self, h5_name):
        f = h5py.File(h5_name,'r')
        print(f.keys())
        coord = f['data'][:].astype('float32')
        label = f['label'][:].astype('int64')
        self.if_name = False
        if len(f.keys()) > 2:
            name = f['name'][:].astype('str')
            self.if_name = True
        else:
            name = label
        print(coord.max(), coord.min()) # -1.001~1.001
        f.close()
        self.name = name
        return coord[:, :, :3], label, name

    def __len__(self):
        return len(self.name)

    def get_subset(self, subset):
        data_list = self.load_data(self.cfg.DATASETS.MODELNETSE.POINTS_PATH % subset)
        transforms = self._get_transforms(self.cfg, subset)
        return DatasetSE(data_list, transforms, self.if_name)

    def _get_transforms(self, cfg, subset):
        if subset == 'train':
            return utils.data_transforms.Compose([
                {
                'callback': 'Normalize',
                'objects': ['gtcloud']},
                {
                'callback': 'RandomMirrorPoints',
                'objects': ['gtcloud']},
                {
                'callback': 'RandomRotatePoints',
                'objects': ['gtcloud']},
                {
                'callback': 'ScalePoints',
                'parameters': {
                    'scale': None},
                'objects': ['gtcloud']},
                {
                'callback': 'ToTensor',
                'objects': ['gtcloud']}
                ])
        else:
            return utils.data_transforms.Compose([
                {
                'callback': 'Normalize',
                'objects': ['gtcloud']},
                {
                'callback': 'ToTensor',
                'objects': ['gtcloud']}
                ])

class ScanObjectNNTopDataLoader(object):
    def __init__(self, cfg):
        self.cfg = cfg
        with open(cfg.DATASETS.SCANOBNN.CATEGORY_FILE_PATH) as f:
            self.dataset_categories = np.loadtxt(f, dtype=str)

    def get_subset(self, subset):
        file_list = self._get_file_list(self.cfg, subset)
        transforms = self._get_transforms(self.cfg, subset)
        return Dataset({
            'required_items': ['gtcloud'],
            'shuffle': subset == subset
        }, file_list, transforms)

    def _get_transforms(self, cfg, subset):
        if subset == 'train':
            return utils.data_transforms.Compose([
                {
                'callback': 'Normalize',
                'objects': ['gtcloud']},
                {
                'callback': 'RandomMirrorPoints',
                'objects': ['gtcloud']},
                {
                'callback': 'RandomRotatePoints',
                'objects': ['gtcloud']},
                {
                'callback': 'ScalePoints',
                'parameters': {
                    'scale': None},
                'objects': ['gtcloud']},
                {
                'callback': 'ToTensor',
                'objects': ['gtcloud']}
                ])
        else:
            return utils.data_transforms.Compose([
                {
                'callback': 'Normalize',
                'objects': ['gtcloud']},
                {
                'callback': 'ToTensor',
                'objects': ['gtcloud']}
                ])

    def _get_file_list(self, cfg, subset):
        """Prepare file list for the dataset"""
        file_list = []

        for taxonomy_id in self.dataset_categories:
            # logging.info('Collecting files of Taxonomy [Name=%s]' % taxonomy_id)
            samples = np.loadtxt(cfg.DATASETS.SCANOBNN.SPLIT_PATH % subset, dtype=str)

            for s in tqdm(samples, leave=False):
                category_name = s.split('_')[0]
                if category_name in taxonomy_id:
                    gt_path = cfg.DATASETS.SCANOBNN.GT_POINTS_PATH % (subset, taxonomy_id, s)
                    file_list.append({'taxonomy_id': taxonomy_id,
                                      'sample_id': s,
                                      'gtcloud_path': gt_path})

        logging.info('Complete collecting files of the dataset. Total files: %d' % len(file_list))
        return file_list


class DatasetScanNet(torch.utils.data.dataset.Dataset):
    def __init__(self, data_list, transforms=None, if_name=True):
        self.coord = data_list[0]
        self.label = data_list[1]
        self.name = data_list[2]
        self.if_name = if_name
        print('Data:', self.coord.shape, self.label.shape)
        self.transforms = transforms
        self.cache = dict()

    def __len__(self):
        return len(self.name)

    def __getitem__(self, idx):
        coord = self.coord[idx]
        label = self.label[idx]
        name = self.name[idx]
        if self.if_name:
            info = name.split('_')
            if len(info) == 2:
                category_name = info[0]
            else:
                category_name = '_'.join(info[:-1])
        else: category_name = name
        data = {}
        data['gtcloud'] = coord
        data['label'] = label

        if self.transforms is not None:
            data = self.transforms(data)

        return category_name, name, data


class SceneDataLoader(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg

    def load_data(self, h5_name):
        f = h5py.File(h5_name,'r')
        print(f.keys())
        coord = f['data'][:].astype('float32')
        label = f['label'][:].astype('float32')
        self.if_name = False
        if len(f.keys()) > 2:
            name = f['name'][:].astype('str')
            self.if_name = True
        else:
            name = label
        print(coord.max(), coord.min()) # -1.001~1.001
        f.close()
        self.name = name
        return coord[:, :, :3], label, name

    def __len__(self):
        return len(self.name)

    def get_subset(self, subset):
        data_list = self.load_data(self.cfg.DATASETS.SCENE.POINTS_PATH)
        transforms = self._get_transforms(self.cfg, subset)
        return DatasetScanNet(data_list, transforms, self.if_name)

    def _get_transforms(self, cfg, subset):
        if subset == 'train':
            return utils.data_transforms.Compose([
                {
                'callback': 'Normalize',
                'objects': ['gtcloud']},
                {
                'callback': 'RandomMirrorPoints',
                'objects': ['gtcloud']},
                {
                'callback': 'RandomRotatePoints',
                'objects': ['gtcloud']},
                {
                'callback': 'ScalePoints',
                'parameters': {
                    'scale': None},
                'objects': ['gtcloud']},
                {
                'callback': 'ToTensor',
                'objects': ['gtcloud']}
                ])
        else:
            return utils.data_transforms.Compose([
                {
                'callback': 'ToTensor',
                'objects': ['gtcloud']}
                ])


"""Mapper"""
DATASET_LOADER_MAPPING = {
    'ModelNetTop': ModelNet40TopDataLoader,
    'ModelNetSE': ModelNet40SEDataLoader,
    'ScanObjectNNTop': ScanObjectNNTopDataLoader, 
    'Scene': SceneDataLoader,
}

