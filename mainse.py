import argparse
import logging
import os
import numpy as np
import sys
from config import cfg
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = cfg.CONST.DEVICE
import torch
from core.trainse import train_net
from core.testse import test_net


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_args_from_command_line():
    parser = argparse.ArgumentParser(description='The argument parser of SnowflakeNet')
    parser.add_argument('--test', dest='test', help='Test neural networks', action='store_true')
    parser.add_argument('--sceneid', default='scene_0000_00', help='scene index')
    parser.add_argument('--scene', default='scannet', help='which large scene dataset')
    args = parser.parse_args()

    return args


def main():
    # Get args from command line
    args = get_args_from_command_line()
    print('cuda available ', torch.cuda.is_available())
    if cfg.DATASET.TEST_DATASET == 'Scene':
        cfg.DATASETS.SCENE.WHICH = args.scene
        cfg.DATASETS.SCENE.TARGET = args.sceneid
        cfg.DATASETS.SCENE.POINTS_PATH = './datasets/%s/processed/%s.h5' % (args.scene, args.sceneid)
        print('Processing scene ', cfg.DATASETS.SCENE)

    if not args.test:
        train_net(cfg)
    else:
        if cfg.CONST.WEIGHTS is None:
            raise Exception('Please specify the path to checkpoint in the configuration file!')

        if args.test:
            test_net(cfg)


if __name__ == '__main__':
    # Check python version
    seed = 1
    set_seed(seed)
    logging.basicConfig(format='[%(levelname)s] %(asctime)s %(message)s', level=logging.DEBUG)
    main()
