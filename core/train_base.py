# -*- coding: utf-8 -*-
# @Author: XP

import logging
import os
import torch
import utils.data_loaders
import utils.helpers
from datetime import datetime
from tqdm import tqdm
from time import time
import shutil
from torch.utils.tensorboard import SummaryWriter
from core.test_base import test_net
from utils.average_meter import AverageMeter
from torch.optim.lr_scheduler import StepLR
from utils.schedular import GradualWarmupScheduler
from utils.loss_utils import *
from models.model_base import HyS3 as Model


def train_net(cfg):
    # Enable the inbuilt cudnn auto-tuner to find the best algorithm to use
    torch.backends.cudnn.benchmark = True

    train_dataset_loader = utils.data_loaders.DATASET_LOADER_MAPPING[cfg.DATASET.TRAIN_DATASET](cfg)
    test_dataset_loader = utils.data_loaders.DATASET_LOADER_MAPPING[cfg.DATASET.TEST_DATASET](cfg)
    if cfg.DATASET.TRAIN_DATASET == 'ModelNetTop':
        collate_fn_test = collate_fn = utils.data_loaders.collate_fn_mn40
        ncat = 40
    elif cfg.DATASET.TEST_DATASET == 'ModelNetSE':
        collate_fn_test = collate_fn = utils.data_loaders.collate_fn_mn40
        ncat = 40
    elif cfg.DATASET.TRAIN_DATASET == 'ScanObjectNNTop':
        collate_fn_test = collate_fn = utils.data_loaders.collate_fn_sonn
        ncat = 15
    elif cfg.DATASET.TRAIN_DATASET == 'ScanNet':
        collate_fn_test = collate_fn = None
    else:
        raise(NotImplementedError)

    train_data_loader = torch.utils.data.DataLoader(dataset=train_dataset_loader.get_subset('train'),
                                                    batch_size=cfg.TRAIN.BATCH_SIZE,
                                                    num_workers=cfg.CONST.NUM_WORKERS,
                                                    collate_fn=collate_fn, #2: MN40,3:SCAN
                                                    pin_memory=True,
                                                    shuffle=True,
                                                    drop_last=False)
    val_data_loader = torch.utils.data.DataLoader(dataset=test_dataset_loader.get_subset('test'),
                                                  batch_size=cfg.TRAIN.BATCH_SIZE,
                                                  num_workers=cfg.CONST.NUM_WORKERS,
                                                  collate_fn=collate_fn_test,
                                                  pin_memory=True,
                                                  shuffle=False,
                                                  drop_last=False)

    # Set up folders for logs and checkpoints
    start_time = datetime.now().isoformat()
    output_dir = os.path.join(cfg.DIR.OUT_PATH, start_time)
    os.makedirs(output_dir, exist_ok=True)
    source_folder, backup_folder = './models/', os.path.join(output_dir, 'backup')
    # os.makedirs(backup_folder, exist_ok=True)
    shutil.copytree(source_folder, backup_folder)
    shutil.copy('./utils/loss_utils.py', backup_folder)
    shutil.copy('./utils/data_loaders.py', backup_folder)
    shutil.copy('./config_z6.py', backup_folder)
    shutil.copy('./core/train9h4.py', backup_folder)
    shutil.copy('./core/test9h4.py', backup_folder)
    # Create tensorboard writers
    train_writer = SummaryWriter(os.path.join(output_dir, 'train'))
    val_writer = SummaryWriter(os.path.join(output_dir, 'test'))

    model = Model(dim_feat=512, num_downs=[cfg.DATASET.N_POINTS//8, cfg.DATASET.N_POINTS//32, 1], up_factors=[2, 4]) #default:4,16
    if torch.cuda.is_available():
        model = torch.nn.DataParallel(model).cuda()

    # Create the optimizers
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                                       lr=cfg.TRAIN.LEARNING_RATE,
                                       weight_decay=cfg.TRAIN.WEIGHT_DECAY,
                                       betas=cfg.TRAIN.BETAS)

    # lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scheduler_steplr = StepLR(optimizer, step_size=cfg.TRAIN.LR_DECAY_STEP, gamma=cfg.TRAIN.GAMMA)
    lr_scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=cfg.TRAIN.WARMUP_STEPS,
                                          after_scheduler=scheduler_steplr)

    init_epoch = 0
    best_metrics = float('inf')
    steps = 0

    if 'WEIGHTS' in cfg.CONST:
        logging.info('Recovering from %s ...' % (cfg.CONST.WEIGHTS))
        checkpoint = torch.load(cfg.CONST.WEIGHTS)
        best_metrics = checkpoint['best_metrics']
        model.load_state_dict(checkpoint['model'])
        scheduler_steplr.load_state_dict(checkpoint['scheduler']),
        optimizer.load_state_dict(checkpoint['optimizer']),
        init_epoch = checkpoint['epoch_index']
        logging.info('Recover complete. Current epoch = #%d; best metrics = %s.' % (init_epoch, best_metrics))

    # Training/Testing the network
    for epoch_idx in range(init_epoch + 1, cfg.TRAIN.N_EPOCHS + 1):
        epoch_start_time = time()

        batch_time = AverageMeter()
        data_time = AverageMeter()
        train_losses = AverageMeter(['cd0', 'cd1', 'cd2', 'cd3', 'fix'])

        model.train()

        batch_end_time = time()
        n_batches = len(train_data_loader)
        with tqdm(train_data_loader) as t:
            for batch_idx, boundle in enumerate(t):
                if len(boundle) == 4:
                    taxonomy_ids, model_ids, data, label = boundle
                else: taxonomy_ids, model_ids, data = boundle
                data_time.update(time() - batch_end_time)
                for k, v in data.items():
                    data[k] = utils.helpers.var_or_cuda(v)
                gt = data['gtcloud']

                pcds_pred, deltas = model(gt)

                loss_total, losses = get_loss_base(pcds_pred, gt, deltas, sqrt=False)

                optimizer.zero_grad()
                loss_total.backward()
                optimizer.step()

                cd0 = losses[0].item() * 1e3
                cd1 = losses[1].item() * 1e3
                cd2 = losses[2].item() * 1e3
                cd3 = losses[3].item() * 1e3
                fix = losses[4].item() * 1e3
                train_losses.update([cd0, cd1, cd2, cd3, fix])
                batch_time.update(time() - batch_end_time)
                batch_end_time = time()
                t.set_description('[Epoch %d/%d][Batch %d/%d]' % (epoch_idx, cfg.TRAIN.N_EPOCHS, batch_idx + 1, n_batches))
                t.set_postfix(loss='%s' % ['%.4f' % l for l in train_losses.val()])

                if steps <= cfg.TRAIN.WARMUP_STEPS:
                    lr_scheduler.step()
                    steps += 1

        lr_scheduler.step()
        print('epoch: ', epoch_idx, 'optimizer: ', optimizer.param_groups[0]['lr'])
        epoch_end_time = time()
        train_writer.add_scalar('Loss/Epoch/cd0', train_losses.avg(0), epoch_idx)
        train_writer.add_scalar('Loss/Epoch/cd1', train_losses.avg(1), epoch_idx)
        train_writer.add_scalar('Loss/Epoch/cd2', train_losses.avg(2), epoch_idx)
        train_writer.add_scalar('Loss/Epoch/cd3', train_losses.avg(3), epoch_idx)
        train_writer.add_scalar('Loss/Epoch/fix', train_losses.avg(4), epoch_idx)
        # train_writer.add_scalar('Loss/Epoch/fix', train_losses[], epoch_idx)
        # logging.info(
        #     '[Epoch %d/%d] EpochTime = %.3f (s) Losses = %s' %
        #     (epoch_idx, cfg.TRAIN.N_EPOCHS, epoch_end_time - epoch_start_time, ['%.4f' % l for l in [avg_cdc, avg_cd1, avg_cd2, avg_cd3, avg_fix]]))

        # Validate the current model
        cd_eval = test_net(cfg, epoch_idx, val_data_loader, val_writer, model, show=True, save_path=output_dir)
                       
        # Save checkpoints
        if epoch_idx % cfg.TRAIN.SAVE_FREQ == 0:
            output_path = os.path.join(output_dir, 'ckpt-epoch-%03d.pth' % epoch_idx)
            torch.save({
                'epoch_index': epoch_idx,
                'best_metrics': best_metrics,
                'scheduler': lr_scheduler.state_dict(),
                'optimizer': optimizer.state_dict(),
                'model': model.state_dict()
            }, output_path)
            logging.info('Saved checkpoint to %s ...' % output_path)
        if cd_eval < best_metrics:
            best_metrics = cd_eval
            output_path = os.path.join(output_dir, 'ckpt-best.pth')
            if epoch_idx > 50:
                torch.save({
                    'epoch_index': epoch_idx,
                    'best_metrics': best_metrics,
                    'scheduler': lr_scheduler.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model': model.state_dict()
                }, output_path)
                logging.info('Saved checkpoint to %s ...' % output_path)
        logging.info('%s Test CD: %f, Best CD: %f'% (start_time, cd_eval, best_metrics))

    train_writer.close()
    val_writer.close()
