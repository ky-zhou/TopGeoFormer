import logging
import torch
import utils.data_loaders
import utils.helpers
from time import time
from tqdm import tqdm
from utils.average_meter import AverageMeter
from utils.metrics import Metrics
from utils.loss_utils import *
from models.model import TopGeoFormer as Model
from models.utils import normalize_point_cloud
from core.visualize import *


def test_net(cfg, epoch_idx=-1, test_data_loader=None, test_writer=None, model=None, show=False, save_path='./outdata/'):
    # Enable the inbuilt cudnn auto-tuner to find the best algorithm to use
    torch.backends.cudnn.benchmark = True
    if cfg.DATASET.TEST_DATASET == 'ModelNetTop':
        collate_fn_test = collate_fn = utils.data_loaders.collate_fn_mn40
        ncat = 40
    elif cfg.DATASET.TEST_DATASET == 'ModelNetSE':
        collate_fn_test = collate_fn = utils.data_loaders.collate_fn_mn40
        ncat = 40
    elif cfg.DATASET.TEST_DATASET == 'Scene':
        collate_fn_test = collate_fn = None
        ncat = 40
    elif cfg.DATASET.TEST_DATASET == 'ScanObjectNNTop':
        collate_fn_test = collate_fn = utils.data_loaders.collate_fn_sonn
        ncat = 15
    else:
        raise(NotImplementedError)

    if test_data_loader is None:
        import os
        import numpy as np
        import h5py
        # Set up data loader
        dataset_loader = utils.data_loaders.DATASET_LOADER_MAPPING[cfg.DATASET.TEST_DATASET](cfg)
        test_data_loader = torch.utils.data.DataLoader(dataset=dataset_loader.get_subset('test'),
                                                    batch_size=cfg.TRAIN.BATCH_SIZE,
                                                    num_workers=cfg.CONST.NUM_WORKERS,
                                                    collate_fn=collate_fn_test,
                                                    pin_memory=True,
                                                    shuffle=False,
                                                    drop_last=False)

    # Setup networks and initialize networks
    if model is None:
        test_start_time = time()
        model = Model(dim_feat=512, num_downs=[cfg.DATASET.N_POINTS//4, cfg.DATASET.N_POINTS//16, 1], up_factors=[2,2])
        if torch.cuda.is_available():
            model = torch.nn.DataParallel(model).cuda()

        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        Encode_params = sum(p.numel() for name, p in model.named_parameters() if 'mlp' in name)
        print(f'Number of parameters: {total_params, Encode_params}')
        logging.info('Recovering from %s ...' % (cfg.CONST.WEIGHTS))
        checkpoint = torch.load(cfg.CONST.WEIGHTS)
        model.load_state_dict(checkpoint['model'])
        print('Best CD', checkpoint['best_metrics'])
        from pytorch3d.loss import chamfer_distance
        from EMD3D.emd_module import emdModule
        from fvcore.nn import FlopCountAnalysis
        emd_loss = emdModule()
    # Switch models to evaluation mode
    model.eval()

    n_samples = len(test_data_loader)
    test_losses = AverageMeter(['cd0', 'cd1', 'cd2', 'cd3', 'fix'])
    test_metrics = AverageMeter(Metrics.names())
    category_metrics = dict()
    total_cd_p3 = 0
    pred_batches, gt_labels, gts, sampled = [], [], [], []
    room_preds, room_gt, room_label = [[], [], []], [], []
    iou_value = []
    loss_time, item_idx = 0, 0
    total_cd_eval, total_hd_eval, total_emd_eval = 0, 0, 0

    # Testing loop
    with tqdm(test_data_loader) as t:
        for model_idx, boundle in enumerate(t):
            if len(boundle) == 4:
                taxonomy_ids, model_ids, data, label = boundle
            elif len(boundle) == 3: taxonomy_ids, model_ids, data = boundle
            else: data = boundle

            with torch.no_grad():
                for k, v in data.items():
                    data[k] = utils.helpers.var_or_cuda(v)
                gt = data['gtcloud']
                if len(boundle) == 2: gt, gt = data['input'], data['gtcloud']
                elif len(boundle) == 1: gt = data['gtcloud']
                if cfg.DATASET.TEST_DATASET == 'Scene':
                    gt_norm, centroid, furthest_distance = normalize_point_cloud(gt)
                    pcds_pred, deltas, Ks = model(gt_norm, phase='test')
                    for r in range(3):
                        pcds_pred[r] = centroid + pcds_pred[r] * furthest_distance
                else: pcds_pred, deltas, Ks = model(gt, phase='test')
                    # flops = FlopCountAnalysis(model, gt)

                loss_start_time = time()
                loss_total, losses = get_loss(pcds_pred, gt, deltas, Ks, sqrt=False, top=True)
                if test_writer is None:
                    cd_eval = chamfer_distance(pcds_pred[-1], gt)
                    hd_eval = chamfer_distance(pcds_pred[-1], gt, point_reduction="max")
                    total_cd_eval += cd_eval[0] * 1e3
                    total_hd_eval += hd_eval[0] * 1e2
                    dis, assigment = emd_loss(pcds_pred[-1], gt, 0.002, 1000)
                    assigment = assigment.cpu().numpy()
                    assigment = np.expand_dims(assigment, -1)
                    x2 = np.take_along_axis(gt, assigment, axis=1)
                    d = (pcds_pred[-1] - x2)**2
                    emd_eval = np.sqrt(d.cpu().sum(-1)).mean()
                    total_emd_eval += emd_eval * 1e2

                loss_end_time = time()
                loss_time += loss_end_time - loss_start_time

                if show and epoch_idx % cfg.TRAIN.SAVE_FREQ == 0 or epoch_idx==10:
                    visual_data = {}
                    visual_data['pred'] = pcds_pred[-1].cpu()
                    visual_data['part'] = pcds_pred[0].cpu()
                    visual_data['original'] = gt.cpu()
                    plot_fig(visual_data, save_path, model_idx)
                "For evaluation of classification on ModelNet40, use when test only"
                "For evaluation of classification on ScanObjectNN, use when test only"
                pred_batches.append(pcds_pred[-1].data.cpu().numpy())
                sampled.append(pcds_pred[0].data.cpu().numpy())
                gts.append(gt.data.cpu().numpy())
                if len(boundle) == 4: gt_labels.append(label)

                cd0 = losses[0].item() * 1e3
                cd1 = losses[1].item() * 1e3
                cd2 = losses[2].item() * 1e3
                cd3 = losses[3].item() * 1e3
                # fix = losses[4].item() * 1e3
                total_cd_p3 += cd2

                _metrics = [cd2]
                test_losses.update([cd0, cd1, cd2, cd3])

                test_metrics.update(_metrics)
        avg_cd3 = total_cd_p3 / n_samples
        if iou_value: print("IoU value:", np.array(iou_value).mean())

    # Add testing results to TensorBoard
    if test_writer is not None:
        test_writer.add_scalar('Loss/Epoch/cd0', test_losses.avg(0), epoch_idx)
        test_writer.add_scalar('Loss/Epoch/cd1', test_losses.avg(1), epoch_idx)
        test_writer.add_scalar('Loss/Epoch/cd2', test_losses.avg(2), epoch_idx)
        test_writer.add_scalar('Loss/Epoch/cd3', test_losses.avg(3), epoch_idx)
    else:
        print('Taxonomy', end='\t')
        print('#Sample', end='\t')
        for metric in test_metrics.items:
            print(metric, end='\t')
        print()
        for taxonomy_id in category_metrics:
            print(taxonomy_id, end='\t')
            print(category_metrics[taxonomy_id].count(0), end='\t')
            for value in category_metrics[taxonomy_id].avg():
                print('%.4f' % value, end='\t')
            print()
        print(f'Overall CD: {avg_cd3}')
        test_end_time = time()
        print(f'Test time: {test_end_time - test_start_time} . Loss time: {loss_time} .')
        avg_cd, avg_hd, avg_emd = total_cd_eval/n_samples, total_hd_eval/n_samples, total_emd_eval/n_samples
        print(avg_cd.item(), avg_hd.item(), avg_emd.item())
        # print(f"FLOPs: {flops.total()}")  # Total FLOPs # 14828176840.0

    return avg_cd3