import torch
import torch.nn.functional as F
from Chamfer3D.dist_chamfer_3D import chamfer_3DDist
from models.utils import fps_subsample
chamfer_dist = chamfer_3DDist()


def chamfer(p1, p2):
    d1, d2, idx1, idx2 = chamfer_dist(p1, p2)
    return torch.mean(d1) + torch.mean(d2), idx1, idx2


def chamfer_sqrt(p1, p2):
    d1, d2, idx1, idx2 = chamfer_dist(p1, p2)
    d1 = torch.mean(torch.sqrt(d1))
    d2 = torch.mean(torch.sqrt(d2))
    return (d1 + d2) / 2, idx1, idx2


def chamfer_single_side(pcd1, pcd2):
    d1, d2,idx1, idx2 = chamfer_dist(pcd1, pcd2)
    d1 = torch.mean(d1)
    return d1, idx1, idx2


def chamfer_single_side_sqrt(pcd1, pcd2):
    d1, d2, idx1, idx2 = chamfer_dist(pcd1, pcd2)
    d1 = torch.mean(torch.sqrt(d1))
    return d1, idx1, idx2


def get_loss_base(pcds_pred, gt, deltas, sqrt=True): # base
    if sqrt:
        CD = chamfer_sqrt
        PM = chamfer_single_side_sqrt
    else:
        CD = chamfer
        PM = chamfer_single_side

    P0, P1, P2, P3 = pcds_pred

    gt2 = fps_subsample(gt, P2.shape[1])
    gt1 = fps_subsample(gt2, P1.shape[1])

    cd0, idx01, idx2 = CD(P0, gt1)
    cd1, idx11, idx2 = CD(P1, gt1)
    cd2, idx21, idx2 = CD(P2, gt2)
    cd3, idx31, idx32 = CD(P3, gt)

    MAE = torch.nn.L1Loss()
    loss_fix = MAE(deltas[1], deltas[0]) #v1

    loss_all = (cd0 + cd1 + cd2 + cd3) * 100 + loss_fix# * 100.0
    losses = [cd0, cd1, cd2, cd3, loss_fix]
    return loss_all, losses


def get_loss(pcds_pred, gt, deltas, Ks, sqrt=True, top=True):
    CD = chamfer_sqrt if sqrt else chamfer

    P1, P2, P3 = pcds_pred

    cd1, idx11, idx12 = CD(P1, gt)
    cd2, idx21, idx22 = CD(P2, gt)
    cd3, idx31, idx32 = CD(P3, gt)

    if top:
        K_losses = []
        for K in Ks:
            K_losses.append(torch.mean(K**2))
        loss_hb = torch.sum(torch.stack(K_losses))
    else:
        loss_hb = torch.zeros(1).cuda()

    loss_all = (cd1 + cd2 + cd3) * 1e3 + loss_hb
    losses = [cd1, cd2, cd3, loss_hb]
    return loss_all, losses

def get_loss_DP(pcds_pred, gt, deltas, Ks, sqrt=True, top=True):
    CD = chamfer_sqrt if sqrt else chamfer

    P1 = pcds_pred[0]

    cd1, idx11, idx12 = CD(P1, gt)

    if top:
        K_losses = []
        for K in Ks:
            K_losses.append(torch.mean(K**2))
        loss_hb = torch.sum(torch.stack(K_losses))
    else:
        loss_hb = torch.zeros(1).cuda()

    loss_all = (cd1) * 1e3 + loss_hb
    losses = [cd1, loss_hb]
    return loss_all, losses
