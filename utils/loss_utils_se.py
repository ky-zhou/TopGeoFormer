import torch
from Chamfer3D.dist_chamfer_3D import chamfer_3DDist
chamfer_dist = chamfer_3DDist()
from models.PointSE import query_knn
from pointnet2_ops.pointnet2_utils import grouping_operation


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


def get_loss(preds, gt, delta=None, sqrt=True):
    """loss function
    Args
        pcds_pred: List of predicted point clouds, order in [Pc, P1, P2, P3...]
    """
    CD = chamfer_sqrt if sqrt else chamfer

    P1, P2 = preds
    # gt_1 = fps_subsample(gt, P1.shape[1])

    cd1, idx1, idx2 = CD(P1, gt)
    cd2, idx1, idx2 = CD(P2, gt)
    loss_rep = get_repulsion_loss(P2)
    # print(f'loss 1 {loss_rep.shape}')
    loss_dense, loss_geo = get_Geometric_Loss(P2, gt)
    if delta is not None:
        loss_delta = get_delta_loss(delta)
    else:
        loss_delta = loss_geo
    alpha = 0.1

    loss_all = (cd1+cd2)*1000+ loss_delta + loss_rep + loss_dense + loss_geo  #loss_dense*10 + loss_geo*5 + loss_rep
    losses = [cd1, cd2, loss_rep, loss_dense, loss_geo, loss_delta]
    return loss_all, losses

def get_repulsion_loss(pred):
        eps, nn_size, radius, h = 1e-12, 5, 0.07, 0.03
        idx = query_knn(nn_size, pred, pred) # need b n 3
        grouped_points = grouping_operation(pred.permute(0, 2, 1).contiguous(), idx) # (B, 3, npoint, nsample)

        grouped_points = grouped_points - pred.permute(0, 2, 1).contiguous().unsqueeze(-1)
        dist2 = torch.sum(grouped_points ** 2, dim=1)
        dist2 = torch.max(dist2, torch.tensor(eps).cuda())
        dist = torch.sqrt(dist2)
        weight = torch.exp(- dist2 / h ** 2)

        uniform_loss = torch.mean((radius - dist) * weight)
        return uniform_loss


def get_Geometric_Loss(predictedPts, targetpoints, return_all=False):
    def pairwise_l2_norm2_batch(x, y, scope=None, num=2048): # bn3
        nump_x = x.shape[1]
        nump_y = y.shape[1]
        xx = x.unsqueeze(-1) # bn31
        xx = torch.tile(xx, (1, 1, 1, nump_y)) # bn3m
        yy = y.unsqueeze(-1)
        yy = torch.tile(yy, (1, 1, 1, nump_x)) # bm3n
        yy = yy.permute(0, 3, 2, 1).contiguous()
        diff = xx - yy
        square_diff = torch.square(diff)
        square_dist = torch.sum(square_diff, 2)
        return square_dist
    
    # calculate shape loss
    square_dist = pairwise_l2_norm2_batch(targetpoints, predictedPts)
    dist = torch.sqrt(square_dist)
    minRow = torch.min(dist, 2)[0]
    minCol = torch.min(dist, 1)[0]
    # shapeLoss = torch.mean(minRow) + torch.mean(minCol)
    # densityWeight = 1.0
    # calculate density loss
    square_dist2 = pairwise_l2_norm2_batch(targetpoints, targetpoints)
    dist2 = torch.sqrt(square_dist2)

    nnk = 8
    knndis1 = torch.topk(torch.negative(dist), k=nnk)
    knndis2 = torch.topk(torch.negative(dist2), k=nnk)
    densityLoss = torch.mean(torch.abs(knndis1.values - knndis2.values))

    gt_offsets = knndis2.values
    gt_offsets_norm = torch.sum(gt_offsets**2)
    gt_offsets_ = gt_offsets / (gt_offsets_norm + 1e-8)

    pt_offsets = knndis1.values
    pt_offsets_norm = torch.sum(pt_offsets**2)
    pt_offsets_ = pt_offsets / (pt_offsets_norm + 1e-8)
    direction_diff = torch.sum(gt_offsets_ * pt_offsets_)  # (N)
    return densityLoss, direction_diff

def get_delta_loss(offset):
    delta_loss = torch.mean(torch.sum(offset ** 2, 2))
    return delta_loss

