import torch
import torch.nn as nn
# import pointops.functions as pointops
import math
import numpy as np
from pointnet2_ops.pointnet2_utils import furthest_point_sample, gather_operation, ball_query, three_nn, three_interpolate, grouping_operation


def sample_and_group(xyz, points, npoint, nsample, radius, use_xyz=True):
    """
    Args:
        xyz: Tensor, (B, 3, N)
        points: Tensor, (B, f, N)
        npoint: int
        nsample: int
        radius: float
        use_xyz: boolean

    Returns:
        new_xyz: Tensor, (B, 3, npoint)
        new_points: Tensor, (B, 3 | f+3 | f, npoint, nsample)
        idx_local: Tensor, (B, npoint, nsample)
        grouped_xyz: Tensor, (B, 3, npoint, nsample)

    """
    xyz_flipped = xyz.permute(0, 2, 1).contiguous() # (B, N, 3)
    new_xyz = gather_operation(xyz, furthest_point_sample(xyz_flipped, npoint)) # (B, 3, npoint)

    idx = ball_query(radius, nsample, xyz_flipped, new_xyz.permute(0, 2, 1).contiguous()) # (B, npoint, nsample)
    grouped_xyz = grouping_operation(xyz, idx) # (B, 3, npoint, nsample)
    grouped_xyz -= new_xyz.unsqueeze(3).repeat(1, 1, 1, nsample)

    if points is not None:
        grouped_points = grouping_operation(points, idx) # (B, f, npoint, nsample)
        if use_xyz:
            new_points = torch.cat([grouped_xyz, grouped_points], 1)
        else:
            new_points = grouped_points
    else:
        new_points = grouped_xyz

    return new_xyz, new_points, idx, grouped_xyz


def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.

    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst

    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))  # B, N, M
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def query_knn(nsample, xyz, new_xyz, include_self=True):
    """Find k-NN of new_xyz in xyz"""
    pad = 0 if include_self else 1
    sqrdists = square_distance(new_xyz, xyz)  # B, S, N
    idx = torch.argsort(sqrdists, dim=-1, descending=False)[:, :, pad: nsample+pad]
    return idx.int()


def sample_and_group_knn(xyz, points, k, use_xyz=True, idx=None):
    """
    Args:
        xyz: Tensor, (B, 3, N)
        points: Tensor, (B, f, N)
        npoint: int
        nsample: int
        radius: float
        use_xyz: boolean

    Returns:
        new_xyz: Tensor, (B, 3, npoint)
        new_points: Tensor, (B, 3 | f+3 | f, npoint, nsample)
        idx_local: Tensor, (B, npoint, nsample)
        grouped_xyz: Tensor, (B, 3, npoint, nsample)

    """
    xyz_flipped = xyz.permute(0, 2, 1).contiguous() # (B, N, 3)
    # new_xyz = gather_operation(xyz, furthest_point_sample(xyz_flipped, npoint)) # (B, 3, npoint)
    if idx is None:
        idx = query_knn(k, xyz_flipped, xyz.permute(0, 2, 1).contiguous())
    grouped_xyz = grouping_operation(xyz.contiguous(), idx) # (B, 3, npoint, nsample)
    grouped_xyz -= xyz.unsqueeze(3).repeat(1, 1, 1, k)

    if points is not None:
        grouped_points = grouping_operation(points, idx) # (B, f, npoint, nsample)
        if use_xyz:
            new_points = torch.cat([grouped_xyz, grouped_points], 1)
        else:
            new_points = grouped_points
    else:
        new_points = grouped_xyz

    return grouped_xyz, new_points, idx


class FeatureExtractionComponent(nn.Module):
    def __init__(self,pre_channel,num_neighbors,G=12):
        super(FeatureExtractionComponent, self).__init__()

        self.num_neighbors = num_neighbors
        self.pre = nn.Sequential(nn.Conv1d(pre_channel,24,1),
                                 nn.BatchNorm1d(24),
                                 nn.ReLU(inplace=True))

        # self.grouper = pointops.QueryAndGroup(nsample=num_neighbors + 1,return_idx=True,use_xyz=False)

        in_channel = 48
        self.shared_mlp_1 = nn.Sequential(nn.Conv2d(in_channel,G,1,bias=False),
                                          nn.BatchNorm2d(G),
                                          nn.ReLU(inplace=True))
        in_channel += G
        self.shared_mlp_2 = nn.Sequential(nn.Conv2d(in_channel,G,1,bias=False),
                                      nn.BatchNorm2d(G),
                                      nn.ReLU(inplace=True))
        in_channel += G
        self.shared_mlp_3 = nn.Conv2d(in_channel, G,1,bias=False)

        self.maxpool = nn.MaxPool2d([1,self.num_neighbors])

    def forward(self,x,xyz=None):
        '''
        :param x: [B,C,N]
        :return: [B,C',N]
        '''
        B,C,N = x.shape
        if xyz == None:
            xyz = x.detach()
        # pre layer [B,24,N]
        pre_points = self.pre(x)
        # knn [B,24,N,K]
        # grouped_feature,grouped_xyz,indices = self.grouper(xyz=xyz.permute(0,2,1),features=pre_points)
        _, grouped_feature, _ = sample_and_group_knn(xyz, pre_points, self.num_neighbors, use_xyz=False)
        # grouped_feature = grouped_feature[...,1:]
        # grouped_xyz = grouped_xyz[...,1:]
        # indices = indices[...,1:]
        # print(grouped_feature.shape, pre_points.shape) # 24,256,16; 24,256
        #torch.Size([2, 24, 256, 16]) torch.Size([2, 3, 256, 16]) torch.Size([2, 256, 16])

        y = torch.cat([pre_points.unsqueeze(-1).repeat(1,1,1,self.num_neighbors), grouped_feature], dim=1)
        # print(y.shape) #torch.Size([2, 48, 256, 15])

        y = torch.cat([self.shared_mlp_1(y),y],dim=1) #torch.Size([2, 60, 256, 15])
        # print(y.shape)

        y = torch.cat([self.shared_mlp_2(y),y],dim=1) #torch.Size([2, 72, 256, 15])
        # print(y.shape)

        y = torch.cat([self.shared_mlp_3(y),y],dim=1) #torch.Size([2, 84, 256, 15])
        # print(y.shape)

        y = self.maxpool(y) #torch.Size([2, 84, 256, 1])
        # print(y.shape)

        y = torch.cat([y.squeeze(),x],dim=1)
        return y


class FeatureExtractionUnit(nn.Module):
    def __init__(self,num_neighbors,G=12):
        super(FeatureExtractionUnit, self).__init__()

        self.feature_extractor_1 = FeatureExtractionComponent(pre_channel=3,num_neighbors=num_neighbors,G=G)

        self.feature_extractor_2 = FeatureExtractionComponent(pre_channel=84 + 3, num_neighbors=num_neighbors, G=G)

        self.feature_extractor_3 = FeatureExtractionComponent(pre_channel=84 + 84 + 3, num_neighbors=num_neighbors, G=G)

        self.feature_extractor_4 = FeatureExtractionComponent(pre_channel=84 + 84 + 84 + 3, num_neighbors=num_neighbors, G=G)

    def forward(self,x):
        '''
        :param x: [B,3,N]
        :return: [B,339,N]
        '''
        y = self.feature_extractor_1(x) # torch.Size([2, 87, 256])
        # print(f'FE 1 : {y.shape}')
        y = self.feature_extractor_2(y,x) # torch.Size([2, 171, 256])
        # print(f'FE 2 : {y.shape}')
        y = self.feature_extractor_3(y,x) # torch.Size([2, 255, 256])
        # print(f'FE 3 : {y.shape}')
        y = self.feature_extractor_4(y,x) # torch.Size([2, 339, 256])
        # print(f'FE 4 : {y.shape}')
        return y

class FeatureExpansionUnit(nn.Module):
    def __init__(self,use_cuda=True,upsacle_factor=4):
        super(FeatureExpansionUnit, self).__init__()
        self.use_cuda = use_cuda
        self.upsacle_factor = upsacle_factor

    def gen_grid(self,grid_size):
        """
        output [2, grid_size x grid_size]
        """
        x = torch.linspace(-0.2, 0.2, grid_size, dtype=torch.float32)
        # grid_sizexgrid_size
        x, y = torch.meshgrid(x, x)

        # 2xgrid_sizexgrid_size
        grid = torch.stack([x, y], dim=0).view(2, grid_size * grid_size)  # [2, grid_size, grid_size] -> [2, grid_size*grid_size]
        return grid

    def cat_code(self,x):
        B,C,N = x.shape


        # code_plus = torch.ones(B,1,N)
        # code_minus = -torch.ones(B,1,N)

        code = self.gen_grid(round(math.sqrt(self.upsacle_factor * N))).expand(B,-1,-1)

        if self.use_cuda:
            # code_plus = code_plus.cuda()
            # code_minus = code_minus.cuda()
            code = code.cuda()

        # plus = torch.cat([x,code_plus],dim=1)
        # minus = torch.cat([x,code_minus],dim=1)

        return torch.cat([x.repeat(1,1,self.upsacle_factor),code],dim=1)

    def forward(self,x):
        '''
        :param x:[B,C,N]
        :return: [B,C+2,4N]
        '''
        return self.cat_code(x)


class LocalRefinementUnit(nn.Module):
    def __init__(self, num_neighbors, in_channels):
        super(LocalRefinementUnit, self).__init__()

        # self.coord_grouper = pointops.QueryAndGroup(nsample=num_neighbors + 1,return_idx=True,use_xyz=True)
        # self.feature_grouper = pointops.QueryAndGroupFeature(nsample=num_neighbors + 1,return_idx=False,use_feature=False)
        self.num_neighbors = num_neighbors

        self.feature_mlps = nn.Sequential(nn.Conv2d(in_channels + 3,2*in_channels,1,bias=False),
                                          nn.BatchNorm2d(2*in_channels),
                                          nn.ReLU(inplace=True),
                                          nn.Conv2d(2*in_channels,in_channels,1),
                                          nn.BatchNorm2d(in_channels),
                                          nn.ReLU(inplace=True)
                                          )
        self.coord_mlps = nn.Sequential(nn.Conv2d(3,in_channels,1,bias=False),
                                          nn.BatchNorm2d(in_channels),
                                          nn.ReLU(inplace=True),
                                          nn.Conv2d(in_channels,num_neighbors,1)
                                          )

        self.mlps_maxpool = nn.Sequential(nn.Conv2d(in_channels,2*in_channels,1,bias=False),
                                          nn.BatchNorm2d(2*in_channels),
                                          nn.ReLU(inplace=True),
                                          nn.Conv2d(2*in_channels,in_channels,1,bias=False),
                                          nn.BatchNorm2d(in_channels),
                                          nn.ReLU(inplace=True),
                                          nn.MaxPool2d([1,num_neighbors])
                                          )

    def forward(self,x,xyz):
        '''
        :param x: features [B,C,4N]
        :param xyz: coord [B,4N,3]
        :return: [B,C,4N]
        '''

        # grouped_diff, _, indices = self.coord_grouper(xyz=xyz.contiguous())
        # grouped_diff = grouped_diff[...,1:]
        xyz_flipped = xyz.permute(0, 2, 1).contiguous()
        grouped_diff, _, idx = sample_and_group_knn(xyz_flipped, None, self.num_neighbors, use_xyz=True)
        # print(f'Local refine grouped_diff: {grouped_diff.shape}') # torch.Size([40, 3, 1024, 16])

        # grouped_feature = self.feature_grouper(xyz=xyz.contiguous(), features=x.contiguous(), idx=idx)
        # grouped_feature = grouped_feature[...,1:]
        _, grouped_feature, idx = sample_and_group_knn(xyz_flipped, x, self.num_neighbors, use_xyz=False, idx=idx)
        # print(f'Local refine grouped_feature: {grouped_feature.shape}')
        #print(grouped_diff.shape,grouped_xyz.shape,grouped_feature.shape)
        #torch.Size([2, 3, 1024, 15]) torch.Size([2, 3, 1024, 15]) torch.Size([2, 32, 1024, 15])

        weights = self.coord_mlps(grouped_diff)
        #print(weights.shape) torch.Size([2, 15, 1024, 15])

        cat_feature = torch.cat([grouped_feature, grouped_diff],dim=1)
        #print(cat_feature.shape) torch.Size([2, 35, 1024, 15])

        features = self.feature_mlps(cat_feature)
        #print(features.shape) torch.Size([2, 32, 1024, 15])

        rNxC_feature = self.mlps_maxpool(features).squeeze()
        #print(rNxC_feature.shape) torch.Size([2, 32, 1024])

        # torch.Size([2,1024,15,15]) torch.Size([2,1024,15,32])
        rNxC_weight = torch.matmul(weights.permute(0,2,3,1),features.permute(0,2,3,1))
        rNxC_weight = rNxC_weight.sum(dim=-2).squeeze()
        # print(rNxC_weight.shape) torch.Size([2, 1024, 32])

        return rNxC_weight.permute(0,2,1) + rNxC_feature

class SelfAttentionUnit(nn.Module):
    def __init__(self,in_channels):
        super(SelfAttentionUnit, self).__init__()

        self.to_q = nn.Sequential(nn.Conv1d(3 + in_channels,2 * in_channels,1,bias=False),
                                  nn.BatchNorm1d(2 * in_channels),
                                  nn.ReLU(inplace=True))
        self.to_k = nn.Sequential(nn.Conv1d(3 + in_channels,2 * in_channels, 1, bias=False),
                                  nn.BatchNorm1d(2 * in_channels),
                                  nn.ReLU(inplace=True))
        self.to_v = nn.Sequential(nn.Conv1d(3 + in_channels,2 * in_channels, 1, bias=False),
                                  nn.BatchNorm1d(2 * in_channels),
                                  nn.ReLU(inplace=True))

        self.fusion = nn.Sequential(nn.Conv1d(2 * in_channels, in_channels, 1, bias=False),
                                  nn.BatchNorm1d(in_channels),
                                  nn.ReLU(inplace=True))

    def forward(self,x):
        '''
        :param x: [B,C + 3,4N]
        :return: [B,C,4N]
        '''

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)
        #print(q.shape,k.shape,v.shape)
        attention_map = torch.matmul(q.permute(0,2,1),k)
        #print(attention_map.shape) torch.Size([2, 1024, 1024])
        value = torch.matmul(attention_map,v.permute(0,2,1)).permute(0,2,1)

        value = self.fusion(value)
        #print(value.shape) torch.Size([2, 64, 1024])

        return value


class GlobalRefinementUnit(nn.Module):
    def __init__(self,in_channels):
        super(GlobalRefinementUnit, self).__init__()
        self.sa = SelfAttentionUnit(in_channels=in_channels)

    def forward(self,x,xyz):
        '''
        :param x: [B,C,4N]
        :param xyz: [B,4N,3]
        :return: [B,C,4N]
        '''
        cat = torch.cat([xyz.permute(0,2,1),x],dim=1)

        return self.sa(cat)

class OffsetRegression(nn.Module):
    def __init__(self,in_channels):
        super(OffsetRegression, self).__init__()
        self.coordinate_regression = nn.Sequential(nn.Conv1d(in_channels, 256, 1),
                                                   nn.ReLU(inplace=True),
                                                   nn.Conv1d(256, 64, 1),
                                                   nn.ReLU(inplace=True),
                                                   nn.Conv1d(64, 3, 1),
                                                   nn.Sigmoid())
        self.range_max = 0.5

    def forward(self,x):
        '''
        :param x: [B,C,4N]
        :return: [B,4N,3]
        '''

        offset = self.coordinate_regression(x)

        return (offset * self.range_max * 2 - self.range_max)

class DenseGenerator(nn.Module):
    def __init__(self):
        super(DenseGenerator, self).__init__()

        self.feature_extractor = FeatureExtractionUnit(num_neighbors=16,G=12)

        self.feature_expansion = FeatureExpansionUnit(use_cuda=True,upsacle_factor=4)

        self.coordinate_regression = nn.Sequential(nn.Conv1d(339 + 2,256,1),
                                                   nn.ReLU(inplace=True),
                                                   nn.Conv1d(256,64,1),
                                                   nn.ReLU(inplace=True),
                                                   nn.Conv1d(64,3,1))

    def forward(self,x):
        '''
        :param x:[B,N,3]
        :return: [B,3,4*N]
        '''

        y = self.feature_extractor(x.permute(0,2,1))
        y = self.feature_expansion(y)

        return y,self.coordinate_regression(y).permute(0,2,1)

class SpatialRefiner(nn.Module):
    def __init__(self,num_neighbors,in_channels):
        super(SpatialRefiner, self).__init__()

        self.local_refinement =  LocalRefinementUnit(num_neighbors=num_neighbors,in_channels=in_channels)
        self.global_refinement = GlobalRefinementUnit(in_channels=in_channels)
        self.offset = OffsetRegression(in_channels=in_channels)

    def forward(self,x,xyz):
        '''
        :param x: [B,C,4N]
        :param xyz: [B,4N,3]
        :return: [B,4N,3]
        '''
        local_refine = self.local_refinement(x, xyz)
        global_refine = self.global_refinement(x, xyz)

        refine = local_refine + global_refine

        return self.offset(refine)


class Dense(nn.Module):
    def __init__(self, num_neighbors, in_channel=24, Grow_rate=24):
        super(Dense, self).__init__()
        self.num_neighbors = num_neighbors
        self.conv1 = nn.Sequential(nn.Conv2d(in_channel, Grow_rate, 1, bias=False),
                                        #   nn.BatchNorm2d(G),
                                          nn.ReLU(inplace=True)
                                          )
        in_channel += Grow_rate
        self.conv2 = nn.Sequential(nn.Conv2d(in_channel, Grow_rate, 1, bias=False),
                                    #   nn.BatchNorm2d(G),
                                      nn.ReLU(inplace=True)
                                      )
        in_channel += Grow_rate
        self.conv3 = nn.Conv2d(in_channel, Grow_rate, 1, bias=False)

    def forward(self, xyz, feat):
        '''
        :param x: [B, C, N, k]
        :return: [B, C', N]
        '''
        _, grouped_feature, _ = sample_and_group_knn(xyz, feat, self.num_neighbors, use_xyz=False)
        # print(10, grouped_feature.shape, feat.shape) # 24,256,16; 24,256
        grouped_feature = self.conv1(grouped_feature)
        y = torch.cat([feat.unsqueeze(-1).repeat(1, 1, 1, self.num_neighbors), grouped_feature], dim=1)
        # print(11, y.shape) #torch.Size([2, 48, 256, 15])
        y = torch.cat([self.conv2(y), y], dim=1)
        # print(12, y.shape) #torch.Size([2, 48, 256, 15])
        y = torch.cat([self.conv3(y), y], dim=1)
        # print(13, y.shape) #torch.Size([2, 48, 256, 15])
        y = torch.max(y, 3)[0] #torch.Size([2, 84, 256, 1])
        # print(14, y.shape) #torch.Size([2, 48, 256, 15])

        return y

class FeatureExtractionGCN(nn.Module):
    def __init__(self,pre_channel, num_neighbors, in_channel=24, Grow_rate=24):
        super(FeatureExtractionGCN, self).__init__()

        self.num_neighbors = num_neighbors
        self.pre = nn.Conv1d(pre_channel, in_channel, 1)
        self.dense1 = Dense(self.num_neighbors, in_channel, Grow_rate)
        self.conv1 = nn.Conv1d(96+in_channel, 48, 1)
        self.dense2 = Dense(self.num_neighbors, 48, 48)

    def forward(self, xyz):
        '''
        :param x: [B,C,N]
        :return: [B,C',N]
        '''
        l0_feat = self.pre(xyz)
        l1_feat = self.dense1(xyz, l0_feat)
        # print(21, l1_feat.shape) #torch.Size([30, 96, 2048])
        out_feat = torch.cat([l0_feat, l1_feat], dim=1)
        # print(22, out_feat.shape) #torch.Size([30, 120, 2048])
        l2_feat = self.conv1(out_feat)
        # print(23, l2_feat.shape) #torch.Size([2, 48, 256, 15])
        l2_feat = self.dense2(l2_feat, l2_feat)
        out_feat = torch.cat([out_feat, l2_feat], dim=1)
        # print(24, out_feat.shape) #torch.Size([2, 48, 256, 15])
        return out_feat


class Downscale(nn.Module):
    def __init__(self, num_neighbors, num_sample):
        super(Downscale, self).__init__()
        self.num_neighbors = num_neighbors
        self.num_sample = num_sample
        self.maxpool = nn.MaxPool2d([1,self.num_neighbors])

        # self.local_refinement =  LocalRefinementUnit(num_neighbors=num_neighbors,in_channels=in_channels)
        # self.global_refinement = GlobalRefinementUnit(in_channels=in_channels)
        # self.offset = OffsetRegression(in_channels=in_channels)

    def forward(self, xyz, feat_HD):
        """
            input: xyz: B,N,3
        """
        xyz_flipped = xyz.permute(0, 2, 1).contiguous()
        new_xyz = gather_operation(xyz_flipped, furthest_point_sample(xyz, self.num_sample)).permute(0, 2, 1).contiguous() # (B, 3, npoint)
        # print(31, new_xyz.shape)
        idx = query_knn(self.num_neighbors, new_xyz, new_xyz)
        grouped_feature = grouping_operation(feat_HD.contiguous(), idx) # (B, 3, npoint, nsample)
        # grouped_xyz, grouped_feature, idx = sample_and_group_knn(xyz_flipped, None, self.num_neighbors, use_xyz=True)
        # print(32, grouped_feature.shape)
        return new_xyz, grouped_feature


class Upscale(nn.Module):
    def __init__(self, num_neighbors, dim, ratio=4):
        super(Upscale, self).__init__()
        self.num_neighbors = num_neighbors
        self.ratio = ratio
        self.dim = dim

        self.mlp = nn.Sequential(
            nn.Conv2d(dim, dim * ratio, 1),
            # nn.BatchNorm2d(dim * ratio),
            nn.ReLU(),
            # nn.Conv2d(dim * ratio,  * ratio, 1)
        )
        self.conv = nn.Sequential(
            nn.Conv1d(dim+3, dim, 1),
            nn.ReLU(),
            nn.Conv1d(dim, 128, 1),
            nn.ReLU(),
            nn.Conv1d(128, 64, 1),
            nn.ReLU(),
            nn.Conv1d(64, 3, 1),
        )
        self.offset_net2 = OffsetRegression(dim+3)

    def forward(self, xyz, feat_LD):
        """
            input: xyz: B,N,3
        """
        B, n, _ = xyz.shape
        xyz_flipped = xyz.permute(0, 2, 1).contiguous()
        # idx = query_knn(self.num_neighbors, xyz, xyz)
        # grouped_feature = grouping_operation(feat_LD.contiguous(), idx) # (B, 3, npoint, nsample)
        grouped_xyz, grouped_feature, idx = sample_and_group_knn(xyz_flipped, feat_LD, self.num_neighbors, use_xyz=False) # b,312,n,k
        # print(41, grouped_feature.shape)
        up_feat = self.mlp(grouped_feature) # b,1248,n,k
        # print(42, up_feat.shape)
        up_feat = torch.max(up_feat, 3)[0] # b,1248,n
        # print(43, up_feat.shape)
        up_feat = up_feat.view(B, self.dim, n*self.ratio) # b,312,N
        # print(44, up_feat.shape)
        xyz_repeat = torch.tile(xyz_flipped, (1, 1, self.ratio))
        # print(46, xyz_repeat.shape)
        up_feat = torch.cat([xyz_repeat, up_feat], 1)
        delta = self.offset_net2(up_feat)
        # print(454, delta.shape)
        coord = self.conv(up_feat) # b,3,N
        # print(455, coord.shape)
        coord = coord + delta
        return coord.permute(0, 2, 1).contiguous(), delta.permute(0, 2, 1).contiguous()


class Transformer(nn.Module):
    def __init__(self, in_channel, dim=256, n_knn=16, pos_hidden_dim=64, attn_hidden_multiplier=4):
        super(Transformer, self).__init__()
        self.n_knn = n_knn
        self.conv_key = nn.Sequential(
            nn.Conv2d(dim, pos_hidden_dim, 1),
            nn.BatchNorm2d(pos_hidden_dim),
        )
        self.conv_query = nn.Sequential(
            nn.Conv2d(dim, pos_hidden_dim, 1),
            nn.BatchNorm2d(pos_hidden_dim),
        )
        self.conv_value = nn.Sequential(
            nn.Conv2d(dim, pos_hidden_dim, 1),
            nn.BatchNorm2d(pos_hidden_dim),
        )

        self.attn_mlp = nn.Sequential(
            nn.Conv2d(dim, dim * attn_hidden_multiplier, 1),
            nn.BatchNorm2d(dim * attn_hidden_multiplier),
            nn.ReLU(),
            nn.Conv2d(dim * attn_hidden_multiplier, dim, 1)
        )

        self.linear_start = nn.Conv2d(in_channel, dim, 1)
        self.linear_end = nn.Sequential(
            nn.Conv1d(pos_hidden_dim, in_channel, 1),
            nn.BatchNorm1d(in_channel),
            nn.ReLU(),
            nn.Conv1d(in_channel, in_channel, 1)
        )

    def forward(self, x):
        """feed forward of transformer
        Args:
            x: Tensor of features, (B, in_channel, n, n_k)
            pos: Tensor of positions, (B, 3, n, n_k)

        Returns:
            y: Tensor of features with attention, (B, in_channel, n)
        """
        x = self.linear_start(x)
        # print(f'Transformer 0: {x.shape}')
        key = self.conv_key(x) # [B, 64, n, k]
        # print(f'Transformer key: {key.shape}')
        value = self.conv_value(x) # [B, 64, n, k]
        # print(f'Transformer value: {value.shape}')
        query = self.conv_query(x) # [B, 64, n, k]
        # print(f'Transformer query: {query.shape}') #

        attention = torch.matmul(query.permute(0, 2, 3, 1), key.permute(0, 2, 1, 3)) # need B,n,k,k
        # print(f'Transformer attention: {attention.shape}')
        weights = torch.softmax(attention, -1) # [B, n, k]
        # print(f'Transformer weights1: {weights.shape}')
        weights = torch.matmul(weights, value.permute(0, 2, 3, 1))  # b, n, k, c
        # print(f'Transformer weights2: {weights.shape}')
        # print(f'Transformer weights3: {weights.shape}') # b, in_channel, n, k
        agg = torch.einsum('bnkc, bcnk -> b c n', weights, value)  # b, dim, n
        # print(f'Transformer agg1: {agg.shape}') # b, 64, n
        agg = self.linear_end(agg)
        # print(f'Transformer agg2: {agg.shape}') # b, in, n
        return agg


class PointSE(nn.Module):
    def __init__(self, cfg, num_neighbors=16):
        super(PointSE, self).__init__()
        n_sample = cfg.DATASET.N_POINTS//4
        self.feat_extractor_hd = FeatureExtractionGCN(3, num_neighbors)
        self.down_net = Downscale(num_neighbors*2, n_sample) # if memory not enough, use 12 for transformer
        self.att = Transformer(312, 48)
        self.offset_net = OffsetRegression(312)
        self.feat_extractor_ld = FeatureExtractionGCN(3, num_neighbors)
        self.up_net = Upscale(num_neighbors, 312, 4)
        # self.dense = DenseGenerator()
        # self.refine = SpatialRefiner(num_neighbors=num_neighbors,in_channels=341)

    def forward(self, x):
        '''
        :param x: [B,N,3]
        :return: [B,4N,3]
        '''
        # print('input', x.shape)
        feat_HD = self.feat_extractor_hd(x.permute(0, 2, 1).contiguous())
        # print('feat_HD', feat_HD.shape) # 40, 312, 256
        pcd_LD, feat_LD = self.down_net(x, feat_HD) # [40, 312, 256, 32]
        # print('feat_LD', feat_LD.shape, pcd_LD.shape) # 40, 312, 256
        feat_att = self.att(feat_LD)
        # print('feat_att', feat_att.shape) # 40, 312, 256
        offset = self.offset_net(feat_att)
        pcd_LD = pcd_LD + offset.permute(0, 2, 1).contiguous()
        # print('offset', offset) # 40, n, 3

        feat_LD = self.feat_extractor_ld(pcd_LD.permute(0, 2, 1).contiguous())
        # print('feat_LD', feat_LD.shape) # 40, n, 3
        coord, delta = self.up_net(pcd_LD, feat_LD)
        # feature, coord = self.dense(new_pcd)
        # offset = self.refine(feature,coord)
        # print('offset2', offset.shape, coord.shape) # 40, N, 3

        return pcd_LD, coord, [offset.permute(0, 2, 1).contiguous(), delta]


