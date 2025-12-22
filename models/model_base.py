#! /usr/bin/python3
# -*- coding: utf-8 -*-
# @Author: Peng Xiang

import torch
import torch.nn as nn
from models.utils import PointNet_SA_Module_KNN, MLP_Res, MLP_CONV, fps_subsample, InterTwiningAttention
from pointnet2_ops.pointnet2_utils import furthest_point_sample, gather_operation, ball_query, three_nn, three_interpolate, grouping_operation
from models.skip_transformer import SkipTransformer


class FeatureExtractor(nn.Module):
    def __init__(self, num_downs, out_dim=1024):
        """Encoder that encodes information of partial point cloud
        """
        super(FeatureExtractor, self).__init__()
        self.sa_module_1 = PointNet_SA_Module_KNN(num_downs[0], 16, 3, [64, out_dim//4], group_all=False, if_bn=False, if_idx=True)
        self.sa_module_2 = PointNet_SA_Module_KNN(num_downs[1], 16, out_dim//4, [out_dim//4, out_dim//2], group_all=False, if_bn=False, if_idx=True)
        self.sa_module_3 = PointNet_SA_Module_KNN(None, None, out_dim//2, [out_dim, out_dim], group_all=True, if_bn=False)

    def forward(self, point_cloud):
        """
        Args:
             point_cloud: b, 3, n

        Returns:
            l3_points: (B, out_dim, 1)
        """
        l0_xyz = point_cloud
        l0_points = point_cloud

        l1_xyz, l1_points, idx1 = self.sa_module_1(l0_xyz, l0_points)  # (B, 3, 512), (B, 128, 512)
        l2_xyz, l2_points, idx2 = self.sa_module_2(l1_xyz, l1_points)  # (B, 3, 128), (B, 256, 512)
        l3_xyz, l3_points = self.sa_module_3(l2_xyz, l2_points)  # (B, 3, 1), (B, out_dim, 1)

        return l3_points, [l1_xyz, l2_xyz, l3_xyz]


class SeedMixer(nn.Module):
    def __init__(self, dim_feat=512, num_pc=512, i=0, radius=1):
        super(SeedMixer, self).__init__()
        self.num_pc = num_pc
        self.i = i
        self.radius = radius
        self.ps = nn.ConvTranspose1d(dim_feat, 128, num_pc, bias=True)
        self.mlp_1 = MLP_Res(in_dim=dim_feat + 128, hidden_dim=128, out_dim=128)
        self.mlp_2 = MLP_Res(in_dim=128, hidden_dim=64, out_dim=128)
        self.mlp_3 = MLP_Res(in_dim=dim_feat + 128, hidden_dim=128, out_dim=128)
        self.mlp_4 = MLP_Res(in_dim=128, hidden_dim=64, out_dim=128)
        self.att = InterTwiningAttention(128, 64)
        self.down_sampler = nn.Upsample(scale_factor=0.25)
        self.mlp_stable = MLP_CONV(in_channel=128, layer_dims=[64, 32])
        self.mlp_delta_feature = MLP_Res(in_dim=160, hidden_dim=128, out_dim=128)
        self.mlp_delta = MLP_CONV(128, [64, 3])

    def forward(self, feat, l_xyz, K_prev):
        """
        Args:
            feat: Tensor (b, dim_feat, 1)
        Returns:
            coord: Tensor, seed point cloud, (B, 3, N)
            points: Tensor, seed point cloud, (B, dim_feat, N)
        """
        x1 = self.ps(feat)  # (b, 128, 512)
        x1 = self.mlp_1(torch.cat([x1, feat.repeat((1, 1, x1.size(2)))], 1))
        x2 = self.mlp_2(x1)
        x3 = self.mlp_3(torch.cat([x2, feat.repeat((1, 1, x2.size(2)))], 1))  # (b, 128, 512)
        S = self.mlp_4(x3) # splitted feat
        H = self.att(S, l_xyz)
        feat = self.mlp_stable(H)
        K_curr = self.mlp_delta_feature(torch.cat([feat, H], 1))
        delta = torch.tanh(self.mlp_delta(torch.relu(K_curr))) / self.radius**self.i  # (B, 3, N_prev * up_factor)
        pcd_stable = l_xyz + delta
        K_next = self.down_sampler(K_curr)

        return pcd_stable, K_next, delta


class SPD(nn.Module):
    def __init__(self, dim_feat=512, up_factor=2, i=0, radius=1):
        """Snowflake Point Deconvolution"""
        super(SPD, self).__init__()
        self.i = i
        self.up_factor = up_factor
        self.radius = radius
        self.mlp_1 = MLP_CONV(in_channel=3, layer_dims=[64, 128])
        self.mlp_2 = MLP_CONV(in_channel=128 * 2 + dim_feat, layer_dims=[256, 128])

        self.skip_transformer = SkipTransformer(in_channel=128, dim=64)

        self.mlp_ps = MLP_CONV(in_channel=128, layer_dims=[64, 32])
        self.ps = nn.ConvTranspose1d(32, 128, up_factor, up_factor, bias=False)   # point-wise splitting

        self.up_sampler = nn.Upsample(scale_factor=up_factor)
        self.mlp_delta_feature = MLP_Res(in_dim=256, hidden_dim=128, out_dim=128)

        self.mlp_delta = MLP_CONV(in_channel=128, layer_dims=[64, 3])

    def forward(self, pcd_prev, feat_global, K_prev=None):
        """
        Args:
            pcd_prev: Tensor, (B, 3, N_prev)
            feat_global: Tensor, (B, dim_feat, 1)
            K_prev: Tensor, (B, 128, N_prev)

        Returns:
            pcd_child: Tensor, up sampled point cloud, (B, 3, N_prev * up_factor)
            K_curr: Tensor, displacement feature of current step, (B, 128, N_prev * up_factor)
        """
        b, _, n_prev = pcd_prev.shape
        feat_1 = self.mlp_1(pcd_prev)
        feat_1 = torch.cat([feat_1,
                            torch.max(feat_1, 2, keepdim=True)[0].repeat((1, 1, feat_1.size(2))),
                            feat_global.repeat(1, 1, feat_1.size(2))], 1)
        Q = self.mlp_2(feat_1)

        H = self.skip_transformer(pcd_prev, K_prev if K_prev is not None else Q, Q)

        feat_child = self.mlp_ps(H)
        feat_child = self.ps(feat_child)  # (B, 128, N_prev * up_factor)
        H_up = self.up_sampler(H)
        K_curr = self.mlp_delta_feature(torch.cat([feat_child, H_up], 1))

        delta = torch.tanh(self.mlp_delta(torch.relu(K_curr))) / self.radius**self.i  # (B, 3, N_prev * up_factor)
        pcd_child = self.up_sampler(pcd_prev)
        pcd_child = pcd_child + delta

        return pcd_child, K_curr, delta


class SPD_Mixed(nn.Module):
    def __init__(self, dim_feat=512, up_factor=2, i=0, radius=1):
        """Snowflake Point Deconvolution"""
        super(SPD_Mixed, self).__init__()
        self.i = i
        self.up_factor = up_factor
        self.radius = radius
        self.mlp_1 = MLP_CONV(in_channel=3, layer_dims=[64, 128])
        self.mlp_2 = MLP_CONV(in_channel=128 * 2 + dim_feat, layer_dims=[256, 128])

        self.skip_transformer = SkipTransformer(in_channel=128, dim=64)

        self.mlp_ps = MLP_CONV(in_channel=128, layer_dims=[64, 32])
        self.ps = nn.ConvTranspose1d(32, 128, up_factor, up_factor, bias=False)   # point-wise splitting

        self.up_sampler = nn.Upsample(scale_factor=up_factor)
        self.mlp_delta_feature = MLP_Res(in_dim=256, hidden_dim=128, out_dim=128)

        self.mlp_delta = MLP_CONV(in_channel=128, layer_dims=[64, 3])

    def forward(self, pcd_prev, l_xyz, feat_global, K_prev=None):
        """
        Args:
            pcd_prev: Tensor, (B, 3, N_prev)
            feat_global: Tensor, (B, dim_feat, 1)
            K_prev: Tensor, (B, 128, N_prev)

        Returns:
            pcd_child: Tensor, up sampled point cloud, (B, 3, N_prev * up_factor)
            K_curr: Tensor, displacement feature of current step, (B, 128, N_prev * up_factor)
        """
        b, _, n_prev = pcd_prev.shape
        cur_pcd = torch.cat([pcd_prev, l_xyz], -1)
        cur_pcd = gather_operation(cur_pcd, furthest_point_sample(cur_pcd.permute(0, 2, 1).contiguous(), n_prev))
        feat_1 = self.mlp_1(cur_pcd)
        feat_1 = torch.cat([feat_1,
                            torch.max(feat_1, 2, keepdim=True)[0].repeat((1, 1, feat_1.size(2))),
                            feat_global.repeat(1, 1, feat_1.size(2))], 1)
        Q = self.mlp_2(feat_1)

        H = self.skip_transformer(cur_pcd, K_prev if K_prev is not None else Q, Q)

        feat_child = self.mlp_ps(H)
        feat_child = self.ps(feat_child)  # (B, 128, N_prev * up_factor)
        H_up = self.up_sampler(H)
        K_curr = self.mlp_delta_feature(torch.cat([feat_child, H_up], 1))

        delta = torch.tanh(self.mlp_delta(torch.relu(K_curr))) / self.radius**self.i  # (B, 3, N_prev * up_factor)
        pcd_child = self.up_sampler(cur_pcd)
        pcd_child = pcd_child + delta

        return pcd_child, K_curr, delta



class HyS3(nn.Module):
    def __init__(self, dim_feat=512, num_downs=[512, 128, 1], radius=1, up_factors=None):
        """
        Args:
            dim_feat: int, dimension of global feature
            num_pc: int
            num_p0: int
            radius: searching radius
            up_factors: list of int
        """
        super(HyS3, self).__init__()
        self.feat_extractor = FeatureExtractor(num_downs, out_dim=dim_feat)
        
        self.seed_mixer = SeedMixer(dim_feat=dim_feat, num_pc=num_downs[0])

        if up_factors is None:
            up_factors = [1]
        else:
            up_factors = [1] + up_factors
        uppers = []
        for i, factor in enumerate(up_factors):
            uppers.append(SPD(dim_feat=dim_feat, up_factor=factor, i=i, radius=radius))
        self.uppers = nn.ModuleList(uppers)

    def forward(self, point_cloud):
        """
        Args:
            point_cloud: (B, N, 3)
        """
        point_cloud = point_cloud.permute(0, 2, 1).contiguous()
        feat, compressed_xyzs = self.feat_extractor(point_cloud)
        down_pcd = point_cloud
        arr_pcd, deltas = [], []
        '''encode'''
        down_pcd, K_prev, delta = self.seed_mixer(feat, compressed_xyzs[0], None)
        arr_pcd.append(down_pcd.permute(0, 2, 1).contiguous())
        deltas.append(delta)
                
        '''decode'''
        K_prev = None
        new_pcd = arr_pcd[0].permute(0, 2, 1).contiguous()
        for i, upper in enumerate(self.uppers):
            new_pcd, K_prev, delta = upper(new_pcd, feat, K_prev) # SPD
            arr_pcd.append(new_pcd.permute(0, 2, 1).contiguous())
            deltas.append(delta)

        return arr_pcd, deltas
