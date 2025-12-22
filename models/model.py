import torch
import torch.nn as nn
from models.utils import PointNet_SA_Module_KNN, MLP_Res, MLP_CONV, UpPreservingAttention, InterTwiningAttention, get_nearest_index, indexing_neighbor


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

        l1_xyz, l1_points, idx1, grouped_xyz = self.sa_module_1(l0_xyz, l0_points)  # (B, 3, 512), (B, 128, 512)
        l2_xyz, l2_points, idx2, _ = self.sa_module_2(l1_xyz, l1_points)  # (B, 3, 128), (B, 256, 512)
        l3_xyz, l3_points = self.sa_module_3(l2_xyz, l2_points)  # (B, 3, 1), (B, out_dim, 1)

        return l3_points, [l1_xyz, l1_points], grouped_xyz


class Preserving_Down(nn.Module):
    def __init__(self, dim_feat=512, num_downs=512, i=0, radius=1):
        super(Preserving_Down, self).__init__()
        self.num_pc = num_downs[0]
        self.i = i
        self.radius = radius
        self.feat_extractor = FeatureExtractor(num_downs, out_dim=dim_feat)
        self.mlp_1 = MLP_Res(in_dim=dim_feat + dim_feat//4, hidden_dim=128, out_dim=128)
        self.mlp_2 = MLP_Res(in_dim=128, hidden_dim=64, out_dim=128)
        self.mlp_3 = MLP_Res(in_dim=dim_feat + 128, hidden_dim=128, out_dim=128)
        self.mlp_4 = MLP_Res(in_dim=128, hidden_dim=64, out_dim=128)
        self.ita = InterTwiningAttention(128, 64)
        self.mlp_stable = MLP_CONV(in_channel=128, layer_dims=[64, 32])
        self.mlp_delta_feature = MLP_Res(in_dim=160, hidden_dim=128, out_dim=128)
        self.mlp_delta = MLP_CONV(128, [64, 3])

    def forward(self, point_cloud):
        """
        Args:
            feat: Tensor (b, dim_feat, 1)
        Returns:
            coord: Tensor, seed point cloud, (B, 3, N)
            points: Tensor, seed point cloud, (B, dim_feat, N)
        """
        # print(f'SeedMixer K_prev: {K_prev.shape}')
        code, l1, grouped_xyz = self.feat_extractor(point_cloud)
        l_xyz, l_feat = l1
        x1 = self.mlp_1(torch.cat([l_feat, code.repeat((1, 1, l_xyz.size(2)))], 1))
        x2 = self.mlp_2(x1)
        x3 = self.mlp_3(torch.cat([x2, code.repeat((1, 1, x2.size(2)))], 1))  # (b, 128, 512)
        S = self.mlp_4(x3) # splitted feat
        H, knn_idx, top_xyz = self.ita(S, l_xyz, grouped_xyz)
        # print(f'SeedMixer H: {H.shape}') # B,C,N_sampled
        feat = self.mlp_stable(H)
        # print(f'SeedMixer feat: {feat.shape}')
        K_curr = self.mlp_delta_feature(torch.cat([feat, H], 1))
        # print(f'SeedMixer K_curr: {K_curr.shape}')
        delta = torch.tanh(self.mlp_delta(torch.relu(K_curr))) / self.radius**self.i  # (B, 3, N_prev * up_factor)
        pcd_stable = l_xyz + delta
        # print(f'SeedMixer K_next: {K_next.shape}')
        # print(f'SeedMixer coord: {coord.shape}')

        return pcd_stable, K_curr, delta, S


class Preserving_Up(nn.Module):
    def __init__(self, dim, seed_dim, up_factor=2, i=0, radius=1):
        """Snowflake Point Deconvolution"""
        super(Preserving_Up, self).__init__()
        self.i = i
        self.up_factor = up_factor
        self.radius = radius
        self.mlp_1 = MLP_CONV(in_channel=3, layer_dims=[64, 128])
        self.mlp_2 = MLP_CONV(in_channel=128 * 2 + seed_dim, layer_dims=[256, 128])
        # self.mlp_3 = MLP_Res(in_dim=128*2, hidden_dim=128, out_dim=128)

        self.ita = InterTwiningAttention(128, 64)
        # self.uptransformer1 = UpPreservingAttention(dim, dim=64, up_factor=1, use_upfeat=True)
        self.uptransformer = UpPreservingAttention(dim, dim=64, up_factor=up_factor, use_upfeat=True)

        # self.mlp_ps = MLP_CONV(in_channel=128, layer_dims=[64, 32])

        self.upsample = nn.Upsample(scale_factor=up_factor)
        self.mlp_delta_feature = MLP_Res(in_dim=128*2, hidden_dim=128, out_dim=128)

        self.mlp_delta = MLP_CONV(in_channel=128, layer_dims=[64, 3])

    def forward(self, pcd_prev, K_prev):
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
        # seed, seed_feat = l2
        # Collect seedfeature
        # three interpolate
        idx, dis = get_nearest_index(pcd_prev, pcd_prev, k=3, return_dis=True) # (B, N_prev, 3), (B, N_prev, 3)
        dist_recip = 1.0 / (dis + 1e-8)
        norm = torch.sum(dist_recip, dim=2, keepdim=True) # (B, N_prev, 1)
        weight = dist_recip / norm # (B, N_prev, 3)
        # feat_upsample = torch.sum(indexing_neighbor(seed_feat, idx), dim=-1) # (B, seed_dim, N_prev)
        # print(f'UPlayer 1: {pcd_prev.shape, seed_feat.shape, K_prev.shape}')
        feat_1 = self.mlp_1(pcd_prev)
        feat_upsample = torch.sum(indexing_neighbor(feat_1, idx) * weight.unsqueeze(1), dim=-1) # (B, seed_dim, N_prev)
        feat_1 = torch.cat([feat_1,
                            torch.max(feat_1, 2, keepdim=True)[0].repeat((1, 1, feat_1.size(2))),
                            feat_upsample], 1)
        Q = self.mlp_2(feat_1)
        # S = self.mlp_3(torch.cat([S, Q], 1)) if phase=='train' else Q

        H, knn_idx, top_xyz = self.ita(Q, pcd_prev, grouped_xyz=None)
        # H2 = self.uptransformer1(K_prev if K_prev is not None else Q, Q, knn_idx, top_xyz, feat_upsample)
        feat_child = self.uptransformer(K_prev if K_prev is not None else H, H, knn_idx, top_xyz, feat_upsample)
        # feat_child = self.uptransformer2(pcd_prev, K_prev, H, knn_idx, top_xyz)
        # print(f'UPlayer 1: {H.shape, feat_child.shape, feat_upsample.shape}')

        H_up = self.upsample(H)
        # H_up2 = self.upsample(H2)
        # H_up2 = self.upsample(H)
        K_curr = self.mlp_delta_feature(torch.cat([feat_child, H_up], 1))
        # K_curr = self.mlp_delta_feature(torch.cat([feat_child, H_up2], 1))

        delta = torch.tanh(self.mlp_delta(torch.relu(K_curr))) / self.radius**self.i  # (B, 3, N_prev * up_factor)
        pcd_child = self.upsample(pcd_prev)
        pcd_child = pcd_child + delta

        return pcd_child, K_curr, delta


class TopGeoFormer(nn.Module):
    def __init__(self, dim_feat=512, num_downs=[512, 128, 1], radius=1, up_factors=[2]):
        """
        Args:
            dim_feat: int, dimension of global feature
            num_downs: list of int, downsampling point number
            radius: searching radius
            up_factors: list of int
        """
        super(TopGeoFormer, self).__init__()
        self.ToP_down = Preserving_Down(dim_feat, num_downs)
        ToP_Ups = []
        for i, factor in enumerate(up_factors):
            ToP_Ups.append(Preserving_Up(128, 128, up_factor=factor, i=i, radius=radius))
        # ToP_Ups.append(Preserving_Up(128, 256, up_factor=up_factors[0], i=0, radius=radius))
        # ToP_Ups.append(Preserving_Up(128, 128, up_factor=up_factors[1], i=1, radius=radius))
        self.ToP_Ups = nn.ModuleList(ToP_Ups)

    def forward(self, point_cloud, phase='train'):
        """
        Args:
            point_cloud: (B, N, 3)
        """
        point_cloud = point_cloud.permute(0, 2, 1).contiguous()
        arr_pcd, deltas, Ks = [], [], []
        '''encode'''
        new_pcd, K_prev, delta, S = self.ToP_down(point_cloud)
        # l2 = [new_pcd, K_prev]
        arr_pcd.append(new_pcd.permute(0, 2, 1).contiguous())
        deltas.append(delta.permute(0, 2, 1).contiguous())
        Ks.append(K_prev)
        K_prev = None
        # print(f'SeedMixer K_prev: {K_prev.shape}')
                
        '''decode'''
        # print(-1, compressed_xyzs[-1].shape)
        for i, ToP_Up in enumerate(self.ToP_Ups):
            # new_pcd, K_prev, delta, S = ToP_Up(new_pcd, ls[-1-i], S, K_prev) # SPD
            new_pcd, K_prev, delta = ToP_Up(new_pcd, K_prev) # SPD
            # l2 = [new_pcd, K_prev]
            arr_pcd.append(new_pcd.permute(0, 2, 1).contiguous())
            deltas.append(delta.permute(0, 2, 1).contiguous())
            Ks.append(K_prev)

        return arr_pcd, deltas, Ks
