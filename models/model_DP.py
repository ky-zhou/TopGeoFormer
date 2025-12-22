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
        code, l1, grouped_xyz = self.feat_extractor(point_cloud)
        l_xyz, l_feat = l1
        x1 = self.mlp_1(torch.cat([l_feat, code.repeat((1, 1, l_xyz.size(2)))], 1))
        x2 = self.mlp_2(x1)
        x3 = self.mlp_3(torch.cat([x2, code.repeat((1, 1, x2.size(2)))], 1))  # (b, 128, 512)
        S = self.mlp_4(x3) # splitted feat
        H, knn_idx, top_xyz = self.ita(S, l_xyz, grouped_xyz)
        feat = self.mlp_stable(H)
        K_curr = self.mlp_delta_feature(torch.cat([feat, H], 1))
        delta = torch.tanh(self.mlp_delta(torch.relu(K_curr))) / self.radius**self.i  # (B, 3, N_prev * up_factor)
        pcd_stable = l_xyz + delta

        return pcd_stable, K_curr, delta, S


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

    def forward(self, point_cloud, phase='train'):
        """
        Args:
            point_cloud: (B, N, 3)
        """
        point_cloud = point_cloud.permute(0, 2, 1).contiguous()
        arr_pcd, deltas, Ks = [], [], []
        '''encode'''
        new_pcd, K_prev, delta, S = self.ToP_down(point_cloud)
        arr_pcd.append(new_pcd.permute(0, 2, 1).contiguous())
        deltas.append(delta.permute(0, 2, 1).contiguous())
        Ks.append(K_prev)

        return arr_pcd, deltas, Ks
