import torch.nn as nn
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from torchvision.transforms.functional import rgb_to_grayscale
TRANS = -1.5

def euler2mat(angle):
    """Convert euler angles to rotation matrix.
     :param angle: [3] or [b, 3]
     :return
        rotmat: [3] or [b, 3, 3]
    source
    https://github.com/ClementPinard/SfmLearner-Pytorch/blob/master/inverse_warp.py
    """
    if len(angle.size()) == 1:
        x, y, z = angle[0], angle[1], angle[2]
        _dim = 0
        _view = [3, 3]
    elif len(angle.size()) == 2:
        b, _ = angle.size()
        x, y, z = angle[:, 0], angle[:, 1], angle[:, 2]
        _dim = 1
        _view = [b, 3, 3]

    else:
        assert False
    cosz = torch.cos(z)
    sinz = torch.sin(z)

    # zero = torch.zeros([b], requires_grad=False, device=angle.device)[0]
    # one = torch.ones([b], requires_grad=False, device=angle.device)[0]
    zero = z.detach()*0
    one = zero.detach()+1
    zmat = torch.stack([cosz, -sinz, zero,
                        sinz, cosz, zero,
                        zero, zero, one], dim=_dim).reshape(_view)
    cosy = torch.cos(y)
    siny = torch.sin(y)

    ymat = torch.stack([cosy, zero, siny,
                        zero, one, zero,
                        -siny, zero, cosy], dim=_dim).reshape(_view)

    cosx = torch.cos(x)
    sinx = torch.sin(x)

    xmat = torch.stack([one, zero, zero,
                        zero, cosx, -sinx,
                        zero, sinx, cosx], dim=_dim).reshape(_view)

    rot_mat = xmat @ ymat @ zmat
    # print(rot_mat)
    return rot_mat

class Realistic_Projection:
    def __init__(self, gpu='cuda:0'):
        _views = np.asarray([[[0, 0, np.pi / 2], [-0.5, -0.5, TRANS]]])
    def __init__(self, gpu='cuda:0'):
        _views = np.asarray([
            [[0 * np.pi / 2, 0, np.pi / 2], [-0.5, -0.5, TRANS]],
            [[1 * np.pi / 2, 0, np.pi / 2], [-0.5, -0.5, TRANS]],
            [[2 * np.pi / 2, 0, np.pi / 2], [-0.5, -0.5, TRANS]],
            [[3 * np.pi / 2, 0, np.pi / 2], [-0.5, -0.5, TRANS]],
            [[0 * np.pi / 2, 0, np.pi / 2], [-0.5, -0.5, TRANS]],
            [[1 * np.pi / 2, 0, np.pi / 2], [-0.5, -0.5, TRANS]],
            [[2 * np.pi / 2, 0, np.pi / 2], [-0.5, -0.5, TRANS]],
            [[3 * np.pi / 2, 0, np.pi / 2], [-0.5, -0.5, TRANS]],
            [[0, -np.pi / 2, np.pi / 2], [-0.5, -0.5, TRANS]],
            [[0, np.pi / 2, np.pi / 2], [-0.5, -0.5, TRANS]],
            ])
        
        # adding some bias to the view angle to reveal more surface
        _views2 = np.asarray([
            [[np.pi / 4, 0, 0], [-0.5, 0, TRANS]],
            [[np.pi / 4, 0, 0], [-0.5, 0, TRANS]],
            [[np.pi / 4, 0, 0], [-0.5, 0, TRANS]],
            [[np.pi / 4, 0, 0], [-0.5, 0, TRANS]],
            [[0, 0, 0], [-0.5, 0, TRANS]],
            [[0, 0, 0], [-0.5, 0, TRANS]],
            [[0, 0, 0], [-0.5, 0, TRANS]],
            [[0, 0, 0], [-0.5, 0, TRANS]],
            [[np.pi / 15, 0, 0], [-0.5, 0, TRANS]],
            [[np.pi / 15, 0, 0], [-0.5, 0, TRANS]],
            ])
        _views3 = np.asarray([
            [[0, np.pi / 9, 0], [-0.5, 0, TRANS]],
            [[0, np.pi / 9, 0], [-0.5, 0, TRANS]],
            [[0, np.pi / 9, 0], [-0.5, 0, TRANS]],
            [[0, np.pi / 9, 0], [-0.5, 0, TRANS]],
            [[0, np.pi / 9, 0], [-0.5, 0, TRANS]],
            [[0, np.pi / 9, 0], [-0.5, 0, TRANS]],
            [[0, np.pi / 9, 0], [-0.5, 0, TRANS]],
            [[0, np.pi / 9, 0], [-0.5, 0, TRANS]],
            [[0, np.pi / 15, 0], [-0.5, 0, TRANS]],
            [[0, np.pi / 15, 0], [-0.5, 0, TRANS]],
            ])

        self.num_views = 10
        self.device = torch.device(gpu)

        angle = torch.tensor(_views[:, 0, :]).float().to(self.device)
        self.rot_mat = euler2mat(angle).transpose(1, 2)
        angle2 = torch.tensor(_views2[:, 0, :]).float().to(self.device)
        self.rot_mat2 = euler2mat(angle2).transpose(1, 2)
        angle3 = torch.tensor(_views3[:, 0, :]).float().to(self.device)
        self.rot_mat3 = euler2mat(angle3).transpose(1, 2)

        self.translation = torch.tensor(_views[:, 1, :]).float().to(self.device)
        self.translation = self.translation.unsqueeze(1)
        print(f'view translation {self.rot_mat.shape, self.translation.shape}')
         
    @staticmethod
    def point_transform(points, rot_mat, rot_mat2, rot_mat3, translation):
        """
        :param points: [batch, num_points, 3]
        :param rot_mat: [batch, 3]
        :param translation: [batch, 1, 3]
        :return:
        """
        rot_mat = rot_mat.to(points.device)
        rot_mat2 = rot_mat2.to(points.device)
        translation = translation.to(points.device)
        points = torch.matmul(points, rot_mat)
        points = torch.matmul(points, rot_mat2)
        points = torch.matmul(points, rot_mat3)
        points = points - translation
        return points

    def get_img(self, points, colors, image_size, fov=90, camera_distance=1.5):
        """Get images from point cloud.
        Args:
            points (torch.tensor): of size [B, num_points, 3]
            colors: of size [B, num_points, 3]
        Returns:
            img (torch.tensor): of size [B * self.num_views, resolution, resolution]
            is_seen (torch.tensor, bool): of size [B * self.num_views, num_points, 1], if the point can be seen in each view
            point_loc_in_img (torch.tensor): of size [B * self.num_views, num_points, 2], point location in each view
        """
        b, n, _ = points.shape
        v = self.translation.shape[0]
        self._points = self.point_transform(
            # points=torch.repeat_interleave(points, v, dim=0),
            points=points,
            rot_mat=self.rot_mat,
            rot_mat2=self.rot_mat2,
            rot_mat3=self.rot_mat3,
            translation=self.translation)#.squeeze(0)
        # print(f'get_img 1 after transform {self._points.shape}') # view, n, 3
        
        # Projection
        h, w = image_size
        f = (0.5 * w / torch.tan(torch.tensor(fov / 2 * (torch.pi / 180.0)))) * camera_distance  # Focal length
        proj_xyz = self._points / (self._points[:, :, 2:] + 1e-5)  # Perspective divide
        proj_xyz[:, :, 0] = (proj_xyz[:, :, 0] * f + w / 2).clamp(0, w - 1)
        proj_xyz[:, :, 1] = (proj_xyz[:, :, 1] * f + h / 2).clamp(0, h - 1) # with batch dim
        # print(f'get_img 2 after projection {proj_xyz.shape}')
        
        # loop format
        images = torch.zeros((v, 3, h, w), dtype=torch.float32).cuda()

        # for view_idx in range(v): # with batch(view)
        #     image = torch.zeros((3, h, w), dtype=torch.float32).cuda()
        #     proj_coords = proj_xyz[view_idx, :, :2].long()  # Discretize to pixel indices
        #     color = colors[0, ...] # input color size 1,n,3
        #     for i in range(n):
        #         x, y = proj_coords[i]
        #         image[:, y, x] = color[i]  # Assign RGB values
        #     # print(f'get_img 4 image {image.shape}')
        #     # image = torch.nn.functional.interpolate(image, size=(3, h, w), mode='bilinear', align_corners=True)         
        #     images[view_idx] = image

        # tensor format
        proj_coords = proj_xyz[:, :, :2].long()

        # Repeat colors for all views (v, n, 3)
        colors_expanded = colors.expand(v, -1, -1)  # Ensure shape is (v, n, 3)

        # Flatten indices and colors for efficient assignment
        batch_indices = torch.arange(v, device="cuda").unsqueeze(1).expand(-1, proj_coords.shape[1]).flatten()  # (v * n)
        x_coords = proj_coords[:, :, 0].flatten()  # (v * n)
        y_coords = proj_coords[:, :, 1].flatten()  # (v * n)
        colors_flat = colors_expanded.flatten(0, 1)  # (v * n, 3)

        # Filter valid coordinates within image boundaries
        valid_mask = (x_coords >= 0) & (x_coords < w) & (y_coords >= 0) & (y_coords < h)
        batch_indices = batch_indices[valid_mask]
        x_coords = x_coords[valid_mask]
        y_coords = y_coords[valid_mask]
        colors_flat = colors_flat[valid_mask]
        # Assign colors to image tensor
        # images[batch_indices, :, y_coords, x_coords] = colors_flat.view(-1, 3)
        # Blur the pixels
        patch_size = 2  # Example size
        for dx in range(-patch_size // 2, patch_size // 2 + 1):
            for dy in range(-patch_size // 2, patch_size // 2 + 1):
                x = (x_coords + dx).clamp(0, w - 1)
                y = (y_coords + dy).clamp(0, h - 1)
                images[batch_indices, :, y, x] = colors_flat.view(-1, 3)
        # other        
        # images = torch.nn.functional.interpolate(images, size=(h, w), mode='bilinear', align_corners=False)         
        # Generate is_seen and point_loc_in_img
        # is_seen = (projected_points[:, 0, :] >= 0) & (projected_points[:, 0, :] < width) & \
        #           (projected_points[:, 1, :] >= 0) & (projected_points[:, 1, :] < height)
        # point_loc_in_img = torch.stack([u, v], dim=2)  # (B * V, num_points, 2)

        return images
    
    def hough_voting(self, images, theta_resolution=180, rho_resolution=1, threshold=50):
        """
        Perform Hough voting on projected images using PyTorch (batched version).

        Args:
            images (torch.Tensor): [V, 1, H, W] Grayscale projected images.
            theta_resolution (int): Number of angles to discretize theta (default: 180).
            rho_resolution (int): Discretization step for rho (default: 1).
            threshold (int): Minimum votes to consider a line (default: 50).

        Returns:
            torch.Tensor: Hough-voted maps of shape [V, H, W].
        """
        print(f'hough_voting images {images.shape}')
        V, _, H, W = images.shape
        diagonal = int(torch.sqrt(torch.tensor(H**2 + W**2)))  # Maximum possible rho
        rhos = torch.arange(-diagonal, diagonal + 1, rho_resolution, device=images.device)
        thetas = torch.linspace(0, torch.pi, steps=theta_resolution, device=images.device)

        # Initialize accumulator
        accumulator = torch.zeros((V, len(rhos), len(thetas)), device=images.device)

        # Edge detection
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=images.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=images.device).view(1, 1, 3, 3)
        grad_x = F.conv2d(images, sobel_x, padding=1)
        grad_y = F.conv2d(images, sobel_y, padding=1)
        edges = torch.sqrt(grad_x**2 + grad_y**2) > 0.1  # Threshold edges

        # Get edge coordinates
        edge_coords = torch.nonzero(edges, as_tuple=False)  # [E, 4] (view, channel, y, x)
        if edge_coords.shape[0] == 0:
            # If no edges are found, return empty maps
            return torch.zeros_like(images)

        # Compute rho for all edge points and thetas
        edge_y = edge_coords[:, 2].float()  # Y-coordinates of edges
        edge_x = edge_coords[:, 3].float()  # X-coordinates of edges
        edge_v = edge_coords[:, 0]          # View indices

        # Expand theta for batch computation
        cos_t = torch.cos(thetas).view(1, -1)  # [1, theta_resolution]
        sin_t = torch.sin(thetas).view(1, -1)  # [1, theta_resolution]

        # Compute rho values for all edges and thetas
        rho_values = (edge_x.unsqueeze(1) * cos_t + edge_y.unsqueeze(1) * sin_t)  # [E, theta_resolution]
        rho_indices = torch.round((rho_values + diagonal) / rho_resolution).long()  # Map rho to indices
        valid_rho_mask = (rho_indices >= 0) & (rho_indices < len(rhos))  # Ensure rho indices are valid

        # Accumulate votes
        for i in range(edge_coords.shape[0]):
            v = edge_v[i]
            valid_theta = valid_rho_mask[i]
            accumulator[v, rho_indices[i, valid_theta], valid_theta] += 1

        # Extract lines from accumulator
        hough_voted_maps = torch.zeros_like(images)
        for v in range(V):
            votes = accumulator[v]
            lines = torch.nonzero(votes > threshold, as_tuple=False)  # [L, 2] (rho_idx, theta_idx)
            for rho_idx, theta_idx in lines:
                rho = rhos[rho_idx]
                theta = thetas[theta_idx]
                for x in range(W):
                    y = int((rho - x * torch.cos(theta)) / (torch.sin(theta) + 1e-5))
                    if 0 <= y < H:
                        hough_voted_maps[v, 0, y, x] = 1  # Mark the line

        return hough_voted_maps

    def get_img_with_hough(self, points, colors, image_size):
        """
        Generate projected images with Hough voting.

        Args:
            points (torch.Tensor): [B, num_points, 3] 3D points.
            colors (torch.Tensor): [B, num_points, 3] RGB colors.
            image_size (tuple): Image resolution (H, W).

        Returns:
            torch.Tensor: Projected images with Hough voting.
        """
        # Generate projected grayscale images
        images = self.get_img(points, colors, image_size)  # [V, 3, H, W]
        grayscale_images = 0.299 * images[:, 0:1, :, :] + 0.587 * images[:, 1:2, :, :] + 0.114 * images[:, 2:3, :, :]  # Convert to grayscale
        print(f'get_img_with_hough grayscale_images {grayscale_images.shape}')

        # Apply Hough voting
        hough_voted_maps = self.hough_voting(grayscale_images)  # [V, 1, H, W]

        return hough_voted_maps

    def morphological_closing_rgb(self, images, kernel_size=3, iterations=1):
        """
        Perform morphological closing (dilation followed by erosion) on RGB images to close gaps.

        Args:
            images (torch.Tensor): [V, 3, H, W] RGB images.
            kernel_size (int): Size of the structuring element (default: 3).
            iterations (int): Number of times to apply the operation (default: 1).

        Returns:
            torch.Tensor: RGB images with gaps closed.
        """
        V, C, H, W = images.shape
        kernel = torch.ones((C, 1, kernel_size, kernel_size), device=images.device)  # Expand kernel for RGB
        for _ in range(iterations):
            # Perform dilation followed by erosion
            dilated = F.conv2d(images, kernel, padding=kernel_size // 2, groups=C)
            images = F.conv2d(dilated, kernel, padding=kernel_size // 2, groups=C).clamp(0, 1)
        return images

    def gaussian_blur_rgb(self, images, kernel_size=5, sigma=1.0):
        """
        Apply Gaussian blur to smooth and fill gaps in RGB images.

        Args:
            images (torch.Tensor): [V, 3, H, W] RGB images.
            kernel_size (int): Size of the Gaussian kernel (default: 5).
            sigma (float): Standard deviation of the Gaussian kernel (default: 1.0).

        Returns:
            torch.Tensor: Blurred RGB images.
        """
        # Generate Gaussian kernel
        coords = torch.arange(kernel_size, dtype=torch.float32, device=images.device) - (kernel_size - 1) / 2
        kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
        kernel_1d /= kernel_1d.sum()
        kernel_2d = kernel_1d[:, None] @ kernel_1d[None, :]  # 2D Gaussian kernel
        kernel_2d = kernel_2d.view(1, 1, kernel_size, kernel_size).repeat(images.shape[1], 1, 1, 1)  # For all channels

        # Apply Gaussian blur
        blurred_images = F.conv2d(images, kernel_2d, padding=kernel_size // 2, groups=images.shape[1])
        return blurred_images

    def inpainting_rgb(self, images, iterations=10):
        """
        Perform basic inpainting to fill gaps in RGB images by averaging neighboring pixels.

        Args:
            images (torch.Tensor): [V, 3, H, W] RGB images.
            iterations (int): Number of inpainting iterations (default: 10).

        Returns:
            torch.Tensor: Inpainted RGB images.
        """
        mask = (images > 0).float()  # Binary mask of known pixels
        for _ in range(iterations):
            blurred = F.avg_pool2d(images, kernel_size=3, stride=1, padding=1)  # Average neighbors
            images = mask * images + (1 - mask) * blurred  # Replace gaps with averages
        return images
