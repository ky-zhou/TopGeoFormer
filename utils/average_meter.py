class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, items=None):
        self.items = items
        self.n_items = 1 if items is None else len(items)
        self.reset()

    def reset(self):
        self._val = [0] * self.n_items
        self._sum = [0] * self.n_items
        self._count = [0] * self.n_items

    def update(self, values):
        if type(values).__name__ == 'list':
            for idx, v in enumerate(values):
                self._val[idx] = v
                self._sum[idx] += v
                self._count[idx] += 1
        else:
            self._val[0] = values
            self._sum[0] += values
            self._count[0] += 1

    def val(self, idx=None):
        if idx is None:
            return self._val[0] if self.items is None else [self._val[i] for i in range(self.n_items)]
        else:
            return self._val[idx]

    def count(self, idx=None):
        if idx is None:
            return self._count[0] if self.items is None else [self._count[i] for i in range(self.n_items)]
        else:
            return self._count[idx]

    def avg(self, idx=None):
        if idx is None:
            return self._sum[0] / self._count[0] if self.items is None else [
                self._sum[i] / self._count[i] for i in range(self.n_items)
            ]
        else:
            return self._sum[idx] / self._count[idx]


from scipy.spatial import cKDTree
import numpy as np
def compute_iou(point_cloud1, point_cloud2, distance_threshold=1e-6):
    tree1 = cKDTree(point_cloud1)
    tree2 = cKDTree(point_cloud2)
    dists1, _ = tree2.query(point_cloud1, k=1)
    dists2, _ = tree1.query(point_cloud2, k=1)
    matches1 = dists1 < distance_threshold
    matches2 = dists2 < distance_threshold
    num_matches = np.sum(matches1) + np.sum(matches2)
    size1 = len(point_cloud1)
    size2 = len(point_cloud2)
    iou = num_matches / (size1 + size2 - num_matches)    
    return iou
