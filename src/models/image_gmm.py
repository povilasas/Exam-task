"""S-C: image transfer learning after Mueller et al. [6]; ResNet34 features + PCA + GMM (Eq. 4.5)."""
import numpy as np
import torch
from matplotlib import colormaps
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from .. import config as C

_NET = None
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def resnet():
    global _NET
    if _NET is None:
        import torchvision
        torch.manual_seed(0)
        w = getattr(torchvision.models.ResNet34_Weights, C.IMAGE_WEIGHTS) if C.IMAGE_WEIGHTS else None
        net = torchvision.models.resnet34(weights=w)
        net.fc = torch.nn.Identity()
        net.eval()
        _NET = net
    return _NET


def patches(X):
    """X: (clips, T, F) raw log-mel -> (clips, P, 64, F)."""
    return np.stack([X[:, p * C.PATCH_FRAMES:(p + 1) * C.PATCH_FRAMES] for p in range(C.PATCHES)], axis=1)


@torch.no_grad()
def features(X, lo, hi, batch=64):
    """Colour each patch (viridis), resize to 224x224, ImageNet-normalise, ResNet34 pool output (512)."""
    P = patches(X)
    n, p = P.shape[:2]
    imgs = np.clip((P.reshape(n * p, *P.shape[2:]) - lo) / (hi - lo), 0, 1)
    cmap = colormaps["viridis"]
    net = resnet()
    import os
    n_thr = torch.get_num_threads()
    torch.set_num_threads(os.cpu_count() or n_thr)
    out = []
    for k in range(0, len(imgs), batch):
        rgb = cmap(imgs[k:k + batch].transpose(0, 2, 1)[:, ::-1])[..., :3]   # bands as rows, low freq at bottom
        t = torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32)).permute(0, 3, 1, 2)
        t = torch.nn.functional.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
        out.append(net((t - IMNET_MEAN) / IMNET_STD).numpy())
    torch.set_num_threads(n_thr)
    return np.concatenate(out).reshape(n, p, -1)


class ImageGMM:
    def __init__(self, pca, components, covariance, seed):
        self.cfg = (pca, components, covariance)
        self.seed = seed

    def fit(self, F_train):
        Z = F_train.reshape(-1, F_train.shape[-1])
        k = min(self.cfg[0], Z.shape[0] - 1, Z.shape[1])
        self.pca = PCA(n_components=k, svd_solver="full").fit(Z)
        self.gmm = GaussianMixture(self.cfg[1], covariance_type=self.cfg[2], random_state=self.seed,
                                   reg_covar=1e-4, max_iter=300).fit(self.pca.transform(Z))
        return self

    def score(self, F):
        n, p, d = F.shape
        ll = self.gmm.score_samples(self.pca.transform(F.reshape(-1, d))).reshape(n, p)
        return -ll.mean(axis=1)
