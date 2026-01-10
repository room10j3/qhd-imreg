import itertools
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from skimage.color import rgb2gray

from datasets import Dataset

torch.set_grad_enabled(False)
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# Code originally allowed batching of multiple registrations into one
# call. Turned out to be slower.
def rigid_transform(params, img, init_grid, omega, subdomain_middle=None):
    ti, tj, alpha = params

    param_shape = (ti.numel(), tj.numel(), alpha.numel())
    total = ti.numel() * tj.numel() * alpha.numel()

    t = torch.stack(torch.meshgrid(tj, ti, indexing='xy'), dim=-1).unsqueeze(2).expand(-1, -1, param_shape[2], 2).unsqueeze(-2).unsqueeze(-2)
    grid = init_grid.expand(*param_shape[:2], 1, -1, -1, 2)  - t

    c = torch.cos(alpha)
    s = torch.sin(alpha)
    v1 = torch.stack((c, s), dim=-1)
    v2 = torch.stack((-s, c), dim=-1)
    rot = torch.stack((v1, v2), dim=-1).reshape((1, 1, -1, 1, 1, 2, 2))#.expand(*param_shape, *img.shape, 2, 2)
    del t, s, c, v1, v2

    grid = grid.expand(-1, -1, param_shape[2], -1, -1, 2)
    grid = torch.einsum('...jk,...k->...j', rot, grid)

    if subdomain_middle is not None:
        middle = torch.tensor([(omega[3] - omega[2])/2, (omega[1] - omega[0])/2], device=grid.device)
        offset = subdomain_middle - middle
        grid += offset

    grid *= 2 / (omega[1::2] - omega[::2]).flip(-1)

    if len(img.shape) < 3:
        img_new = torch.nn.functional.grid_sample(
            img.expand(total, 1, -1, -1),
            grid.reshape(-1, *init_grid.shape[:2], 2),
            align_corners=True
        ).reshape(grid.shape[:-1])
    else:
        img_new = torch.nn.functional.grid_sample(
            img.permute(2, 0, 1).expand(total, -1, -1, -1),
            grid.reshape(-1, *init_grid.shape[:2], 2),
            align_corners=True
        ).permute(0, 2, 3, 1).reshape((*grid.shape[:-1], -1))

    return img_new

def ssd(im1, im2):
    return torch.sum((im1 - im2) ** 2, dim=(-2, -1))

def batching(batches, N):
    # How often do we need to half the batches?
    b = np.ceil(np.log2(batches))
    # Distribute halvings equally to all 3 parameters
    ti_size = int(np.ceil(N / 2 ** (b // 3)))
    tj_size = int(np.ceil(N / 2 ** ((b + 1) // 3)))
    alpha_size = int(np.ceil(N / 2 ** ((b + 2) // 3)))

    print(math.log2(batches))
    print(ti_size, tj_size, alpha_size)
    total = 2 ** b
    return total, ti_size, tj_size, alpha_size

def calculate_distances(img_data: Dataset, bits: int, dist_name: str):
    device = img_data.omega.device
    N = 2**bits
    ti, hi = np.linspace(img_data.param_domain[0][0], img_data.param_domain[0][1], N, retstep=True, dtype=np.float32)
    tj, hj = np.linspace(img_data.param_domain[1][0], img_data.param_domain[1][1], N, retstep=True, dtype=np.float32)
    alpha, halpha = np.linspace(img_data.param_domain[2][0], img_data.param_domain[2][1], N, endpoint=False, retstep=True, dtype=np.float32)
    param_grid = torch.from_numpy(np.array(np.meshgrid(ti, tj, alpha, indexing='ij')))

    # Currently only SSD implemented
    match dist_name:
        case 'ssd':
            dist = ssd
        case _:
            raise Exception(f"{dist_name} is not implemented.")

    path = img_data.get_result_distance_path(dist_name, bits)
    if os.path.exists(path):
        ssds = torch.from_numpy(np.load(path)['arr_0']).to(device)
    else:
        ssds = torch.zeros((len(ti), len(tj), len(alpha)), device=device)

        output_file = Path(path)
        output_file.parent.mkdir(exist_ok=True, parents=True)

        ti = torch.from_numpy(ti).to(device)
        tj = torch.from_numpy(tj).to(device)
        alpha = torch.from_numpy(alpha).to(device)

        # Code originally allowed batching of multiple registrations into one
        # call. Turned out to be slower.
        total, ti_size, tj_size, alpha_size = N**3, 1, 1, 1
        current = 0

        imr = torch.from_numpy(rgb2gray(img_data.imr_on_subdomain())).to(device)
        imt = torch.from_numpy(rgb2gray(img_data.imt)).to(device)

        t = time.perf_counter()
        print(f"{dist_name.upper()} Progress: {100 * current / total:.2f}%", end = '\r', file=sys.stderr)
        for i, j, k in itertools.product(range(0, N, ti_size), range(0, N, tj_size), range(0, N, alpha_size)):
            params = ti[i:i+ti_size], tj[j:j+tj_size], alpha[k:k+alpha_size]
            imt_t = rigid_transform(params, imt, img_data.init_grid, img_data.omega, subdomain_middle=img_data.subdomain_middle)
            ssds[i:i+ti_size, j:j+tj_size, k:k+alpha_size] = dist(imr, imt_t)
            current += 1
            print(f"{dist_name.upper()} Progress: {100 * current / total:.2f}%", end = '\r', file=sys.stderr)
        t = time.perf_counter() - t
        mins, secs = divmod(t, 60)
        hours, mins = divmod(mins, 60)
        print(f"Caluclating {dist_name.upper()}s completed! Took {int(hours)}h {int(mins):02}mins {secs:02.2f}s", file=sys.stderr)
        np.savez(path, ssds.cpu())

    h = np.array([hi, hj, halpha])

    return ssds, param_grid, h
