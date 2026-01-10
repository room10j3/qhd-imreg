import os

import torch
from skimage.io import imread
from skimage.util.dtype import img_as_float32

from PIL import Image

class Image:
    def __init__(self, dir, name, subdomain=None):
        self.dir = dir
        self.name = name
        self.subdomain = subdomain

class Dataset:
    def __init__(self, imr_spec: Image, imt_spec: Image, imr: torch.Tensor, imt: torch.Tensor, init_grid: torch.Tensor, param_domain, omega, init_omega, subdomain_middle=None):
        self.imr_spec = imr_spec
        self.imt_spec = imt_spec
        self.imr = imr
        self.imt = imt
        self.init_grid = init_grid
        self.param_domain= param_domain
        self.omega = omega
        self.init_omega = init_omega
        self.subdomain_middle = subdomain_middle

    def get_result_distance_path(self, dist_name, bits):
        imt = os.path.splitext(self.imt_spec.name)[0]
        imr = os.path.splitext(self.imr_spec.name)[0]
        return f'results/{self.imr_spec.dir}/{imt}-{imr}_{dist_name}_{bits:02}bit.npz'

    def get_psi_basename(self, dist_name):
        imt = os.path.splitext(self.imt_spec.name)[0]
        imr = os.path.splitext(self.imr_spec.name)[0]
        return f'results/{self.imr_spec.dir}/psi_{imt}-{imr}_{dist_name}'

    def to(self, device):
        subdomain_middle = self.subdomain_middle.to(device) if self.subdomain_middle is not None else None
        return Dataset(self.imr_spec, self.imt_spec, self.imr, self.imt, self.init_grid.to(device), self.param_domain, self.omega.to(device), self.init_omega, subdomain_middle=subdomain_middle)

    def imr_on_subdomain(self):
        dom = self.imr_spec.subdomain
        if dom is None:
            return self.imr
        else:
            return self.imr[dom[0]:dom[1], dom[2]:dom[3]]

    def imt_on_subdomain(self):
        dom = self.imt_spec.subdomain
        if dom is None:
            return self.imt
        else:
            return self.imt[dom[0]:dom[1], dom[2]:dom[3]]

def generate_dataset(imr_spec: Image, imt_spec: Image, param_domain, omega=None, device='cpu'):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if imr_spec.dir != imt_spec.dir:
        raise Exception('Both images must be contained in the same directory')

    imr_path = f'data/{imr_spec.dir}/{imr_spec.name}'
    imt_path = f'data/{imt_spec.dir}/{imt_spec.name}'

    Image.MAX_IMAGE_PIXELS = None
    imr = img_as_float32(imread(imr_path))
    imt = img_as_float32(imread(imt_path))

    if imr_spec.subdomain is not None:
        imr_shape = (imr_spec.subdomain[1] - imr_spec.subdomain[0], imr_spec.subdomain[3] - imr_spec.subdomain[2])
        if imr_spec.subdomain[0] < 0 or imr_spec.subdomain[2] < 0 or imr_spec.subdomain[1] > imr.shape[0] or imr_spec.subdomain[3] > imr.shape[1]:
            raise Exception(f'Subdomain of imr is too large: {imr.shape}, {imr_spec.subdomain}')
    else:
        imr_shape = imr.shape[:2]

    if imt_spec.subdomain is not None:
        imt_shape = (imt_spec.subdomain[1] - imt_spec.subdomain[0], imt_spec.subdomain[3] - imt_spec.subdomain[2])
        if imt_spec.subdomain[0] < 0 or imt_spec.subdomain[2] < 0 or imt_spec.subdomain[1] > imt.shape[0] or imt_spec.subdomain[3] > imt.shape[1]:
            raise Exception(f'Subdomain of imt is too large: {imt.shape}, {imt_spec.subdomain}')
    else:
        imt_shape = imt.shape[:2]

    if imr_shape != imt_shape:
        raise Exception('Images or their subdomains must have the same shape')

    if omega is None:
        m, n = imt.shape[:2]
        omega = torch.tensor([0, m, 0, n], device=device)
    if omega.shape != (4,):
        raise Exception('Omega must be a tensor of shape (4,)')

    if omega[0] >= omega[1] or omega[2] >= omega[3]:
        raise Exception('Omega = [a, b]×[c, d] must satisfy a<b and c<d')

    # omega = torch.tensor(omega, device=device)

    if imt_spec.subdomain is None:
        init_omega = omega
    else:
        # Take only the corresponding subsection on omega domain for the grid
        init_omega = (
            omega[0] + (omega[1] - omega[0]) * imt_spec.subdomain[0] / imt.shape[0],
            omega[0] + (omega[1] - omega[0]) * imt_spec.subdomain[1] / imt.shape[0],
            omega[2] + (omega[3] - omega[2]) * imt_spec.subdomain[2] / imt.shape[1],
            omega[2] + (omega[3] - omega[2]) * imt_spec.subdomain[3] / imt.shape[1],
        )

    y = torch.linspace(init_omega[0], init_omega[1], imt_shape[0], device=device)
    x = torch.linspace(init_omega[2], init_omega[3], imt_shape[1], device=device)
    init_grid = torch.stack(torch.meshgrid(x, y, indexing='xy'), dim=-1)
    # middle = torch.tensor([(omega[3] - omega[2])/2, (omega[1] - omega[0])/2], device=device)
    subdomain_middle = torch.tensor([init_omega[2] + (init_omega[3] - init_omega[2])/2, init_omega[0] + (init_omega[1] - init_omega[0])/2], device=device)
    # init_grid -= middle
    init_grid -= subdomain_middle

    return Dataset(imr_spec, imt_spec, imr, imt, init_grid, param_domain, omega, init_omega, subdomain_middle=subdomain_middle)

coad_17_S1 = Image('ANHIR/COAD_17/scale-25pc', 'S1.jpg', torch.tensor([8210, 8210 + 800, 4021, 4021 + 1200]))
coad_17_S2 = Image('ANHIR/COAD_17/scale-25pc', 'S2.jpg', torch.tensor([8403, 8403 + 800, 4682, 4682 + 1200]))
coad_17_S3 = Image('ANHIR/COAD_17/scale-25pc', 'S3.jpg', torch.tensor([8604, 8604 + 800, 4345, 4345 + 1200]))
coad_17_S5 = Image('ANHIR/COAD_17/scale-25pc', 'S5.jpg', torch.tensor([8226, 8226 + 800, 2050, 2050 + 1200]))

# called coad17a in paper
coad_17_S1_S5 = lambda: generate_dataset(coad_17_S1, coad_17_S5, ((-200, 200), (-300, 300), (-torch.pi, torch.pi)))
# called coad17b in paper
coad_17_S2_S3 = lambda: generate_dataset(coad_17_S2, coad_17_S3, ((-200, 200), (-300, 300), (-torch.pi, torch.pi)))

breast_5_ER   = Image('ANHIR/breast_5/scale-20pc', 'ER.jpg',   torch.tensor([8900, 8900 + 800, 6100, 6100 + 1300]))
breast_5_HER2 = Image('ANHIR/breast_5/scale-20pc', 'HER2.jpg', torch.tensor([3725, 3725 + 800, 3100, 3100 + 1300]))
breast_5_PR   = Image('ANHIR/breast_5/scale-20pc', 'PR.jpg',   torch.tensor([3875, 3875 + 800, 4850, 4850 + 1300]))
# HE not sensible for rigid transformation

# called breast5a in paper
breast_5_ER_HER2 = lambda: generate_dataset(breast_5_ER, breast_5_HER2, ((-200, 200), (-300, 300), (-torch.pi, torch.pi)))
# called breast5b in paper
breast_5_HER2_PR = lambda: generate_dataset(breast_5_HER2, breast_5_PR, ((-200, 200), (-300, 300), (-torch.pi, torch.pi)))

lung_CD31 = Image('ANHIR/lung-lesion_2/scale-25pc/', '29-041-Izd2-w35-CD31-3-les2.jpg', torch.tensor([1150, 1150 + 900, 4800, 4800 + 1400]))
lung_He   = Image('ANHIR/lung-lesion_2/scale-25pc/', '29-041-Izd2-w35-He-les2.jpg',     torch.tensor([1050, 1050 + 900, 4600, 4600 + 1400]))

lung_CD31_He = lambda: generate_dataset(lung_CD31, lung_He, ((-200, 200), (-300, 300), (-torch.pi, torch.pi)))

balloon3_1   = Image('DynamicScenes/balloon3/multiview_data2/00000900/image_distorted/', 'cam07.jpg',     torch.tensor([300, 300 + 700, 500, 500 + 1000]))
balloon3_2   = Image('DynamicScenes/balloon3/multiview_data2/00000900/image_distorted/', 'cam12.jpg',     torch.tensor([300, 300 + 700, 720, 720 + 1000]))
balloon3 = lambda: generate_dataset(balloon3_1, balloon3_2, ((-100, 100), (-200, 200), (-torch.pi, torch.pi)))

dynamicFace_1   = Image('DynamicScenes/dynamicFace/multiview_data/00000050/image_distorted', 'cam01.jpg',     torch.tensor([280, 280 + 800,   0,   0 + 800]))
dynamicFace_2   = Image('DynamicScenes/dynamicFace/multiview_data/00000050/image_distorted', 'cam02.jpg',     torch.tensor([240, 240 + 800, 300, 300 + 800]))

dynamicFace = lambda: generate_dataset(dynamicFace_1, dynamicFace_2, ((-150, 150), (-150, 150), (-torch.pi, torch.pi)))

playground_1   = Image('DynamicScenes/playground/multiview_data/00000130/image_distorted', 'cam01.jpg',     torch.tensor([275, 275 + 700, 850, 850 + 600]))
playground_2   = Image('DynamicScenes/playground/multiview_data/00000130/image_distorted', 'cam02.jpg',     torch.tensor([200, 200 + 700, 830, 830 + 600]))

playground = lambda: generate_dataset(playground_1, playground_2, ((-200, 200), (-100, 100), (-torch.pi, torch.pi)))

skating_1   = Image('DynamicScenes/skating/multiview_data/00001180/image_distorted', 'cam01.jpg',     torch.tensor([200, 200 + 700, 900, 900 + 700]))
skating_2   = Image('DynamicScenes/skating/multiview_data/00001180/image_distorted', 'cam05.jpg',     torch.tensor([200, 200 + 700, 900, 900 + 700]))

skating = lambda: generate_dataset(skating_1, skating_2, ((-100, 100), (-100, 100), (-torch.pi, torch.pi)))
