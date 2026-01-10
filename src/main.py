#!/usr/bin/env python

import argparse
import itertools
import math
import os
import time
from pathlib import Path

import qhd_numeric_simulation as qhd
import image_registration as imreg
import datasets

from scipy.ndimage import convolve

from matplotlib import pyplot as plt
import numpy as np
import torch

torch.set_grad_enabled(False)
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def qhd_loop(fs, r, res, bits, psi_dir, try_use_cache=False, cache=False):
    # psi_path = img_data.get_result_distance_path(f'psis_{dist_name}', bits)
    psi_path = f'{psi_dir}/bits{bits:02}_res{res}_j{r}.npz'

    res = 3_000
    dt = 1 / res

    h = 1 / (np.array(fs.shape) - 1)
    h = np.sqrt(h)

    state = qhd.Qhd(bits, fs, h)

    if os.path.exists(psi_path) and try_use_cache:
        psi = np.load(psi_path, allow_pickle=True)['arr_0']
    else:
        current = 0
        Path(psi_dir).mkdir(exist_ok=True, parents=True)

        print(f"QHD Progress: {100 * current / r:.2f}%", end = '\r')
        t = time.perf_counter()
        for j in range(1, r+1):
            state.step(j, dt)

            if cache and (j % 10_000 == 0 or j in np.floor(np.array([0.1, 0.5, 1, 2, 5, 10]) / dt)):
                np.savez(f'{psi_dir}/bits{bits:02}_res{res}_j{j}.npz', state.psi.cpu().numpy())
            current += 1
            print(f"QHD Progress: {100 * current / r:.2f}%", end = '\r')

        t = time.perf_counter() - t
        mins, secs = divmod(t, 60)
        hours, mins = divmod(mins, 60)
        print(f"QHD Progress completed! Took {int(hours)}h {int(mins):02}mins {secs:02.2f}s")

        psi = state.psi.cpu().numpy()
    return psi

def find_most_probable_in_neigh(probs, k):
    kernel = np.zeros((2*k - 1, 2*k - 1, 2*k - 1))
    mid = (k-1) * np.ones(3)
    for ind in np.ndindex(kernel.shape):
        if np.linalg.norm(np.array(ind) - mid, 1) < k:
            kernel[ind] = 1

    probs_neigh = convolve(probs, kernel, mode="wrap")


    sorted = np.argsort(probs_neigh.flatten())
    sols = []
    for ind in sorted[::-1]:
        _sol = np.unravel_index(ind, probs_neigh.shape)

        candidate = True
        for other in sols:
            # Exclude points that are too close
            if np.linalg.norm(np.array(other) - np.array(_sol), 1) < 5:
                candidate = False
                break

        if candidate:
            sols.append((*map(int, _sol),))


        if len(sols) > 4:
            break

    return probs_neigh, sols

def plot_imreg(img_data, name, params_true, params_calced, display, save_figs, with_groundtruth=False):
    imt_t = imreg.rigid_transform(params_calced, torch.from_numpy(img_data.imt), img_data.init_grid, img_data.omega, subdomain_middle=img_data.subdomain_middle).squeeze()

    _, ax = plt.subplots(1, 3 + with_groundtruth)
    for a in ax:
        a.axis('off')
    plt.tight_layout()

    extend = (img_data.init_omega[2], img_data.init_omega[3], img_data.init_omega[1], img_data.init_omega[0])

    # Reference Image
    ax[0].imshow(img_data.imr_on_subdomain(), cmap='grey', extent=extend, interpolation='none')
    # Template image
    ax[1].imshow(img_data.imt_on_subdomain(), cmap='grey', extent=extend, interpolation='none')
    # QHD solution
    ax[2].imshow(imt_t, cmap='grey', extent=extend, interpolation='none')
    if with_groundtruth:
        imt_true = imreg.rigid_transform(params_true, torch.from_numpy(img_data.imt), img_data.init_grid, img_data.omega, subdomain_middle=img_data.subdomain_middle).squeeze()
        # True solution
        ax[3].imshow(imt_true, cmap='grey', extent=extend, interpolation='none')

    # TODO: create figures directory

    if save_figs:
        output_file = Path(f"figures/{name}.pdf")
        if with_groundtruth:
            output_file = Path(f"figures/{name}_with_groundtruth.pdf")
        output_file.parent.mkdir(exist_ok=True, parents=True)
        plt.savefig(output_file, bbox_inches='tight')
    if display:
        plt.show()

def main(args):
    r = args.res if args.iterations is None else args.iterations

    img_data = None
    match args.testcase:
        case 'coad17a':
            img_data = datasets.coad_17_S1_S5()
        case 'coad17b':
            img_data = datasets.coad_17_S2_S3()
        case 'breast5a':
            img_data = datasets.breast_5_ER_HER2()
        case 'breast5b':
            img_data = datasets.breast_5_HER2_PR()
        case 'lung-lesion2':
            img_data = datasets.lung_CD31_He()
        case 'balloon3':
            img_data = datasets.balloon3()
        case 'playgnd':
            img_data = datasets.playground()
        case 'skating':
            img_data = datasets.skating()
        case _:
            raise Exception(f"{args.testcase} is not a valid testcase")

    print(f"Dist: {args.distance_measure}, Images: Ref: {img_data.imr_spec.name}, Temp: {img_data.imt_spec.name}")
    psi_dir = img_data.get_psi_basename(args.distance_measure)
    fs, grid, _ = imreg.calculate_distances(img_data.to(device), args.bits, args.distance_measure)

    if args.visualize_distances:
        if args.no_napari:
            raise Exception("Cannot visualize distances with option `--no-napari`, so ignore")
        else:
            import napari
            v = napari.Viewer()
            v.add_image(fs.cpu(), colormap='viridis', name="|psi|", contrast_limits=(fs.min().item(), fs.max().item()))
            napari.run()

    if args.only_calc_distances:
        return

    psi = qhd_loop(fs, r, args.res, args.bits, psi_dir)

    true_sol = np.unravel_index(torch.argmin(fs).item(), fs.shape)
    probs, sols = find_most_probable_in_neigh(np.abs(psi)**2, 5)


    print(f"True solution: {(*map(int, true_sol),)} Probability: {probs[true_sol]:.6f} Energy: {fs[true_sol].item():.2f}")
    for k, prefix in enumerate(["Most", "2nd most", "3rd most", "4th most", "5th most"]):
        print(f"{prefix} probable neigh: {sols[k]} Probability: {probs[sols[k]]:.6f} Energy: {fs[sols[k]].item():.2f}")

    if not args.no_display and not args.no_napari:
        import napari
        v = napari.Viewer()
        psi_max = np.unravel_index(np.argmax(np.abs(psi)), psi.shape)
        v.add_image(np.abs(psi), colormap='viridis', name="|psi|", contrast_limits=(0, abs(psi[psi_max])))
        napari.run()

    if not args.no_display or args.save_fig:
        params_calced = grid[(slice(None), ) + sols[0]]
        params_true = grid[(slice(None), ) + true_sol]
        plot_imreg(img_data, args.testcase, params_true, params_calced, not args.no_display, args.save_figs, with_groundtruth=args.plot_with_groundtruth)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--res", type=int, default=3_000)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--no-display", action='store_true')
    parser.add_argument("--no-napari", action='store_true')
    parser.add_argument("--save-figs", action='store_true')
    parser.add_argument("--plot-with-groundtruth", action='store_true')
    parser.add_argument("--distance-measure", choices=['ssd'], default='ssd')
    parser.add_argument("--only-calc-distances", action='store_true')
    parser.add_argument("--visualize-distances", action='store_true')
    all_cases = ['coad17a', 'coad17b', 'breast5a', 'breast5b', 'lung-lesion2', 'balloon3', 'playgnd', 'skating']
    parser.add_argument("testcase", choices=['everything'] + all_cases)

    args = parser.parse_args()

    if args.testcase == "everything":
        for case in all_cases:
            print("=========================================================")
            print("Testcase", case)
            args.testcase = case
            if case == 'balloon3':
                args.plot_with_groundtruth = True
            main(args)
    else:
        main(args)
