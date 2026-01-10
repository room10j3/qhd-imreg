from functools import reduce
import time
import numpy as np
import torch

# __PLANCK = 1.054571817e-34
__PLANCK = 1

# Code allows using the Laplacian of the pseudo-spectral method or the tridiagonal
# Laplacian. The latter seems perform better.
class Qhd:
    def __init__(self, bits, fs, hs, a = None, b = None, pseudo_spectral=False) -> None:
        self.bits = bits
        self.fs = fs
        self.N = 2**bits
        self.hs = hs
        self.device = fs.device
        if a is None:
            self.a = default_A
        else:
            self.a = a
        if b is None:
            self.b = default_B
        else:
            self.b = b

        self.psi = torch.ones(fs.shape, dtype=torch.complex64, device=fs.device) / np.sqrt(fs.numel())
        self.kin = self.initialize_kinetic_operator(pseudo_spectral=pseudo_spectral)

    def initialize_kinetic_operator(self, pseudo_spectral=False) -> torch.Tensor:
        xs = []
        for k, s in enumerate(self.fs.shape):
            if pseudo_spectral:
                x = np.empty(s)
                i = np.arange(0, s // 2)
                x[i] = i**2
                x[i + s // 2] = (i - s // 2)**2
                x *= 4 * np.pi**2 / self.hs[k]**2 / s**2
            else:
                x = (1 - np.cos(np.linspace(0, 2*np.pi, s, endpoint=False))) / self.hs[k]**2
            xs.append(x)

        kin = reduce(np.add.outer, xs)
        return torch.from_numpy(kin).to(self.device)

    def step(self, j, dt):
        y = torch.exp(-1j * dt * self.b(j * dt) * self.fs) * self.psi
        y = torch.fft.ifftn(y)
        y *= torch.exp(-1j * dt * self.a(j * dt, dt) * self.kin)
        torch.fft.fftn(y, out=self.psi)

    def partial_loop(self, start: int, stop: int, dt, res, psi_dir):
        current = 0
        print(f"QHD Progress: {100 * current / (stop - start):.2f}%", end = '\r')
        t = time.perf_counter()
        for j in range(start, stop):
            self.step(j, dt)
            if psi_dir and ((j+1) % 10_000 == 0 or (j+1) in np.floor(np.array([0.1, 0.5, 1, 2, 5, 10]) / dt)):
                np.savez(f'{psi_dir}/bits{self.bits:02}_res{res}_j{j+1}.npz', self.psi.cpu().numpy())
            current += 1
            print(f"QHD Progress: {100 * current / (stop - start):.2f}%", end = '\r')
        t = time.perf_counter() - t
        mins, secs = divmod(t, 60)
        hours, mins = divmod(mins, 60)
        print(f"QHD Progress completed! Took {int(hours)}h {int(mins):02}mins {secs:02.2f}s")

def default_A(t, s):
    #eps = 1e-3
    return 2 / (s + t**3)

def default_B(t):
    return 2 * t**3

# Evaluates exp(-0.5*factor*laplacian)
def exp_laplacian(x, factor):
    y = torch.fft.ifftn(x)
    for i, s in enumerate(x.shape):
        diag = torch.exp(factor[i]*(1 - torch.cos(torch.linspace(0, 2*np.pi, s+1, device=y.device)[:-1])))
        j = y.ndim - i - 1
        # y *= diag[:, *(j*(None,))]
        y *= diag[(slice(None), ) + (j * (None,))]
    return torch.fft.fftn(y)

def schroedinger_step(j, dt, fs, h, psi):
    y = torch.exp(-1j * dt * default_B(j * dt) * fs / __PLANCK) * psi
    factor = -1j * __PLANCK * dt * default_A(j * dt, dt) / h**2
    return exp_laplacian(y, factor=factor)
