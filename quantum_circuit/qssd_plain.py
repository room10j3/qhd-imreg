import matplotlib.pyplot as plt
import scipy.sparse as sp
from tqdm import tqdm

from utils import *  # your NEQR functions


class QRigidRegistration:
    def __init__(self, m=2, n=2, K=2, step=1e-1, T=1.0, shots=32):
        """
        Quantum rigid registration with NEQR-based encoding for 2^m x 2^n images.

        Args:
            m (int): Number of qubits for rows (height = 2^m).
            n (int): Number of qubits for cols (width = 2^n).
            K (int): Number of qubits per pixel.
            step (float): Time step for QHD.
            T (float): Total evolution time.
            shots (int): Number of measurement shots.
        """
        self.m, self.n, self.K = m, n, K
        self.s, self.T = step, T

        self.all_wires = self._create_wire_list()
        self.num_wires = sum(len(w) for w in self.all_wires.values())

        self.dev = qml.device("default.qubit", wires=self.num_wires, shots=shots)

    # ----------------- Wire allocation -----------------
    def _create_wire_list(self):
        sizes = {
            'pos_f_wires': (2 ** self.m) * (2 ** self.n) * self.K,
            'pos_m_wires': (2 ** self.m) * (2 ** self.n) * self.K,
            'ssd_wires': 2 * self.K + 1,
            'tx_wires': self.n,
            'ty_wires': self.m,
        }

        wire_list = {}
        current = 0
        for key, size in sizes.items():
            wire_list[key] = list(range(current, current + size))
            current += size

        return wire_list

    # ----------------- Helpers -----------------
    def _get_row_col_wires(self, img_wires, flat=True):
        Nx, Ny = 2**self.n, 2**self.m
        pixels = [img_wires[i*self.K:(i+1)*self.K] for i in range(Nx*Ny)]
        if flat:
            row_wires = [sum(pixels[i*Nx:(i+1)*Nx], []) for i in range(Ny)]
            col_wires = [sum([pixels[i*Nx + j] for i in range(Ny)], []) for j in range(Nx)]
        else:
            row_wires = [pixels[i*Nx:(i+1)*Nx] for i in range(Ny)]
            col_wires = [[pixels[i*Nx + j] for i in range(Ny)] for j in range(Nx)]
        return row_wires, col_wires

    @staticmethod
    def _chunked_zip(list1, list2, block_size):
        for i in range(0, min(len(list1), len(list2)), block_size):
            yield list1[i:i + block_size], list2[i:i + block_size]

    def image_encoding(self, fixed_img, moving_img):
        f_basis, m_basis = [], []
        for f, m in zip(fixed_img.flatten(), moving_img.flatten()):
            f_basis.extend([int(c) for c in np.binary_repr(f, width=self.K)])
            m_basis.extend([int(c) for c in np.binary_repr(m, width=self.K)])
        qml.BasisState(f_basis, wires=self.all_wires['pos_f_wires'])
        qml.BasisState(m_basis, wires=self.all_wires['pos_m_wires'])

    # ----------------- Oracle & Diffusion -----------------
    def _oracle(self, bj, s):
        def sse():
            def se(pixel_f, pixel_m):
                square(wires_source=pixel_f, wires_target=self.all_wires['ssd_wires'])
                square(wires_source=pixel_m, wires_target=self.all_wires['ssd_wires'])
                multiply_substract(wires_x=pixel_f, wires_y=pixel_m, wires_target=self.all_wires['ssd_wires'])
                multiply_substract(wires_x=pixel_f, wires_y=pixel_m, wires_target=self.all_wires['ssd_wires'])

            for row_f, row_m in self._chunked_zip(self.all_wires['pos_f_wires'],
                                                  self.all_wires['pos_m_wires'],
                                                  self.K):
                se(row_f, row_m)

        def phase_oracle(wires):
            for i, wire in enumerate(wires[::-1]):
                qml.PhaseShift(-4 * bj * s * (2 ** i), wires=wire)

        qml.Barrier()
        sse()
        qml.Barrier()
        phase_oracle(self.all_wires['ssd_wires'])
        qml.Barrier()
        qml.adjoint(sse)()
        qml.Barrier()

    def _diffusion(self, aj, s):
        tx_wires, ty_wires = self.all_wires['tx_wires'], self.all_wires['ty_wires']
        Nx, Ny = 2**self.n, 2**self.m

        def lap1d(N):
            main, off = -2*np.ones(N), np.ones(N-1)
            A = sp.diags([off, main, off], [-1, 0, 1]).toarray()
            A[0, -1] = A[-1, 0] = 1
            return A

        Lx, _ = np.linalg.eigh(-lap1d(Nx)/2)
        Ly, _ = np.linalg.eigh(-lap1d(Ny)/2)

        diag_x = np.exp(-1j * s * aj * Lx)
        diag_y = np.exp(-1j * s * aj * Ly)

        qml.adjoint(qml.QFT)(wires=tx_wires)
        qml.DiagonalQubitUnitary(diag_x, wires=tx_wires)
        qml.QFT(wires=tx_wires)

        qml.adjoint(qml.QFT)(wires=ty_wires)
        qml.DiagonalQubitUnitary(diag_y, wires=ty_wires)
        qml.QFT(wires=ty_wires)

    # ----------------- Rigid Deformation -----------------
    def _rigid_deform(self):
        rows_m, cols_m = self._get_row_col_wires(self.all_wires['pos_m_wires'])
        for row_m in rows_m:
            for i, wire in enumerate(self.all_wires['tx_wires'][::-1]):
                qml.ctrl(BlockCyclicShift, control=wire)(
                    shift=2**i, wires=row_m, direction='right', block_size=self.K
                )
        for col_m in cols_m:
            for i, wire in enumerate(self.all_wires['ty_wires'][::-1]):
                qml.ctrl(BlockCyclicShift, control=wire)(
                    shift=2**i, wires=col_m, direction='right', block_size=self.K
                )

    # ----------------- Circuit -----------------
    def _circuit(self, fixed_img, moving_img):
        for w in self.all_wires['tx_wires'] + self.all_wires['ty_wires']:
            qml.Hadamard(wires=w)

        num_iter, t = int(self.T/self.s), 0
        for _ in tqdm(range(num_iter)):
            aj, bj = 2 / (self.s+t**3), 2 * t**3

            self.image_encoding(fixed_img, moving_img)
            self._rigid_deform()

            self._oracle(bj, self.s)

            qml.adjoint(self._rigid_deform)()
            qml.adjoint(self.image_encoding)(fixed_img, moving_img)

            self._diffusion(aj, self.s)

            qml.Snapshot(tag=f"Time step {round(t, 1)}", measurement=qml.probs(wires=self.all_wires['tx_wires'] + self.all_wires['ty_wires']))

            t += self.s

        return qml.counts(wires=self.all_wires['tx_wires'] + self.all_wires['ty_wires'] + self.all_wires['ssd_wires'])

    def run(self, fixed_img, moving_img):
        qnode = qml.QNode(lambda: self._circuit(fixed_img, moving_img), self.dev)
        qnode = qml.snapshots(qnode)
        return qnode()

if __name__ == "__main__":
    m, n, K = 1, 1, 1
    fixed = get_synthetic_image(n, K)
    moving = np.roll(fixed, shift=1, axis=0)
    # moving = np.roll(fixed, shift=1, axis=1)


    # fixed = np.array([[1, 0, 0, 1], [0, 1, 1, 0]])
    # moving = np.roll(fixed, shift=1, axis=0)
    # m, n, K = 1, 2, 1

    fig, ax = plt.subplots(1, 2)
    fig.set_size_inches(4, 2)
    ax[0].imshow(fixed)
    ax[1].imshow(moving)
    ax[0].set_title(r"Reference $R$")
    ax[1].set_title(r"Template $T$")
    ax[0].axis(False)
    ax[1].axis(False)
    plt.tight_layout()
    plt.savefig("inputs.pdf")
    plt.show()

    step = 1e-1
    T = 1.0
    shots = 32
    reg = QRigidRegistration(m=m, n=n, K=K, step=step, T=T, shots=shots)
    res = reg.run(fixed, moving)
    snapshots = {key: value for (key, value) in res.items() if 'step' in key}
    counts = res['execution_results']

    if step == 1:
        fig, ax = qml.draw_mpl(reg._circuit)(fixed, moving)
        plt.show()

    print("Counts:", counts)
    for k, v in counts.items():
        print(k, v)

    # Plot 4 snapshots in 1 row with correct bitstring mapping
    tx_qubits = len(reg.all_wires['tx_wires'])
    ty_qubits = len(reg.all_wires['ty_wires'])
    Nx, Ny = 2 ** tx_qubits, 2 ** ty_qubits

    selected_tags = [f"Time step {round(t, 1)}" for t in [0, 0.3, 0.6, 0.9]]

    fig = plt.figure(figsize=(18, 4))
    fontsize_labels = 14
    fontsize_ticks = 12
    fontsize_title = 16

    for i, tag in enumerate(selected_tags, 1):
        probs = snapshots[tag]

        # Initialize 2D array: rows = ty, cols = tx
        probs_2d = np.zeros((Ny, Nx))
        for idx, bitstring in enumerate([f"{i:0{tx_qubits + ty_qubits}b}" for i in range(len(probs))]):
            tx_val = int(bitstring[:tx_qubits] or '0', 2)
            ty_val = int(bitstring[tx_qubits:] or '0', 2)
            probs_2d[ty_val, tx_val] = probs[idx]

        ax = fig.add_subplot(1, 4, i, projection='3d')

        x, y = np.meshgrid(np.arange(Nx), np.arange(Ny))
        x = x.flatten()
        y = y.flatten()
        z = np.zeros_like(x)
        dx = dy = 0.5
        dz = probs_2d.flatten()

        ax.bar3d(x, y, z, dx, dy, dz, shade=True)

        ax.set_xlabel('tx', fontsize=fontsize_labels)
        ax.set_ylabel('ty', fontsize=fontsize_labels)
        ax.set_zlabel('Probability', fontsize=fontsize_labels)
        ax.set_title(f'{tag}', fontsize=fontsize_title)

        # Logical qubit ticks
        ax.set_xticks(np.arange(0, Nx, max(1, Nx // (2 ** tx_qubits))))
        ax.set_yticks(np.arange(0, Ny, max(1, Ny // (2 ** ty_qubits))))

        # Tick font size
        ax.tick_params(axis='x', labelsize=fontsize_ticks)
        ax.tick_params(axis='y', labelsize=fontsize_ticks)
        ax.tick_params(axis='z', labelsize=fontsize_ticks)

        # Z-axis ticks for probability
        ax.set_zticks([0, 0.25, 0.5, 1])

    plt.tight_layout()
    plt.savefig("tx_ty_snapshots.pdf")
    plt.show()
