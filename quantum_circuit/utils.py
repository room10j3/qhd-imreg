import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
from pennylane.operation import Operation


def get_synthetic_image(n, K):
    image_background = 0 * np.ones((2**n, 2**n))
    image_background[0, 0] = 1

    image = np.zeros((2**n, 2**n))
    image[1:2**n-1, 1:3] = 1
    image[2**n-3:2**n-1, 3:2**n-1] = 1
    image[1:3, 2**n-3:2**n-1] = 1
    x, y = np.meshgrid(np.arange(2**n), np.arange(2**n))

    if n == 1:
        image[0, 0] = image[-1, -1] = 1
    else:
        image *= x * y + 5

    image /= np.max(image)
    image += image_background
    image /= np.max(image)


    # map image in [0,1] to integers in [0, 2^K - 1]
    maxv = 2**K - 1
    image = np.rint(np.clip(image, 0, 1) * maxv).astype(int)
    return image


def prepare_neqr_qnode(image, K, pos_wires, color_wires, hamamard=True):
    shape = image.shape
    side = shape[0]
    n = int(np.log2(side))
    # Prepare uniform superposition over all positions
    if hamamard:
        for w in pos_wires:
            qml.Hadamard(wires=w)
    # For each pixel, write its K-bit value into the color register via multi-controlled X
    for x in range(side):
        for y in range(side):
            val = image[x, y]
            x_bits = np.binary_repr(x, width=n)
            y_bits = np.binary_repr(y, width=n)
            bs_pos = [int(b) for b in x_bits + y_bits]
            bs_val = [int(b) for b in np.binary_repr(val, width=K)]

            qml.ctrl(qml.BasisState(bs_val, wires=color_wires), control=pos_wires, control_values=bs_pos)
    return

class BlockCyclicShift(Operation):
    """Cyclic shift of quantum register by blocks.

    Args:
        shift (int): number of blocks to rotate.
        wires (list[int]): list of wires (the register).
        direction (str): 'left' or 'right'
        block_size (int): number of qubits per block
    """
    num_params = 1
    num_wires = None
    par_domain = "A"

    def __init__(self, shift, wires, direction="left", block_size=1):
        self.direction = direction
        self.block_size = block_size
        super().__init__(shift, wires=wires)
    def decomposition(self):
        wires = list(self.wires)  # Convert to mutable list
        n = len(wires)
        b = self.block_size
        k = int(self.parameters[0])  # number of blocks to shift

        if n % b != 0:
            raise ValueError("Total number of wires must be divisible by block_size")

        num_blocks = n // b
        k = k % num_blocks  # ensure shift is within valid range

        if k == 0:
            return []

        # Step 1: Reshape wires into blocks
        blocks = [wires[i * b:(i + 1) * b] for i in range(num_blocks)]

        # Step 2: Compute new block order
        if self.direction == "right":
            new_blocks = blocks[k:] + blocks[:k]
        elif self.direction == "left":
            new_blocks = blocks[-k:] + blocks[:-k]
        else:
            raise ValueError("direction must be 'left' or 'right'")

        # Step 3: Apply SWAPs to reorder the blocks
        ops = []
        flat_original = sum(blocks, [])
        flat_target = sum(new_blocks, [])

        for i in range(n):
            if flat_original[i] != flat_target[i]:
                j = next(j for j in range(i + 1, n) if flat_original[j] == flat_target[i])
                ops.append(qml.SWAP(wires=[flat_original[i], flat_original[j]]))
                # Convert to list if it's still a Wires object
                flat_original = list(flat_original)
                flat_original[i], flat_original[j] = flat_original[j], flat_original[i]

        return ops


def ripple_increment(wires):
    n = len(wires)
    for j in range(1, n):
        qml.MultiControlledX(wires=wires[j-1:][::-1])
    qml.X(wires=wires[-1])
    
    
def ripple_decrement(wires):
    n = len(wires)
    for j in range(1, n):
        qml.MultiControlledX(wires=wires[j-1:][::-1], control_values=[0]*(len(wires[j-1:]) - 1))
    qml.X(wires=wires[-1])

# ---------- Adder ----------
def adder(wires_source, wires_target):
    n = len(wires_target)
    for i, x in enumerate(wires_source[::-1]):
        for _ in range(2**i):
            qml.ctrl(ripple_increment, control=x)(wires_target)


# ---------- two's complement negation ----------
def negate(wires):
    """In-place two's complement negation on register `wires`.
    Interprets `wires` as an n-bit integer and replaces it with -value mod 2^n.
    """
    n = len(wires)
    # bitwise NOT
    for w in wires:
        qml.PauliX(wires=w)
    # add +1
    ripple_increment(wires)

# ---------- x - y subtractor ----------
def subtract(wires_source, wires_target):
    negate(wires_target)
    adder(wires_source=wires_source, wires_target=wires_target)

def multiply_substract(wires_x, wires_y, wires_target):
    """Compute y = x^2"""
    n = len(wires_target)
    for i, x in enumerate(wires_x[::-1]):  # LSB first
        for j, y in enumerate(wires_y[::-1]):
            ctrl_wires = [x, y] if x != y else [x]
            for _ in range(2**(i+j)):
                qml.ctrl(ripple_decrement, control=ctrl_wires)(wires_target)


def square(wires_source, wires_target):
    """Compute y = x^2"""
    n = len(wires_target)
    for i, x in enumerate(wires_source[::-1]):  # LSB first
        for j, y in enumerate(wires_source[::-1]):
            ctrl_wires = [x, y] if x != y else [x]
            for _ in range(2**(i+j)):
                qml.ctrl(ripple_increment, control=ctrl_wires)(wires_target)

def multiplier(wires_x, wires_y, wires_target):
    """Compute z = x * y"""
    n = len(wires_target)
    # iterate over all pairs of bits (x_i, y_j)
    for i, x in enumerate(wires_x[::-1]):   # LSB first
        for j, y in enumerate(wires_y[::-1]):
            ctrl_wires = [x, y] if x != y else [x]
            for _ in range(2 ** (i+j)):
                qml.ctrl(ripple_increment, control=ctrl_wires)(wires_target)




def test_modules():

    # ---------- Device ----------
    n_qubits = 3
    dev = qml.device("default.qubit", wires=n_qubits + 2 * n_qubits + 1, shots=10)



    # ---------- Test adder ----------
    @qml.qnode(dev)
    def test_adder(x_bits, y_bits):
        # Prepare x
        for i, b in enumerate(x_bits):
            if b:
                qml.PauliX(wires=i)
        # Prepare y
        for i, b in enumerate(y_bits):
            if b:
                qml.PauliX(wires=n_qubits + i)
        wires_x = list(range(n_qubits))
        wires_y = list(range(n_qubits, n_qubits + n_qubits))
        adder(wires_x, wires_y)
        return qml.counts(wires=wires_y)


    # ---------- Test subtract ----------
    @qml.qnode(dev)
    def test_diff(x_bits, y_bits):
        # Prepare x
        for i, b in enumerate(x_bits):
            if b:
                qml.PauliX(wires=i)
        # Prepare y
        for i, b in enumerate(y_bits):
            if b:
                qml.PauliX(wires=n_qubits + i)
        wires_x = list(range(n_qubits))
        wires_y = list(range(n_qubits, n_qubits + n_qubits))
        subtract(wires_x, wires_y)
        return qml.counts(wires=wires_y)


    # ---------- Test square ----------
    @qml.qnode(dev)
    def test_square(x_bits):
        # Prepare x
        for i, b in enumerate(x_bits):
            if b:
                qml.PauliX(wires=i)
        wires_x = list(range(n_qubits))
        wires_y = list(range(n_qubits, n_qubits + 2 * n_qubits))
        square(wires_x, wires_y)
        return qml.counts(wires=wires_x + wires_y)


    # ---------- Test multiplier ----------
    dev = qml.device("default.qubit", wires=2 * n_qubits + 2 * n_qubits, shots=10)
    @qml.qnode(dev)
    def test_multiplier(x_bits, y_bits):
        # prepare x
        for i, b in enumerate(x_bits):
            if b:
                qml.PauliX(wires=i)

        # prepare y
        for j, b in enumerate(y_bits):
            if b:
                qml.PauliX(wires=n_qubits + j)

        # wire layout
        wires_x = list(range(n_qubits))
        wires_y = list(range(n_qubits, 2 * n_qubits))
        z_wires = list(range(2 * n_qubits, 2 * n_qubits + 2 * n_qubits))  # 2n qubits for product

        multiplier(wires_x, wires_y, z_wires)

        return qml.counts(wires=wires_x + wires_y + z_wires)


    # ----------------- Run all tests -----------------
    import itertools
    for x_bits, y_bits in itertools.product(itertools.product([0, 1], repeat=3),
                                            itertools.product([0, 1], repeat=3)):
        print(f'x_bits={x_bits}, y_bits={y_bits}')
        print("Adder result:", test_adder(x_bits, y_bits))
        print("Diff result:", test_diff(x_bits, y_bits))
        print("Square result:", test_square(x_bits))
        print("Multiplier result:", test_multiplier(x_bits, y_bits))
        print('---')


def test_neqr():
    n = 1  # image side = 2^n
    K = 1  # color bit depth (number of color qubits)
    shots = 20000  # more shots -> more reliable retrieval

    img = get_synthetic_image(n, K)

    # wires: 2n position, then K color
    num_pos = 2 * n
    pos_wires = list(range(num_pos))
    color_wires = list(range(num_pos, num_pos + K))
    all_wires = pos_wires + color_wires

    # finite-shot device so qml.counts works
    dev = qml.device("default.qubit", wires=all_wires, shots=shots)

    @qml.qnode(dev)
    def circuit():
        prepare_neqr_qnode(img, K, pos_wires, color_wires)
        # Make sure measurement wire order matches our parsing:
        return qml.counts(wires=all_wires)

    # if n <= 3:
    #     fig, ax = qml.draw_mpl(circuit)()
    #     plt.show()

    counts = circuit()  # dict: {"bitstring": count}

    # ---- retrieval from counts ----
    side = 2 ** n
    max_val = 2 ** K - 1
    # accumulate color hist per position, then take argmax
    img_int = np.zeros((side, side), dtype=int)

    for bitstring in counts:
        # bitstring is over all_wires in that exact order
        pos_bits = bitstring[:num_pos]
        col_bits = bitstring[num_pos:]

        x = int(pos_bits[:n], 2)
        y = int(pos_bits[n:], 2)
        color = int(col_bits, 2)

        img_int[x, y] = color

    retrieved = img_int.astype(float) / max_val  # scale back to [0,1]

    # ---- visualize ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Original synthetic image")
    axes[0].axis("off")
    axes[1].imshow(retrieved, cmap="gray")
    axes[1].set_title(f"NEQR retrieved (K={K}, shots={shots})")
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()


def test_block_shift():
    dev = qml.device("default.qubit", wires=6, shots=10)


    @qml.qnode(dev)
    def circuit(state, shit=1, direction="right", block_size=1):
        # Encode initial state (just for illustration)
        qml.BasisState(state, wires=[0, 1, 2, 3, 4, 5])

        # Print wire state before
        qml.Barrier(wires=[0, 1, 2, 3, 4, 5])

        # Apply BlockCyclicShift: block size = 2, shift = 1 block to the right
        BlockCyclicShift(shift=shit, wires=[0, 1, 2, 3, 4, 5], direction=direction, block_size=block_size)

        # Another barrier to indicate shift completed
        qml.Barrier(wires=[0, 1, 2, 3, 4, 5])

        # Measure in computational basis
        return qml.counts(wires=[0, 1, 2, 3, 4, 5])


    state = [1, 0, 1, 1, 0, 0]
    shit = 2
    direction = "right"
    block_size = 2

    # Run the circuit
    counts = circuit(state=state, shit=shit, direction=direction, block_size=block_size)

    # Show result
    print(counts)

# ------------------------ demo / usage ------------------------
if __name__ == "__main__":
    test_modules()
    # test_neqr()

