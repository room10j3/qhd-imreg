import math
import numpy as onp
from utils import *  # assuming you have this
import math

import numpy as onp

from utils import *  # assuming you have this


# ----------------- helpers -----------------
def int_to_bits_list(x, width):
    return [int(b) for b in format(x, f"0{width}b")]  # MSB..LSB

def apply_address(controls, pattern_bits):
    """Pre-flip controls so they activate on pattern_bits instead of all-ones."""
    zeros = [i for i, b in enumerate(pattern_bits) if b == 0]
    for i in zeros:
        qml.PauliX(wires=controls[i])
    return zeros

def undo_address(controls, flipped):
    for i in flipped:
        qml.PauliX(wires=controls[i])

# ----------------- simplified classical ADD -----------------
def ADD(acc_wires, value_int):
    """Classical accumulation for simulation purposes."""
    # Store in a classical global variable
    global ACC
    ACC += value_int

# ----------------- SE module -----------------
def SE_module_LUT(pos_f_bits, pos_m_bits, pos_f_wires, pos_m_wires,
                  pix_f_val, pix_m_val, acc_wires, K):
    # Address fixed and moving positions (just for simulation)
    flipped_pf = apply_address(pos_f_wires, pos_f_bits)
    flipped_pm = apply_address(pos_m_wires, pos_m_bits)

    # Compute difference squared
    diff = pix_f_val - pix_m_val
    s = diff**2

    # Add to accumulator
    ADD(acc_wires, s)

    # Undo position flips
    undo_address(pos_m_wires, flipped_pm)
    undo_address(pos_f_wires, flipped_pf)

# ----------------- top-level SSD circuit -----------------
def inline_ssd_neqr_lut(fixed_img, moving_img, n=2, K=2):
    side = 2**n
    assert fixed_img.shape == (side, side)
    assert moving_img.shape == (side, side)

    # bit widths
    Vmax = 2**K - 1
    B_A = math.ceil(math.log2(side*side*(Vmax**2)+1))  # accumulator bits

    # wires
    pos_f_wires = list(range(0, 2*n))
    pos_m_wires = list(range(2*n, 4*n))
    acc_wires = list(range(4*n, 4*n + B_A))

    # classical pixel values
    pix_f = onp.rint(onp.clip(fixed_img, 0, 1)*Vmax).astype(int)
    pix_m = onp.rint(onp.clip(moving_img, 0, 1)*Vmax).astype(int)

    # initialize global accumulator
    global ACC
    ACC = 0

    # For each pixel, accumulate SSD
    for x in range(side):
        for y in range(side):
            pos_f_bits = int_to_bits_list(x, n) + int_to_bits_list(y, n)
            pos_m_bits = int_to_bits_list(x, n) + int_to_bits_list(y, n)
            SE_module_LUT(pos_f_bits, pos_m_bits,
                          pos_f_wires, pos_m_wires,
                          pix_f[x,y], pix_m[x,y],
                          acc_wires, K)

    # classical SSD for reference
    ssd_classical = onp.sum((pix_f - pix_m)**2)

    return {
        "ssd_simulated": ACC,
        "ssd_classical": int(ssd_classical),
        "acc_bits": B_A,
        "wires": {
            "pos_f": pos_f_wires,
            "pos_m": pos_m_wires,
            "acc": acc_wires
        }
    }

# ----------------- demo -----------------
if __name__ == "__main__":
    n = 2
    K = 2
    side = 2**n

    fixed = get_synthetic_image(n, K)
    moving = onp.roll(fixed, shift=1)  # toy transformation

    fig, ax = plt.subplots(1,2)
    ax[0].imshow(fixed, vmin=0, vmax=1)
    ax[1].imshow(moving, vmin=0, vmax=1)
    ax[0].set_title("Fixed")
    ax[1].set_title("Moving")
    plt.show()

    res = inline_ssd_neqr_lut(fixed, moving, n=n, K=K)
    print("Simulated SSD (accumulator):", res["ssd_simulated"])
    print("Classical SSD:", res["ssd_classical"])
    print("Accumulator bits:", res["acc_bits"])
