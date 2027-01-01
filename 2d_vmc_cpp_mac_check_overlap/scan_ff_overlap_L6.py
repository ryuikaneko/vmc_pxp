"""Input the full L=6 blockade basis/CSR made by pxp_basis from pxp_cdw_ed.zip."""

import sys
from scipy.optimize import minimize_scalar
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from pathlib import Path

p = Path(sys.argv[1])
s = np.fromfile(p / "states.u64", dtype=np.uint64)
ptr = np.fromfile(p / "indptr.i32", dtype=np.int32)
cols = np.fromfile(p / "cols.i32", dtype=np.int32)
assert len(s) == 2406862
H = csr_matrix((np.ones(len(cols)), cols, ptr), shape=(len(s), len(s)))
L = 6
N = L * L
n = np.zeros(len(s), dtype=np.int16)
d = np.zeros_like(n)
for i in range(N):
    bit = ((s >> i) & 1).astype(np.int16)
    n += bit
    d += (-1) ** (i // L + i % L) * bit
E, Y = eigsh(H, k=1, which="LA", tol=1e-12, v0=np.ones(len(s)))
y = Y[:, 0]
degree = np.diff(ptr)

# Group the exact sums by number of occupied sites (0..N/2).
nmax = int(n.max())
k = np.arange(nmax + 1)
g = np.bincount(n)
u = np.bincount(n, weights=y)
d2 = np.bincount(n, weights=d * d)
flips_up = np.bincount(n, weights=degree - n)


def values(z):
    w = z ** (k - nmax)
    p = w * w
    norm = g @ p
    return (
        (u @ w) ** 2 / norm,
        -2 * z * (flips_up @ p) / norm / N,
        2 * np.sqrt((d2 @ p) / norm) / N,
        ((k * g) @ p) / norm / N,
    )


grid = np.arange(0.05, 4.001, 0.05)
data = np.array([(z, *values(z)) for z in grid])
np.savetxt(
    "ff_overlap_scan_L6.csv",
    data,
    delimiter=",",
    fmt="%.12g",
    comments="",
    header="z,fidelity_squared,energy_per_site,m_cdw,density",
)
i = np.argmax(data[:, 1])
imax = minimize_scalar(
    lambda z: -values(z)[0],
    bounds=(grid[i - 1], grid[i + 1]),
    method="bounded",
    options={"xatol": 1e-12},
)
imin = minimize_scalar(lambda z: values(z)[1], bounds=(0.3, 1.15), method="bounded")
print("ED E/N", -E[0] / N, "residual", np.linalg.norm(H @ y - E[0] * y))
print(
    "grid max",
    data[i],
    "refined max",
    imax.x,
    values(imax.x),
    "min E",
    imin.x,
    values(imin.x),
)
for z in [0.65, 1.95, 2.2, 3.0]:
    print(z, values(z))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 1, figsize=(6.8, 6.1), sharex=True)
ax[0].plot(grid, data[:, 1] * 100, ".-", ms=3, label="FF trial, full configuration sum")
ax[0].scatter(
    [imax.x],
    [100 * values(imax.x)[0]],
    c="C3",
    zorder=5,
    label=rf"maximum: $z={imax.x:.3f}$",
)
ax[0].set_ylabel("Squared overlap with PXP GS (%)")
ax[1].plot(grid, data[:, 2], ".-", ms=3, label="FF trial")
ax[1].axhline(-E[0] / N, color=".3", ls=":", label="Exact PXP ground-state energy")
ax[1].set(
    xlabel="FF amplitude parameter $z$", ylabel=r"Pure PXP energy per site ($\Omega$)"
)
for a in ax:
    a.axvline(0.65, color="C2", ls=":", label=r"$z=0.65$")
    a.axvline(
        np.sqrt(3.796255), color=".4", ls="--", label=r"FF transition ($L\to\infty$)"
    )
    a.grid(alpha=0.2)
    a.legend(loc="best", fontsize=8)
fig.suptitle("Square-lattice PXP, 6 × 6, periodic boundaries")
fig.tight_layout()
fig.savefig("ff_overlap_scan_L6.png", dpi=190)
