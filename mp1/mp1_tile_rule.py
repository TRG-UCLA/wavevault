"""Tile and wall sampling rule for storing wall traces and re-solving tiles.

Storage formula and error budget derived for model problem 1 and checked there in 2D (SH waves,
no attenuation unless stated). The 3D forms follow from the same derivation and are not yet tested.

Symbols
  h      node spacing of the simulation          d   node spacing of the stored wall nodes
  q      every q-th step is stored               b   coded bits per stored value
  ell    volume of the stored region per unit of stored wall area (shared walls counted once)
  S/V    wall area that feeds error into the region per unit volume (interior walls counted twice)
"""
import numpy as np


def ell_slab(L, H, dim=3, speed_ratio=1.0):
    """ell for a slab of thickness H cut into tiles of width L with a stored bottom wall.
    speed_ratio = wave speed on the bottom wall / wave speed on the side walls: side walls in slower
    ground need speed_ratio**(dim - 1) times the nodes per area, and count that much more."""
    return H / (1.0 + (dim - 1) * (H / L) * speed_ratio ** (dim - 1))


def ell_cubes(L, dim=3):
    """ell for a region filled with square (2D) or cubic (3D) tiles of side L."""
    return L / dim


def compression_ratio(bits, q, d_over_h, ell_over_h, dim=3, n_fields=3):
    """Raw output (n_fields float32 fields at every node and step) over coded wall traces."""
    return n_fields * (32.0 / bits) * q * d_over_h ** (dim - 1) * ell_over_h


def feed_per_volume_slab(L, H, dim=3):
    """S/V for a slab of thickness H in tiles of width L: every tile is fed by its side walls and its bottom."""
    return 2.0 * (dim - 1) / L + 1.0 / H


def injection_speed(f_nyq, d, c=None, dim=2):
    """Speed at which white coder noise on the stored samples feeds error energy into a tile.

    Only the part of the wall error whose wavelength along the wall is longer than c / f travels into
    the tile; the rest stays at the wall. For noise that is white up to the stored Nyquist frequency
    f_nyq and the node spacing d this gives (pi/4) f_nyq d in 2D and (2 pi/9) f_nyq^2 d^2 / c in 3D,
    never more than the wave speed c."""
    if dim == 2:
        v = np.pi / 4.0 * f_nyq * d
    else:
        v = 2.0 * np.pi / 9.0 * f_nyq ** 2 * d ** 2 / c
    return v if c is None else min(v, c)


def effective_time(T, decay_time=None):
    """Time over which trapped error builds up: half the record without attenuation, and the energy
    decay time of the medium (Q / (2 pi f), or 1 / alpha for mass-proportional damping) if that is shorter."""
    return 0.5 * T if decay_time is None else min(0.5 * T, decay_time)


def amplification(c_inj, feed_per_volume, t_eff):
    """rms error inside the tiles over rms coder error on the walls."""
    return float(np.sqrt(1.0 + c_inj * feed_per_volume * t_eff))


def wall_budgets(E, rho_c, rho_i=1.5):
    """Wall error budgets (interpolation, coder) for a target interior error E, split evenly;
    the two parts add in quadrature."""
    return E / (np.sqrt(2.0) * rho_i), E / (np.sqrt(2.0) * rho_c)


def zfp_bits(E_c):
    """Bits per stored value of ZFP at a relative rms wall error E_c (measured in the model problem:
    9.9 bits at 6e-5, 3.1 bits per factor of ten)."""
    return 9.9 - 3.1 * np.log10(E_c / 6e-5)
