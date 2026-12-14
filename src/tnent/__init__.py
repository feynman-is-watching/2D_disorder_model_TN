"""tnent: local Bell pair in a 2D disordered transverse-field Ising lattice.

Conventions (see CLAUDE.md):
  H = J sum_<ij> Z_i Z_j + h_x sum_i X_i + sum_i eta_i Z_i   (Pauli matrices, hbar = 1)
  (optional bond disorder: J -> J_ij = J (1 + W u_ij), one coupling per bond in the order of Lattice.bonds())
  L x L open square lattice, site s = L*row + col, |0> has Z = +1.
  Statevector index: site s <-> axis s of psi.reshape([2]*N) (site 0 most significant).
"""
from .lattice import Lattice
from .disorder import landscape, eta_field, bond_landscape, bond_couplings, sign_field
from . import exact, measures

__all__ = ["Lattice", "landscape", "eta_field", "bond_landscape", "bond_couplings", "sign_field", "exact", "measures"]
