"""The pair-only read-outs as a gate circuit with depolarising errors (report/D_circuit_plan.md).

Circuit for the driven time t in n second-order Trotter steps (dt = t/n):

    prep -> S(dt/2) [D(dt) S(dt)]^(n-1) D(dt) S(dt/2) -> (R: six ZZ gates on the pair-neighbour bonds, Z rotations on the pair) -> read the pair

    S(tau)  one gate per site, exp(-i tau (h_i Z_i + h_x X_i)): field and drive in one rotation about a tilted axis (exact for any field)
    D(dt)   one gate per bond, exp(-i dt J_ij Z_i Z_j), in four sublayers (horizontal bonds by the parity of the left column, vertical
            bonds by the parity of the upper row); the gates of a sublayer act on disjoint qubits
    N       nothing else
    E       X_a X_b in the middle of the single-qubit layer after n/2 steps and at the end (n even)
    R       exp(+i t J_k Z Z) on the pair-neighbour bonds and exp(+i t h Z) on the two pair qubits.  This equals P exp(-i H0 t) P
            (P = X_a X_b, H0 = H without the drive) up to factors that do not change P00, P11 and |rho_00,11| of the pair.

Error locations (Pauli errors = depolarising channels):
    kind 2  after every two-qubit gate: the ZZ gates of the steps, the gates of R, the entangling gate of the Bell preparation
    kind 1  on every qubit after the preparation and after every S layer, and on the two pair qubits before the read-out
A location is "after op i" of the program; errors at the same place are applied in the order of the list.

The noise average of the pair state is assembled from three parts (noisy_pair_state):
    no error (one run), exactly one error (every location and every Pauli: exact first-order term), two or more errors (samples drawn at
    reference error rates conditional on >= 2 errors; combined by multiple importance sampling with the balance heuristic).

Site s is axis s of the state tensor (bit N-1-s of the index); |0> has Z = +1.  Pair basis |00>, |01>, |10>, |11> (first label = site a).
"""
from __future__ import annotations

import itertools
from functools import reduce

import numpy as np

from . import exact, localize, measures
from .lattice import Lattice

PAULI1 = ("X", "Y", "Z")
PAULI2 = tuple("".join(p) for p in itertools.product("IXYZ", repeat=2) if p != ("I", "I"))     # the 15 non-identity two-qubit Paulis
NLIST = (2, 4, 6, 8, 12, 16, 24)        # Trotter depths of the scan
P2_REF = (1e-3, 3e-3, 1e-2)             # reference two-qubit error rates of the samples (the rates of the readings)
P1_RATIO = 0.1                          # p1 = P1_RATIO * p2
#: codes of the location tables
L2_BELL, L2_STEP, L2_REV = 0, 1, 2
L1_PREP, L1_LAYER, L1_MEAS = 0, 1, 2


class Circuit:
    """Gate circuit of one condition.  J: one coupling per bond in the order of Lattice.bonds() (or a number); h: longitudinal field per site."""

    def __init__(self, lat: Lattice, J, hx: float, h):
        self.lat, self.N, self.hx = lat, lat.N, float(hx)
        self.Jb = np.asarray(exact.to_numpy(exact.bond_J(lat, J)), dtype=float)
        self.h = np.asarray(h, dtype=float)
        self.bonds = [tuple(b) for b in lat.bonds()]
        self.a, self.b = lat.pair()
        N = self.N
        idx = np.arange(2 ** N)
        self.idx = idx
        self.z = np.array([1.0 - 2.0 * ((idx >> (N - 1 - s)) & 1) for s in range(N)])
        self.xmask = np.array([1 << (N - 1 - s) for s in range(N)])
        sub = [[], [], [], []]
        for m, (i, j) in enumerate(self.bonds):
            (ri, ci), (rj, _) = lat.coords(i), lat.coords(j)
            sub[(ci % 2) if ri == rj else 2 + (ri % 2)].append(m)
        self.sub = [s for s in sub if s]
        for s in self.sub:
            q = [x for m in s for x in self.bonds[m]]
            if len(q) != len(set(q)):
                raise ValueError("gates of a sublayer overlap")
        self.zz = np.array([self.z[i] * self.z[j] for i, j in self.bonds])
        sites, owner = localize.outer_neighbours(lat)
        pos = {tuple(sorted(bd)): m for m, bd in enumerate(self.bonds)}
        self.neighbours = list(sites)
        self.rev = [pos[tuple(sorted((p, k)))] for p, k in zip(owner, sites)]
        self.flip = idx ^ (self.xmask[self.a] | self.xmask[self.b])
        self._blocks: dict = {}
        self._diag: dict = {}

    # ------------------------------------------------------------------ gates
    def gate(self, s: int, tau: float) -> np.ndarray:
        """exp(-i tau (h_s Z + h_x X))."""
        w = np.hypot(self.h[s], self.hx)
        c, sn = np.cos(w * tau), (np.sin(w * tau) / w if w > 0 else tau)
        return np.array([[c - 1j * sn * self.h[s], -1j * sn * self.hx], [-1j * sn * self.hx, c + 1j * sn * self.h[s]]])

    def S(self, psi, tau: float):
        """Single-qubit layer, applied in blocks of four qubits: one matrix product per block, written so that no transposed copy is made
        (the block acts on the middle index of psi reshaped to (left, block, right); the last block multiplies from the right)."""
        key = round(float(tau), 14)
        if key not in self._blocks:
            blocks = []
            for st in range(0, self.N, 4):
                U = reduce(np.kron, [self.gate(s, tau) for s in range(st, min(st + 4, self.N))])
                blocks.append((2 ** st, U.shape[0], U, np.ascontiguousarray(U.T)))
            self._blocks[key] = blocks
        dim = psi.shape[0]
        for left, d, U, UT in self._blocks[key]:
            if left * d == dim:
                psi = (psi.reshape(left, d) @ UT).reshape(-1)
            else:
                psi = np.matmul(U, psi.reshape(left, d, -1)).reshape(-1)
        return psi

    def S_plain(self, psi, tau: float):
        """The same layer, one qubit at a time (reference for tests)."""
        T = psi.reshape((2,) * self.N)
        for s in range(self.N):
            T = np.moveaxis(np.tensordot(self.gate(s, tau), T, axes=([1], [s])), 0, s)
        return T.reshape(-1)

    def sublayer_diag(self, q: int, dt: float) -> np.ndarray:
        key = (q, round(float(dt), 14))
        if key not in self._diag:
            self._diag[key] = np.exp(-1j * dt * sum(self.Jb[m] * self.zz[m] for m in self.sub[q]))
        return self._diag[key]

    def pauli(self, psi, s: int, P: str):
        if P == "I":
            return psi
        if P == "Z":
            return psi * self.z[s]
        v = psi[self.idx ^ self.xmask[s]]
        return v if P == "X" else -1j * self.z[s] * v

    def prepare(self, bell: bool = True) -> np.ndarray:
        return np.asarray(exact.to_numpy(exact.initial_state(self.lat, "Phi+" if bell else None))).astype(complex)

    def pair_state(self, psi) -> np.ndarray:
        return measures.rdm(psi, [self.a, self.b], self.N)

    # ------------------------------------------------------------------ program = ops and error locations
    def program(self, protocol: str, t: float, n: int, bell: bool = True):
        """(ops, locations).  ops: list of tuples; locations: list of (kind, code tuple, qubits, after) with after = index of the op the error follows.
        Code tuples: kind 2 -> (type, step, sublayer, bond); kind 1 -> (type, layer, site)."""
        if protocol not in ("N", "R", "E"):
            raise ValueError(protocol)
        if protocol == "E" and n % 2:
            raise ValueError("the echo needs an even number of steps")
        dt = t / n
        ops, loc = [("prep", bool(bell))], []
        loc += [(1, (L1_PREP, 0, s), (s,), 0) for s in range(self.N)]
        if bell:
            loc.append((2, (L2_BELL, 0, 0, -1), (self.a, self.b), 0))
        for k in range(n + 1):
            if protocol == "E" and k == n // 2:
                ops.append(("SPS", dt / 2))
            else:
                ops.append(("S", dt / 2 if k in (0, n) else dt))
            loc += [(1, (L1_LAYER, k, s), (s,), len(ops) - 1) for s in range(self.N)]
            if k < n:
                for q, sl in enumerate(self.sub):
                    ops.append(("sub", q, dt))
                    loc += [(2, (L2_STEP, k, q, m), self.bonds[m], len(ops) - 1) for m in sl]
        if protocol == "E":
            ops.append(("flip",))
        if protocol == "R":
            ops.append(("rzpair", t))
            for j, m in enumerate(self.rev):
                ops.append(("zz", m, -t * self.Jb[m]))
                loc.append((2, (L2_REV, j, 0, m), self.bonds[m], len(ops) - 1))
        loc += [(1, (L1_MEAS, 0, s), (s,), len(ops) - 1) for s in (self.a, self.b)]
        return ops, loc

    def apply(self, psi, op):
        name = op[0]
        if name == "prep":
            return self.prepare(op[1])
        if name == "S":
            return self.S(psi, op[1])
        if name == "SPS":
            return self.S(self.S(psi, op[1])[self.flip], op[1])
        if name == "sub":
            return psi * self.sublayer_diag(op[1], op[2])
        if name == "flip":
            return psi[self.flip]
        if name == "rzpair":
            return psi * np.exp(1j * op[1] * (self.h[self.a] * self.z[self.a] + self.h[self.b] * self.z[self.b]))
        if name == "zz":
            return psi * np.exp(-1j * op[2] * self.zz[op[1]])
        raise ValueError(name)

    def checkpoints(self, ops) -> list:
        """State after every op of the error-free run."""
        out, psi = [], None
        for op in ops:
            psi = self.apply(psi, op)
            out.append(psi)
        return out

    def run(self, ops, loc, errors=(), ckpt=None):
        """Final state.  errors: iterable of (location index, Pauli string).  With ckpt (from checkpoints) the run starts at the first error."""
        errors = sorted(errors, key=lambda e: loc[e[0]][3])
        if not errors:
            return ckpt[-1] if ckpt is not None else self.checkpoints(ops)[-1]
        by_op: dict = {}
        for g, P in errors:
            by_op.setdefault(loc[g][3], []).append((loc[g][2], P))
        start = loc[errors[0][0]][3]
        if ckpt is not None:
            psi = ckpt[start]
        else:
            psi = None
            for op in ops[:start + 1]:
                psi = self.apply(psi, op)
        for i in range(start, len(ops)):
            if i > start:
                psi = self.apply(psi, ops[i])
            for qubits, P in by_op.get(i, ()):
                for s, c in zip(qubits, P):
                    psi = self.pauli(psi, s, c)
        return psi

    # ------------------------------------------------------------------ the three parts of the noise average
    def single_errors(self, ops, loc, ckpt):
        """Pair state averaged over the Paulis of every single error location: (r2 (N2, 4, 4), r1 (N1, 4, 4), loc2 (N2, 4), loc1 (N1, 3))."""
        r2, r1, c2, c1 = [], [], [], []
        for g, (kind, code, _, _) in enumerate(loc):
            acc = np.zeros((4, 4), complex)
            for P in (PAULI2 if kind == 2 else PAULI1):
                acc += self.pair_state(self.run(ops, loc, [(g, P)], ckpt))
            if kind == 2:
                r2.append(acc / 15); c2.append(code)
            else:
                r1.append(acc / 3); c1.append(code)
        return np.array(r2), np.array(r1), np.array(c2, dtype=int).reshape(-1, 4), np.array(c1, dtype=int).reshape(-1, 3)

    def sample_configs(self, loc, p2: float, p1: float, n_samples: int, rng, min_errors: int = 2, batch: int = 4096):
        """n_samples error configurations drawn at (p2, p1) conditional on at least min_errors errors (rejection in batches).
        Returns a list of (errors, k2, k1)."""
        kinds = np.array([c[0] for c in loc])
        prob = np.where(kinds == 2, p2, p1)
        out = []
        while len(out) < n_samples:
            on = rng.random((batch, len(loc))) < prob
            for row in on[on.sum(axis=1) >= min_errors]:
                ids = np.flatnonzero(row)
                errs = [(int(g), PAULI2[rng.integers(15)] if kinds[g] == 2 else PAULI1[rng.integers(3)]) for g in ids]
                out.append((errs, int((kinds[ids] == 2).sum()), int((kinds[ids] == 1).sum())))
                if len(out) == n_samples:
                    break
        return out

    def samples(self, ops, loc, ckpt, n_per_ref: int, rng, refs=P2_REF, ratio: float = P1_RATIO):
        """Pair states of sampled runs with two or more errors: (rho (n, 4, 4) complex64, k2, k1, ref index)."""
        rho, k2, k1, ref = [], [], [], []
        for j, p in enumerate(refs):
            for errs, a2, a1 in self.sample_configs(loc, p, ratio * p, n_per_ref, rng):
                rho.append(self.pair_state(self.run(ops, loc, errs, ckpt))); k2.append(a2); k1.append(a1); ref.append(j)
        return np.array(rho).astype(np.complex64), np.array(k2), np.array(k1), np.array(ref)

    def noise_data(self, protocol: str, t: float, n: int, bell: bool, n_per_ref: int, rng) -> dict:
        """Everything the noise average needs for one circuit at one depth."""
        ops, loc = self.program(protocol, t, n, bell)
        ck = self.checkpoints(ops)
        r2, r1, c2, c1 = self.single_errors(ops, loc, ck)
        rs, k2, k1, ref = self.samples(ops, loc, ck, n_per_ref, rng)
        return {"rho0": self.pair_state(ck[-1]), "r2": r2, "r1": r1, "loc2": c2, "loc1": c1, "rs": rs, "k2": k2, "k1": k1, "ref": ref}

    def error_free(self, protocol: str, t: float, n: int, bell: bool = True) -> np.ndarray:
        ops, _ = self.program(protocol, t, n, bell)
        psi = None
        for op in ops:
            psi = self.apply(psi, op)
        return self.pair_state(psi)

    # ------------------------------------------------------------------ classes of the bonds (reading on the place of harmful errors)
    def bond_class(self) -> np.ndarray:
        """0 = A (touches a pair spin), 1 = B (touches a neighbour of the pair, not the pair), 2 = C (neither), per bond."""
        pr, nb = {self.a, self.b}, set(self.neighbours)
        return np.array([0 if (set(bd) & pr) else (1 if (set(bd) & nb) else 2) for bd in self.bonds])


# ---------------------------------------------------------------------- noise average
def probabilities(N2: int, N1: int, p2: float, ratio: float = P1_RATIO):
    """(P0, P1, P(>= 2)) of the number of errors, and the odds (o2, o1) of one location."""
    p1 = ratio * p2
    P0 = (1 - p2) ** N2 * (1 - p1) ** N1
    o2, o1 = p2 / (1 - p2), p1 / (1 - p1)
    P1 = P0 * (N2 * o2 + N1 * o1)
    return P0, P1, max(0.0, 1 - P0 - P1), o2, o1


def mis_weights(k2, k1, ref, N2: int, N1: int, p2: float, refs=P2_REF, ratio: float = P1_RATIO) -> np.ndarray:
    """Balance-heuristic weights of the samples for the target rate p2: sum_s w_s rho_s estimates E_p[rho 1(k >= 2)], sum_s w_s estimates P_p(k >= 2).
    The samples were drawn at the reference rates conditional on k >= 2; the weight depends on (k2, k1) only."""
    k2, k1, ref = np.asarray(k2), np.asarray(k1), np.asarray(ref)
    if p2 <= 0:
        return np.zeros(len(k2))
    P0, _, _, o2, o1 = probabilities(N2, N1, p2, ratio)
    num = np.log(P0) + k2 * np.log(o2) + k1 * np.log(o1)
    den = np.zeros(len(k2))
    for j, pr in enumerate(refs):
        nj = int((ref == j).sum())
        if nj == 0:
            continue
        Q0, _, Z, q2, q1 = probabilities(N2, N1, pr, ratio)
        den += nj * np.exp(np.log(Q0) + k2 * np.log(q2) + k1 * np.log(q1)) / Z
    return np.exp(num) / den


def noisy_pair_state(d: dict, p2: float, ratio: float = P1_RATIO, refs=P2_REF):
    """Noise average of the pair state at the two-qubit error rate p2 (p1 = ratio * p2) from the data of Circuit.noise_data.
    Returns (rho, info) with info = {P0, P1, P2plus, weight_sum, ess}.  The part with two or more errors is self-normalised."""
    N2, N1 = len(d["r2"]), len(d["r1"])
    P0, P1, P2p, o2, o1 = probabilities(N2, N1, p2, ratio)
    rho = P0 * np.asarray(d["rho0"], complex)
    if p2 > 0:
        rho = rho + P0 * (o2 * np.asarray(d["r2"]).sum(axis=0) + o1 * np.asarray(d["r1"]).sum(axis=0))
        w = mis_weights(d["k2"], d["k1"], d["ref"], N2, N1, p2, refs, ratio)
        ws = float(w.sum())
        if ws > 0:
            rho = rho + P2p * np.tensordot(w, np.asarray(d["rs"], complex), axes=(0, 0)) / ws
        ess = ws ** 2 / float((w ** 2).sum()) if ws > 0 else 0.0
    else:
        ws, ess = 0.0, 0.0
    return rho, {"P0": P0, "P1": P1, "P2plus": P2p, "weight_sum": ws, "ess": ess}


# ---------------------------------------------------------------------- read-out: four settings, read-out error, shots
_X = np.array([[0, 1], [1, 0]], complex)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1.0 + 0j, -1.0])
_Q = (_X + _Y) / np.sqrt(2)
_SET = {"ZZ": np.kron(_Z, _Z), "XX": np.kron(_X, _X), "YY": np.kron(_Y, _Y), "QQ": np.kron(_Q, _Q)}


def f_phi(rho) -> float:
    """(P00 + P11)/2 + |rho_00,11|."""
    return float((rho[0, 0].real + rho[3, 3].real) / 2 + abs(rho[0, 3]))


def settings(rho, eps: float = 0.0) -> dict:
    """<ZZ>, <XX>, <YY>, <QQ> (Q = (X + Y)/sqrt 2) of the pair; a bit flip with probability eps on each read qubit multiplies them by (1 - 2 eps)^2."""
    return {k: (1 - 2 * eps) ** 2 * float(np.real(np.trace(rho @ A))) for k, A in _SET.items()}


def f_settings(e: dict) -> float:
    """f = (1 + <ZZ>)/4 + (1/4) sqrt((<XX> - <YY>)^2 + (2 <QQ> - <XX> - <YY>)^2); equals f_phi without read-out error."""
    return float((1 + e["ZZ"]) / 4 + 0.25 * np.hypot(e["XX"] - e["YY"], 2 * e["QQ"] - e["XX"] - e["YY"]))


def sigma1(e: dict) -> float:
    """Standard deviation of the estimate of f for one shot per setting (first-order propagation); sigma(M) = sigma1 / sqrt(M)."""
    var = {k: 1 - v * v for k, v in e.items()}
    u, v = e["XX"] - e["YY"], 2 * e["QQ"] - e["XX"] - e["YY"]
    A = np.hypot(u, v)
    if A < 1e-12:
        return float(np.sqrt(var["ZZ"] / 16 + (var["XX"] + var["YY"] + var["QQ"]) / 8))
    dXX, dYY, dQQ = (u - v) / A, (-u - v) / A, 2 * v / A
    return float(np.sqrt(var["ZZ"] / 16 + (dXX ** 2 * var["XX"] + dYY ** 2 * var["YY"] + dQQ ** 2 * var["QQ"]) / 16))


def shots(f: float, s1: float, above: bool = True, n_sigma: float = 3.0) -> float:
    """Shots per setting for the value to lie n_sigma standard deviations above (or below) 1/2; inf if it is on the wrong side."""
    margin = (f - 0.5) if above else (0.5 - f)
    return float((n_sigma * s1 / margin) ** 2) if margin > 0 else float("inf")


# ---------------------------------------------------------------------- exact reference with density matrices (small lattices; tests)
class DensityMatrix:
    """Runs the same program on a density matrix with depolarising channels at the error locations."""

    def __init__(self, circ: Circuit):
        self.c, self.N, self.D = circ, circ.N, 2 ** circ.N

    def _u_diag(self, rho, d):
        return rho * d[:, None] * np.conj(d)[None, :]

    def _u_perm(self, rho, perm):
        return rho[perm][:, perm]

    def _S(self, rho, tau):
        c, N = self.c, self.N
        T = rho.reshape((2,) * (2 * N))
        for s in range(N):
            U = c.gate(s, tau)
            T = np.moveaxis(np.tensordot(U, T, axes=([1], [s])), 0, s)
            T = np.moveaxis(np.tensordot(np.conj(U), T, axes=([1], [N + s])), 0, N + s)
        return T.reshape(self.D, self.D)

    def depol1(self, rho, s, p):
        """(1 - p) rho + (p/3) sum_P P rho P = (1 - 4p/3) rho + (4p/3) Tr_s(rho) x 1/2."""
        if p == 0:
            return rho
        N = self.N
        T = rho.reshape((2,) * (2 * N))
        tr = np.trace(T, axis1=s, axis2=N + s)
        big = np.moveaxis(np.multiply.outer(tr, np.eye(2) / 2), [-2, -1], [s, N + s])
        return ((1 - 4 * p / 3) * T + (4 * p / 3) * big).reshape(self.D, self.D)

    def depol2(self, rho, i, j, p):
        """(1 - p) rho + (p/15) sum_{P != 1} P rho P = (1 - 16p/15) rho + (16p/15) Tr_ij(rho) x 1/4."""
        if p == 0:
            return rho
        i, j = min(i, j), max(i, j)
        N = self.N
        T = rho.reshape((2,) * (2 * N))
        tr = np.trace(np.trace(T, axis1=i, axis2=N + i), axis1=j - 1, axis2=N + j - 2)
        big = np.moveaxis(np.multiply.outer(tr, np.eye(4).reshape(2, 2, 2, 2) / 4), [-4, -3, -2, -1], [i, j, N + i, N + j])
        return ((1 - 16 * p / 15) * T + (16 * p / 15) * big).reshape(self.D, self.D)

    def pair_state(self, protocol: str, t: float, n: int, bell: bool, p2: float, ratio: float = P1_RATIO) -> np.ndarray:
        c = self.c
        p1 = ratio * p2
        ops, loc = c.program(protocol, t, n, bell)
        after: dict = {}
        for kind, _, qubits, i in loc:
            after.setdefault(i, []).append((kind, qubits))
        rho = None
        for i, op in enumerate(ops):
            name = op[0]
            if name == "prep":
                psi = c.prepare(op[1]); rho = np.outer(psi, psi.conj())
            elif name == "S":
                rho = self._S(rho, op[1])
            elif name == "SPS":
                rho = self._S(self._u_perm(self._S(rho, op[1]), c.flip), op[1])
            elif name == "sub":
                rho = self._u_diag(rho, c.sublayer_diag(op[1], op[2]))
            elif name == "flip":
                rho = self._u_perm(rho, c.flip)
            elif name == "rzpair":
                rho = self._u_diag(rho, np.exp(1j * op[1] * (c.h[c.a] * c.z[c.a] + c.h[c.b] * c.z[c.b])))
            elif name == "zz":
                rho = self._u_diag(rho, np.exp(-1j * op[2] * c.zz[op[1]]))
            for kind, qubits in after.get(i, ()):
                rho = self.depol2(rho, qubits[0], qubits[1], p2) if kind == 2 else self.depol1(rho, qubits[0], p1)
        T = rho.reshape((2,) * (2 * self.N))
        keep = [c.a, c.b]
        rest = [s for s in range(self.N) if s not in keep]
        T = np.transpose(T, keep + rest + [self.N + s for s in keep] + [self.N + s for s in rest]).reshape(4, 2 ** len(rest), 4, 2 ** len(rest))
        return np.einsum("aibi->ab", T)
