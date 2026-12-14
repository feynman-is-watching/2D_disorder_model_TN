"""Pilot: time-dependent variational Monte Carlo (NetKet TDVP) with a neural-network state on our own problem.

A planted Bell pair in the driven Ising lattice,
    H = J sum_<ij> Z_i Z_j + h_x sum_i X_i + sum_i h_i Z_i ,   J = 1, h_x = 0.5 (project conventions),
initial state |Phi+> on the central pair (a, b) and |+> elsewhere (or |+> everywhere with --bell none).

The Bell state has zero amplitude on half of the computational-basis configurations, the case for which the
standard t-VMC estimator is biased.  With --frame rot (default) the calculation runs in a frame in which site b is
rotated by a Hadamard: all amplitudes of the initial state then have equal modulus, the Hamiltonian has Z <-> X on b,
and the Pauli expectation values of b are mapped back (X_b <- Z_b, Z_b <- X_b, Y_b <- -Y_b).

Output: the two-site density matrix of the pair at every output time (from the 15 Pauli products), computed
(i) by full summation over all configurations and (ii) with the method's own estimator (the same for --method
fullsum; Monte Carlo samples for --method mc), and bookkeeping.  Runs in the conda environment "nqs".

    python scripts/run_nqs.py --L 4 --bell Phi+ --hz 4.62 --ansatz rbm --alpha 4 --method fullsum --tmax 4
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

p = argparse.ArgumentParser()
p.add_argument("--L", type=int, default=4)
p.add_argument("--J", type=float, default=1.0)
p.add_argument("--hx", type=float, default=0.5)
p.add_argument("--hz", type=float, default=0.0, help="uniform longitudinal field")
p.add_argument("--eta", type=float, default=0.0, help="strength of the random longitudinal field (label; the field itself comes from --h-file)")
p.add_argument("--r", type=int, default=0, help="disorder realisation (label)")
p.add_argument("--h-file", default="", help="npz of the exact reference run holding the site fields `h_field` (required when eta != 0)")
p.add_argument("--bell", default="Phi+", choices=["Phi+", "none"])
p.add_argument("--frame", default="auto", choices=["auto", "rot", "plain"], help="auto: rotated for a Bell pair, plain otherwise (no zero amplitudes in either case)")
p.add_argument("--ansatz", default="rbm", choices=["rbm", "statevector"])
p.add_argument("--alpha", type=int, default=2)
p.add_argument("--method", default="fullsum", choices=["fullsum", "mc"])
p.add_argument("--n-samples", type=int, default=2 ** 14)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--init-noise", type=float, default=0.01)
p.add_argument("--fit-tol", type=float, default=1e-10, help="the fit of the initial state stops once the infidelity is below this")
p.add_argument("--tmax", type=float, default=4.0)
p.add_argument("--dt-out", type=float, default=0.05)
p.add_argument("--integrator", default="rk23", choices=["rk23", "rk45", "heun", "rk4"])
p.add_argument("--dt", type=float, default=1e-3, help="initial (adaptive) or fixed step")
p.add_argument("--rtol", type=float, default=1e-5)
p.add_argument("--atol", type=float, default=1e-7)
p.add_argument("--fixed-step", action="store_true")
p.add_argument("--svd-rtol", type=float, default=1e-10, help="relative (smooth) cut-off of the pseudo-inverse of the quantum geometric tensor")
p.add_argument("--solver", default="pinv", choices=["pinv", "cholesky"], help="pinv: smooth pseudo-inverse (eigen-decomposition); cholesky: with --diag-shift")
p.add_argument("--diag-shift", type=float, default=1e-8, help="diagonal shift of the quantum geometric tensor (cholesky only)")
p.add_argument("--stop-e", type=float, default=5.0, help="stop once the normalised error (against the exact evolution computed alongside) exceeds this at two consecutive output times")
p.add_argument("--exact-check", action="store_true", help="evolve the initial state exactly with the working-frame Hamiltonian (sparse matrix) and store the pair state: "
               "checks Hamiltonian, frame, initial state and observables against the reference, independently of the variational part")
p.add_argument("--exact-only", action="store_true", help="with --exact-check: write the check and exit before the variational part")
p.add_argument("--max-seconds", type=float, default=0.0, help="stop after this wall time, also inside an output interval (alarm signal); what was reached is written (0: no limit)")
p.add_argument("--out", default=os.path.join(ROOT, "data", "nqs_pilot"))
p.add_argument("--tag", default="")
args = p.parse_args()

import jax
import jax.numpy as jnp
import netket as nk
import netket.experimental as nkx
import scipy.optimize
import signal
from scipy.sparse.linalg import expm_multiply

t_start = time.time()
# lattice of the project conventions: site s = L * row + col, open boundaries; pair = centre site and its right neighbour
L = args.L
N = L * L
ra = ca = (L - 1) // 2
a, b = L * ra + ca, L * ra + ca + 1
bonds = [(L * r + c, L * r + c + 1) for r in range(L) for c in range(L - 1)] + [(L * r + c, L * (r + 1) + c) for r in range(L - 1) for c in range(L)]
if args.eta != 0.0:
    assert args.h_file, "--h-file is required for a random field"
    h = np.asarray(np.load(args.h_file, allow_pickle=True)["h_field"], float)
    assert h.shape == (N,)
else:
    h = np.full(N, float(args.hz))
rot = (args.frame == "rot") or (args.frame == "auto" and args.bell == "Phi+")

hi = nk.hilbert.Spin(s=0.5, N=N)
sx = lambda i: nk.operator.spin.sigmax(hi, i)
sy = lambda i: nk.operator.spin.sigmay(hi, i)
sz = lambda i: nk.operator.spin.sigmaz(hi, i)


def Zop(i):
    """Z_i of the physical model, expressed in the working frame."""
    return sx(i) if (rot and i == b) else sz(i)


def Xop(i):
    return sz(i) if (rot and i == b) else sx(i)


def Yop(i):
    return -1.0 * sy(i) if (rot and i == b) else sy(i)


H = sum(args.J * (Zop(i) @ Zop(j)) for i, j in bonds) + sum(args.hx * Xop(i) for i in range(N))
for i in range(N):
    if h[i] != 0.0:
        H = H + float(h[i]) * Zop(i)

# ---- target initial state in the working frame, as an array over hi.all_states()
states = np.asarray(hi.all_states())           # values +1 / -1 (eigenvalues of the working-frame sigma^z)
if args.bell == "Phi+":
    sa, sb = states[:, a], states[:, b]
    if rot:   # (|0+> + |1->)/sqrt(2): sign -1 only where both are "down" (-1)
        amp = np.where((sa < 0) & (sb < 0), -1.0, 1.0)
    else:     # (|00> + |11>)/sqrt(2)
        amp = np.where(sa * sb > 0, 1.0, 0.0)
else:
    if rot:   # |+> on b is the +1 eigenstate of the working-frame sigma^z of b
        amp = np.where(states[:, b] > 0, 1.0, 0.0)
    else:
        amp = np.ones(len(states))
psi0 = amp / np.linalg.norm(amp)

# ---- observables: Pauli products of the pair in the physical frame
PA = {"I": None, "X": Xop(a), "Y": Yop(a), "Z": Zop(a)}
PB = {"I": None, "X": Xop(b), "Y": Yop(b), "Z": Zop(b)}
OPS = {}
for ka, oa in PA.items():
    for kb, ob in PB.items():
        if oa is None and ob is None:
            continue
        OPS[ka + kb] = ob if oa is None else (oa if ob is None else oa @ ob)
SIG = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0, -1.0])}
sparse_ops = {k: o.to_sparse().tocsr() for k, o in OPS.items()}
Hs = H.to_sparse().tocsr()


def rho_from(ev):
    rho = np.kron(SIG["I"], SIG["I"]).astype(complex)
    for k, v in ev.items():
        rho = rho + v * np.kron(SIG[k[0]], SIG[k[1]])
    return rho / 4.0


def rho_of(psi):
    ev = {k: float(np.real(np.vdot(psi, m @ psi))) for k, m in sparse_ops.items()}
    return rho_from(ev), float(np.real(np.vdot(psi, Hs @ psi)))


times = np.round(np.arange(0.0, args.tmax + 1e-9, args.dt_out), 10)
base_name = f"L{args.L}_hx{args.hx:g}_J{args.J:g}_{args.bell}" + (f"_hz{args.hz:g}" if args.hz else "")
stem = f"eta{args.eta:g}_r{args.r:04d}_s{args.seed}"
rho_xc = np.full((len(times), 4, 4), np.nan, complex)
if args.exact_check:
    psi = psi0.astype(complex)
    for k in range(len(times)):
        if k > 0:
            psi = expm_multiply(-1j * float(times[k] - times[k - 1]) * Hs, psi)
        rho_xc[k] = rho_of(psi)[0]
    if args.exact_only:
        od = os.path.join(args.out, base_name + "_exactcheck" + ("_plain" if (args.frame == "plain" and args.bell == "Phi+") else "") + (args.tag and f"_{args.tag}"))
        os.makedirs(od, exist_ok=True)
        np.savez_compressed(os.path.join(od, stem + ".npz"), times=times, rho_exactcheck=rho_xc, h_field=h, psi0=psi0.astype(complex))
        json.dump(dict(vars(args), rotated_frame=bool(rot), N=N, pair=[int(a), int(b)], norm_end=float(np.linalg.norm(psi)), wall_seconds=time.time() - t_start, netket=nk.__version__),
                  open(os.path.join(od, stem + ".json"), "w"), indent=1, default=str)
        print(f"done exact check wall={time.time() - t_start:.0f}s -> {os.path.join(od, stem)}.npz", flush=True)
        sys.exit(0)

# ---- variational state
if args.ansatz == "statevector":
    model = nk.models.LogStateVector(hi, param_dtype=complex)
else:
    model = nk.models.RBM(alpha=args.alpha, param_dtype=complex, kernel_init=jax.nn.initializers.normal(args.init_noise),
                          hidden_bias_init=jax.nn.initializers.normal(args.init_noise), visible_bias_init=jax.nn.initializers.normal(args.init_noise))
if args.method == "fullsum":
    vs = nk.vqs.FullSumState(hi, model, seed=args.seed)
else:
    sampler = nk.sampler.ExactSampler(hi)
    vs = nk.vqs.MCState(sampler, model, n_samples=args.n_samples, seed=args.seed, sampler_seed=args.seed + 1000)
n_par = int(vs.n_parameters)

# ---- fit the initial state (full summation over all configurations, L-BFGS on the infidelity)
from jax.flatten_util import ravel_pytree

flat0, unravel = ravel_pytree(vs.parameters)
all_states = jnp.asarray(states)
tgt = jnp.asarray(psi0, dtype=complex)
apply = vs._apply_fun
mstate = vs.model_state


def to_array(pars):
    logpsi = apply({"params": pars, **mstate}, all_states)
    logpsi = logpsi - jnp.max(logpsi.real)
    psi = jnp.exp(logpsi)
    return psi / jnp.linalg.norm(psi)


def infid_real(x):
    n = x.shape[0] // 2
    pars = unravel(x[:n] + 1j * x[n:])
    return 1.0 - jnp.abs(jnp.vdot(tgt, to_array(pars))) ** 2


vg = jax.jit(jax.value_and_grad(infid_real))
if args.ansatz == "statevector":
    floor = 1e-30                                   # zero amplitudes get a tiny weight; exact up to rounding
    logt = np.log(np.maximum(np.abs(psi0), floor)) + 1j * np.angle(psi0 + 0j)
    pars = unravel(jnp.asarray(logt.astype(complex)).reshape(flat0.shape))
    fit_info = dict(method="analytic", n_evaluations=0)
else:
    x0 = np.concatenate([np.asarray(flat0.real), np.asarray(flat0.imag)]).astype(float)
    if args.bell == "Phi+" and rot:
        # analytic start: sign (-1)^{n_a n_b} = e^{i pi/4} e^{-i pi (s_a + s_b)/4} e^{i pi s_a s_b/4}, one hidden unit
        P0 = jax.tree_util.tree_map(lambda v: np.array(v), unravel(jnp.asarray(flat0)))
        vb, ker = P0["visible_bias"], P0["Dense"]["kernel"]
        vb[a] += -1j * np.pi / 4
        vb[b] += -1j * np.pi / 4
        w = 0.5 * (np.log(1 + np.sqrt(2.0)) + 1j * np.pi / 2)
        ker[a, 0] = w
        ker[b, 0] = w
        P0["Dense"]["bias"][0] = 0.0
        f1, _ = ravel_pytree(jax.tree_util.tree_map(jnp.asarray, P0))
        x0 = np.concatenate([np.asarray(f1.real), np.asarray(f1.imag)]).astype(float)

    class _Reached(Exception):
        pass

    best = dict(x=x0.copy(), v=np.inf, n=0)

    def fun(x):
        v, g = vg(jnp.asarray(x))
        v = float(v)
        best["n"] += 1
        if v < best["v"]:
            best.update(x=np.array(x, copy=True), v=v)
        if v < args.fit_tol:
            raise _Reached
        return v, np.asarray(g, dtype=float)

    start_infid = float(vg(jnp.asarray(x0))[0])
    try:
        res = scipy.optimize.minimize(fun, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=3000, maxfun=6000, ftol=0.0, gtol=1e-14))
        msg = str(res.message)[:80]
    except _Reached:
        msg = "stopped below --fit-tol"
    xb = best["x"]
    n = len(xb) // 2
    pars = unravel(jnp.asarray(xb[:n] + 1j * xb[n:]))
    fit_info = dict(method="L-BFGS-B", n_evaluations=int(best["n"]), message=msg, start_infidelity=start_infid, seconds=time.time() - t_start)
vs.parameters = pars
psi_fit = np.asarray(to_array(vs.parameters))
infid0 = float(1.0 - abs(np.vdot(psi0, psi_fit)) ** 2)
fit_info["infidelity"] = infid0
print(f"n_parameters {n_par}  initial infidelity {infid0:.3e}  fit {fit_info}", flush=True)

def rho_fullsum():
    return rho_of(np.asarray(to_array(vs.parameters)))


def rho_estimator():
    if args.method == "fullsum":
        return None
    ev = {k: float(np.real(vs.expect(o).mean)) for k, o in OPS.items()}
    return rho_from(ev)


# ---- time evolution
if args.integrator == "rk23":
    ode = nkx.dynamics.RK23(dt=args.dt, adaptive=not args.fixed_step, rtol=args.rtol, atol=args.atol)
elif args.integrator == "rk45":
    ode = nkx.dynamics.RK45(dt=args.dt, adaptive=not args.fixed_step, rtol=args.rtol, atol=args.atol)
elif args.integrator == "rk4":
    ode = nkx.dynamics.RK4(dt=args.dt)
else:
    ode = nkx.dynamics.Heun(dt=args.dt)
if args.method == "mc" and not (args.fixed_step or args.integrator in ("rk4", "heun")):
    raise SystemExit("Monte Carlo runs need a fixed step (--fixed-step or --integrator rk4/heun): with fresh samples at every stage an adaptive step never settles")
import functools
if args.solver == "pinv":
    solver = functools.partial(nk.optimizer.solver.pinv_smooth, rtol=1e-14, rtol_smooth=args.svd_rtol)
    qgt = nk.optimizer.qgt.QGTJacobianDense(holomorphic=True)
else:
    solver = nk.optimizer.solver.cholesky
    qgt = nk.optimizer.qgt.QGTJacobianDense(holomorphic=True, diag_shift=args.diag_shift)
te = nkx.TDVP(H, variational_state=vs, ode_solver=ode, t0=0.0, propagation_type="real", qgt=qgt, linear_solver=solver, error_norm="qgt")

rho_fs = np.full((len(times), 4, 4), np.nan, complex)
rho_est = np.full((len(times), 4, 4), np.nan, complex)
energy = np.full(len(times), np.nan)
wall = np.full(len(times), np.nan)
nsteps = np.zeros(len(times), int)
t_actual = np.zeros(len(times))
status = "ok"
rho_ref = np.full((len(times), 4, 4), np.nan, complex)     # exact evolution (same sparse Hamiltonian) at the times actually reached
e_ref = np.full(len(times), np.nan)
n_above = 0


def _fphi(r):
    return (r[0, 0].real + r[3, 3].real) / 2 + abs(r[0, 3])


def norm_error(r, x):
    d = r - x
    td = 0.5 * np.abs(np.linalg.eigvalsh((d + d.conj().T) / 2)).sum()
    return max(td / 0.02, abs(_fphi(r) - _fphi(x)) / 0.01)


class _Budget(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Budget()


t_loop = time.time()
if args.max_seconds:
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(max(1, int(args.max_seconds - (t_loop - t_start))))
psi_ex, t_ex = psi0.astype(complex), 0.0
for k, t in enumerate(times):
    try:
        t_now = float(te.t)
        if k > 0 and float(t) - t_now > 1e-12:
            # The driver stops at the output time, but a step that lands within the driver's closeness tolerance below the
            # stop is followed by one more step: the time actually reached is recorded and the exact reference is taken there.
            T = float(t) - t_now
            te.run(T=T, tstops=[t_now + T], show_progress=False)
        t_actual[k] = float(te.t)
        rho_fs[k], energy[k] = rho_fullsum()
        re = rho_estimator()
        if re is not None:
            rho_est[k] = re
        if not np.isfinite(rho_fs[k]).all():
            status = f"non-finite at t={t}"
            break
        if t_actual[k] - t_ex > 1e-14:
            psi_ex = expm_multiply(-1j * (t_actual[k] - t_ex) * Hs, psi_ex)
            t_ex = float(t_actual[k])
        rho_ref[k] = rho_of(psi_ex)[0]
    except _Budget:
        status = f"stopped by --max-seconds before t={t} (inside the interval; reached {float(te.t):.4f}, {int(te.step_count)} steps)"
        break
    except Exception as exc:  # noqa: BLE001
        status = f"exception at t={t}: {type(exc).__name__}: {str(exc)[:120]}"
        break
    wall[k] = time.time() - t_start
    nsteps[k] = int(te.step_count)
    e_ref[k] = norm_error(rho_fs[k], rho_ref[k])
    n_above = n_above + 1 if e_ref[k] > args.stop_e else 0
    if n_above >= 2:
        status = f"stopped: error above {args.stop_e:g} tolerances at two consecutive output times (t={t})"
        break
    if k % 10 == 0:
        print(f"progress t={t:.2f} steps={nsteps[k]} wall={wall[k]:.0f}s e={e_ref[k]:.3g}", flush=True)
    if args.max_seconds and wall[k] > args.max_seconds:
        status = f"stopped by --max-seconds at t={t}"
        break
signal.alarm(0)

name = base_name + f"_{args.ansatz}" + (f"{args.alpha}" if args.ansatz == "rbm" else "") + \
    f"_{args.method}" + ("_plain" if (args.frame == "plain" and args.bell == "Phi+") else "") + (args.tag and f"_{args.tag}")
od = os.path.join(args.out, name)
os.makedirs(od, exist_ok=True)
fn = os.path.join(od, stem)
meta = dict(vars(args), rotated_frame=bool(rot), seconds_setup=t_loop - t_start, seconds_loop=time.time() - t_loop, steps_total=int(te.step_count), t_reached=float(te.t), max_time_offset=float(np.max(np.abs(t_actual - times)[np.isfinite(wall)])) if np.isfinite(wall).any() else None, N=N, pair=[int(a), int(b)], n_parameters=n_par, fit=fit_info, status=status, wall_seconds=time.time() - t_start,
            netket=nk.__version__, jax=jax.__version__, device=str(jax.devices()[0]), n_times_done=int(np.isfinite(wall).sum()))
np.savez_compressed(fn + ".npz", times=times, t_actual=t_actual, e_ref=e_ref, rho_exactcheck=rho_xc, rho_exact=rho_ref, rho_fullsum=rho_fs, rho_estimator=rho_est, energy=energy, wall=wall, nsteps=nsteps, h_field=h, psi0=psi0.astype(complex))
json.dump(meta, open(fn + ".json", "w"), indent=1, default=str)
print(f"done status={status} wall={time.time() - t_start:.0f}s -> {fn}.npz", flush=True)
