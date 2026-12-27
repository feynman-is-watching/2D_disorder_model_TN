import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qfi_runs import analyze_runs, collect, indices

v = np.array([1,0,0,1],complex)/np.sqrt(2)
plus = np.outer(v,v)
minus = plus.copy()
minus[0,3] = minus[3,0] = -.5


def example(r, exact=False, run="run1", valid=True, **settings):
    f = io.BytesIO()
    meta = dict(L=4,pair=[5,6],J=1.,hx=.5,hz=0.,eta=4.,bond_W=0.,r=r,
                master_seed=20261106,tmax=.2,bell="Phi+",wall_seconds=1.+r)
    if not exact:
        meta.update(D=8,dt=.025,gloops=8,cutoff=1e-10,bp_tol=1e-10,dense=True)
    meta.update(settings)
    final = plus if r==10 else minus
    data = {}
    if run=="run1":
        if exact:
            times = [0.,.05,.1,.15,.2]
            data.update(rho_N=[plus]*4+[final])
        else:
            times = [.2]
            data.update(pair=meta["pair"],rho_bp_t0=plus,bp_conv_N=[valid],
                        rho_loop_N=[final],rho_bp_N=[final],rho_dense_N=[final],
                        rho_loop_R=[minus],rho_loop_E=[minus])
    else:
        times = [0.,.2]
        meta.update(times=times,engine="exact" if exact else "peps")
        data["pair"] = meta["pair"]
        if exact:
            data.update(exact_rho_AB=[plus,final])
        else:
            data.update(bp_rho_AB=[plus,final],loop_rho_AB=[plus,final],
                        dense_rho_AB=[plus,final],bp_converged=[True,valid])
    np.savez(f, meta=json.dumps(meta), times=times, **data)
    f.seek(0)
    return f"eta4_r{r:04d}.npz", f


class RunTests(unittest.TestCase):
    def test_matching_and_cross_schema(self):
        for run in ("run1","run2"):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)/"qfi"
                inputs = [example(r,ed,run) for ed in [False,True] for r in [10,11]]
                report = analyze_runs(inputs,run,out)
                self.assertEqual(len(report),4)
                for first,second in report.values():
                    self.assertEqual(len(first), 1 if run=="run1" else 2)
                    self.assertAlmostEqual(first[-1],4)
                    self.assertAlmostEqual(second[-1],0)
                with (out/"ed_check.csv").open() as f:
                    self.assertTrue(all(abs(float(x["mean_qfi_err"]))<1e-10 for x in csv.DictReader(f)))

    def test_mask_is_per_method_and_ed_comparison_is_paired(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"qfi"
            inputs=[example(10),example(11,valid=False),example(10,True),example(11,True)]
            analyze_runs(inputs,"run1",out)
            with (out/"ed_check.csv").open() as f:
                result={r["method"]:r for r in csv.DictReader(f)}
            self.assertEqual(result["dense"]["n_common"],"2")
            self.assertEqual(result["loop"]["n_common"],"1")
            self.assertAlmostEqual(float(result["loop"]["qfi_of_mean_rho_err"]),0)

    def test_refuse_mixing(self):
        with self.assertRaisesRegex(ValueError,"duplicate"):
            collect([example(10),example(10)],"run1")
        with self.assertRaisesRegex(ValueError,"mixed physical"):
            collect([example(10),example(11,dt=.1)],"run1")
        with self.assertRaisesRegex(ValueError,"time grid"):
            indices(np.array([.01,.22]), np.array([.2]))
        with self.assertRaisesRegex(ValueError,"handover mismatch"):
            analyze_runs([example(10)],"run1",Path("unused"),strict=True)


if __name__=="__main__":
    unittest.main()
