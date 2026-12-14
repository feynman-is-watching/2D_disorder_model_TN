"""Is this the environment and the code the reference runs were made with?   python handover/check_env.py

Prints the versions and the result of two comparisons: installed packages against handover/requirements.txt (the packages the
calculation depends on must match exactly) and the code against handover/code_md5.txt.  Exit code 1 when something differs.
"""
import hashlib
import importlib.metadata as md
import platform
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parent
CORE = ["numpy", "scipy", "quimb", "cotengra", "autoray", "numba", "llvmlite", "cytoolz"]   # these decide the numbers

want = {l.split("==")[0].lower(): l.strip().split("==")[1] for l in (H / "requirements.txt").read_text().splitlines() if "==" in l and not l.startswith("#")}
want_py = (H / "requirements.txt").read_text().splitlines()[0].split()[2].rstrip(";")
bad = []
print(f"host {platform.node()}  platform {platform.platform()}  machine {platform.machine()}")
print(f"python {sys.version.split()[0]}  (reference: {want_py})")
if sys.version_info[:2] != tuple(int(x) for x in want_py.split(".")[:2]):
    bad.append(f"python {sys.version.split()[0]} instead of {want_py}")
for name in CORE:
    try:
        have = md.version(name)
    except md.PackageNotFoundError:
        have = "not installed"
    flag = "" if have == want[name] else "   <-- differs"
    print(f"  {name:10s} {have:12s} (reference {want[name]}){flag}")
    if flag:
        bad.append(f"{name} {have} instead of {want[name]}")
other = []
for name, ver in sorted(want.items()):
    if name in CORE:
        continue
    try:
        if md.version(name) != ver:
            other.append(f"{name} {md.version(name)} (reference {ver})")
    except md.PackageNotFoundError:
        other.append(f"{name} not installed (reference {ver})")
print("other packages that differ from requirements.txt (report them; they do not stop the run): " + ("none" if not other else "; ".join(other)))

try:
    import tnent
    src = Path(tnent.__file__).resolve().parent
    print(f"tnent imported from {src}")
    if src != (ROOT / "src/tnent").resolve():
        bad.append(f"tnent is imported from {src}, not from this bundle ({ROOT / 'src/tnent'}): run  pip install -e . --no-deps  in the bundle")
except Exception as e:   # noqa: BLE001
    bad.append(f"tnent cannot be imported: {e!r}")

changed = []
for line in (H / "code_md5.txt").read_text().splitlines():
    m, f = line.split()
    p = ROOT / f
    if not p.exists() or hashlib.md5(p.read_bytes()).hexdigest() != m:
        changed.append(f)
print("code files that differ from code_md5.txt: " + ("none" if not changed else ", ".join(changed)))
if changed:
    bad.append("code differs: " + ", ".join(changed))

if bad:
    print("NOT OK:"); [print("  - " + b) for b in bad]; sys.exit(1)
print("OK: environment and code are the reference ones")
