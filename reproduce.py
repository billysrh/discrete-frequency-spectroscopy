import subprocess
import sys
from pathlib import Path

figures = Path(__file__).resolve().parent / "figures"
for name in ("main_numerics_1col", "sqrtN_scaling", "sqrtN_T2",
             "phase_scan", "maxadv", "fig_qg_sm", "fig_qg_t2"):
    script = figures / (name + ".py")
    print("Rendering", name, flush=True)
    subprocess.run([sys.executable, script], cwd=script.parent, check=True)
