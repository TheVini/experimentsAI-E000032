"""POST-HOC diagnosis (not pre-registered), written after the main analysis showed near-exact extrapolation but few 'exact recoveries'.
Re-trains logmul_tern with the tuned configuration for seeds 0-9 on the three representable tasks (not bit-identical to the stored runs: GPU nondeterminism)
and writes results/diagnosis.md: per seed the ternary exponent matrix, the readout weights, each unit's contribution (|readout| x std of its output), and
whether the pre-registered recovery rule held. Also counts a post-hoc 'functional recovery' (extrapolation nRMSE < 1e-3)."""
import sys, json
from pathlib import Path
import torch, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import main as M
from src.model import Net

ROOT = Path(__file__).resolve().parents[1]
cap = {}
orig = Net.recovered
def spy(self, truth, xs):
    cap["m"], cap["xs"] = self, xs
    return orig(self, truth, xs)
Net.recovered = spy
lines = ["# Post-hoc diagnosis of the recovery criterion (not pre-registered)", ""]
for task in ("prod3", "ratio", "ratio2"):
    cfg = yaml.safe_load(open(ROOT / "configs" / f"best_{task}_logmul_tern.yaml"))
    func = 0
    lines += [f"## {task}  (true exponents {M.TASKS[task]})", ""]
    for seed in range(10):
        r = M.train_one(task, "logmul_tern", cfg, seed, "test")
        m, xs = cap["m"], cap["xs"]
        with torch.no_grad():
            z = m.unit(xs); contrib = (m.out.weight[0].abs() * z.std(0)).tolist(); W = m.unit.exponents().long().tolist(); ro = m.out.weight[0].tolist()
        func += r["extrap_nrmse"] < 1e-3
        lines.append(f"- seed {seed}: extrap nRMSE {r['extrap_nrmse']:.2e}, pre-registered recovery {r['recovered']}; exponents {W}; readout {[round(v, 3) for v in ro]}; contributions {[round(c, 4) for c in contrib]}")
    lines += ["", f"Post-hoc functional recovery (extrapolation nRMSE < 1e-3): {func}/10", ""]
(ROOT / "results" / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
