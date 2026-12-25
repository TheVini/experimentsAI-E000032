"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Confirmatory (Holm over the 3 ternary-representable tasks prod3, ratio, ratio2): per task the ratio of extrapolation nRMSE, logmul_tern / logmul_dense, paired by seed
(same data draw): Welch/paired t on the log ratio, equivalence margin +-ln(1.10) (TOST), difference if |ratio - 1| >= 10% and Holm-significant.
Readability criterion (descriptive, fixed in advance): logmul_tern recovers the exact formula in at least 8 of 10 seeds on each of the 3 tasks.
Exploratory: recovery counts (Clopper-Pearson 95%) of every arm and task, interpolation nRMSE, the control task sqratio, nmu and mlp."""
import json, math
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
P = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml", encoding="utf-8"))
TASKS, ARMS = list(P["tasks"]), P["arms"]
CONF = ["prod3", "ratio", "ratio2"]
MARGIN = math.log(1.10)


def load(task, arm, key):
    fs = sorted((RES / "final").glob(f"{task}_{arm}_seed*.json"), key=lambda p: int(p.stem.split("seed")[1]))
    return [json.loads(p.read_text(encoding="utf-8"))[key] for p in fs]


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def cp(k, n):
    lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return float(lo), float(hi)


def main():
    out = {"cells": {}, "confirmatory": {}, "recovery": {}}
    lines = ["# E000032 results", "", "Median over 10 seeds (new data draw per seed); extrapolation test inputs in [2, 8], training inputs in [0.5, 2].", "",
             "| Task | Arm | interp nRMSE (median) | extrap nRMSE (median) | exact recovery (of 10) [95% CI] | diverged |", "|---|---|---|---|---|---|"]
    for t in TASKS:
        for a in ARMS:
            ie, ee = np.array(load(t, a, "interp_nrmse")), np.array(load(t, a, "extrap_nrmse"))
            rec = load(t, a, "recovered")
            k = sum(1 for r in rec if r is True); n = len(rec)
            ci = cp(k, n) if a != "mlp" else (float("nan"), float("nan"))
            dv = int(sum(load(t, a, "diverged")))
            out["cells"][f"{t}_{a}"] = {"interp_median": float(np.median(ie)), "extrap_median": float(np.median(ee)), "recovered": k if a != "mlp" else None, "n": n, "diverged": dv, "recovery_ci": ci}
            lines.append(f"| {t} | {a} | {np.median(ie):.2e} | {np.median(ee):.2e} | " + (f"{k} [{ci[0]:.2f}, {ci[1]:.2f}]" if a != "mlp" else "n/a") + f" | {dv} |")
    ps, rows = [], []
    for t in CONF:
        d = np.log(np.maximum(load(t, "logmul_tern", "extrap_nrmse"), 1e-12)) - np.log(np.maximum(load(t, "logmul_dense", "extrap_nrmse"), 1e-12))
        n = len(d); m, se = d.mean(), d.std(ddof=1) / math.sqrt(n)
        tc = stats.t.ppf(0.975, n - 1)
        p = 2 * stats.t.sf(abs(m / se), n - 1)
        ptost = max(stats.t.sf((m + MARGIN) / se, n - 1), stats.t.cdf((m - MARGIN) / se, n - 1))
        rows.append({"task": t, "ratio": math.exp(m), "ci": [math.exp(m - tc * se), math.exp(m + tc * se)], "p_raw": float(p), "p_tost": float(ptost), "n": n})
        ps.append(p)
    adj = holm(np.array(ps))
    lines += ["", "Confirmatory: extrapolation nRMSE ratio logmul_tern / logmul_dense (paired by seed; < 1 = ternary better), Holm over 3, TOST margin ±10%", "",
              "| Task | ratio (95% CI) | p (raw) | p (Holm) | p (TOST) | verdict |", "|---|---|---|---|---|---|"]
    for r, ap in zip(rows, adj):
        diff = ap < 0.05 and abs(r["ratio"] - 1) >= 0.10
        verdict = "difference" if diff else ("equivalent" if r["p_tost"] < 0.05 else "inconclusive")
        r.update(p_holm=float(ap), verdict=verdict)
        out["confirmatory"][r["task"]] = r
        lines.append(f"| {r['task']} | {r['ratio']:.3g} [{r['ci'][0]:.3g}, {r['ci'][1]:.3g}] | {r['p_raw']:.4f} | {ap:.4f} | {r['p_tost']:.4f} | {verdict} |")
    rec_ok = {t: out["cells"][f"{t}_logmul_tern"]["recovered"] >= 8 for t in CONF}
    out["readability_criterion"] = {"per_task": rec_ok, "met": bool(all(rec_ok.values()))}
    lines += ["", f"Readability criterion (logmul_tern recovers the exact formula in at least 8 of 10 seeds on every one of the 3 representable tasks): **{'met' if all(rec_ok.values()) else 'not met'}** "
              f"({', '.join(f'{t}: {out['cells'][f'{t}_logmul_tern']['recovered']}/10' for t in CONF)})."]
    lines += ["", "Exploratory ternarization gap on interpolation (median interp nRMSE ratio logmul_tern / logmul_dense):", "", "| Task | ratio |", "|---|---|"]
    for t in TASKS:
        lines.append(f"| {t} | {out['cells'][f'{t}_logmul_tern']['interp_median'] / max(out['cells'][f'{t}_logmul_dense']['interp_median'], 1e-12):.3g} |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
