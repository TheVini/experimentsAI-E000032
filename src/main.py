"""E000032 entry point: python -m src.main --stage smoke|tune|final [--task T] [--arm A]"""
import argparse, json, math, time, zlib
from pathlib import Path

import numpy as np
import torch
import yaml

from . import runlog
from .model import Net, NMU

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
P = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml", encoding="utf-8"))
DEV = "cuda"
TASKS, ARMS = P["tasks"], P["arms"]


def draw(task, seed, n, lo, hi):
    g = torch.Generator().manual_seed(seed * 7919 + zlib.crc32(task.encode()) % 100000 + n)
    x = torch.exp(torch.empty(n, P["d_inputs"]).uniform_(math.log(lo), math.log(hi), generator=g))
    a = torch.tensor(TASKS[task], dtype=torch.float32)
    return x.to(DEV), torch.prod(x ** a, dim=1).to(DEV)


def data(task, seed):
    lo, hi = P["train_range"]
    xt, yt = draw(task, seed, P["n_train"], lo, hi)
    xv, yv = draw(task, seed + 10**6, P["n_val"], lo, hi)
    xi, yi = draw(task, seed + 2 * 10**6, P["n_test"], lo, hi)
    xe, ye = draw(task, seed + 3 * 10**6, P["n_test"], *P["extrap_range"])
    return xt, yt, xv, yv, xi, yi, xe, ye


def nrmse(pred, y):
    return float(torch.sqrt(((pred - y) ** 2).mean()) / y.std())


def sample_trials(task, arm):
    rng = np.random.default_rng([P["sampler_seed"], zlib.crc32(f"{task}_{arm}".encode())])
    u = rng.uniform(size=(P["n_trials"], 3))
    lo3, hi3 = P["space"]["third"][arm]
    out = []
    for q in u:
        f = lambda lo, hi, v: float(math.exp(math.log(lo) + v * (math.log(hi) - math.log(lo))))
        out.append({"lr": f(*P["space"]["lr"], q[0]), "wd": f(*P["space"]["wd"], q[1]), "third": f(lo3, hi3, q[2])})
    return out


def train_one(task, arm, cfg, seed, eval_on):
    torch.manual_seed(seed)
    xt, yt, xv, yv, xi, yi, xe, ye = data(task, seed)
    model = Net(arm, P["d_inputs"], P["units"], cfg["third"]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps = P["steps"]
    ystd = yt.std()
    t0 = time.monotonic()
    diverged = False
    for s in range(steps):
        f = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps))
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * f
        pred = model(xt)
        loss = ((pred - yt) ** 2).mean() / ystd**2
        if arm == "nmu":
            loss = loss + cfg["third"] * model.unit.reg()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s % 50 == 0 and not math.isfinite(loss.item()):
            diverged = True
            break
    secs = time.monotonic() - t0
    model.eval()
    with torch.no_grad():
        res = {"val_nrmse": nrmse(model(xv), yv), "interp_nrmse": nrmse(model(xi), yi), "extrap_nrmse": nrmse(model(xe), ye),
               "recovered": model.recovered(TASKS[task], xt), "train_seconds": secs}
    for k in ("val_nrmse", "interp_nrmse", "extrap_nrmse"):
        if not math.isfinite(res[k]):
            res[k], diverged = 1e6, True
    res["diverged"] = diverged
    res["loss"] = math.log10(max(res["val_nrmse"], 1e-9)) if eval_on == "val" else math.log10(max(res["extrap_nrmse"], 1e-9))
    return res


def run_logged(name, fn):
    info = runlog.start_info()
    t0 = time.monotonic()
    status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("val_nrmse", "interp_nrmse", "extrap_nrmse", "recovered", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "tune", "final"], required=True)
    ap.add_argument("--task", choices=list(TASKS))
    ap.add_argument("--arm", choices=ARMS)
    a = ap.parse_args()
    tasks, arms = ([a.task] if a.task else list(TASKS)), ([a.arm] if a.arm else ARMS)
    for d in ("tune", "confirm", "final"):
        (RES / d).mkdir(parents=True, exist_ok=True)
    for task in tasks:
        for arm in arms:
            cells = f"{task}_{arm}"
            if a.stage == "smoke":
                cfg = sample_trials(task, arm)[0]
                r = run_logged(f"smoke-{cells}", lambda: train_one(task, arm, cfg, 0, "val"))
                print(cells, {k: r[k] for k in ("val_nrmse", "interp_nrmse", "extrap_nrmse", "recovered", "train_seconds")}, flush=True)
            elif a.stage == "tune":
                for i, cfg in enumerate(sample_trials(task, arm)):
                    out = RES / "tune" / f"{cells}_trial{i:02d}.json"
                    if not out.exists():
                        r = run_logged(f"tune-{cells}-t{i}", lambda: train_one(task, arm, cfg, P["tune_seed"], "val"))
                        out.write_text(json.dumps({"task": task, "arm": arm, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                trials = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{cells}_trial*.json"))]
                for t in sorted(trials, key=lambda t: t["val_nrmse"])[: P["confirm_top"]]:
                    for sd in P["confirm_seeds"]:
                        out = RES / "confirm" / f"{cells}_trial{t['trial']:02d}_seed{sd}.json"
                        if not out.exists():
                            r = run_logged(f"confirm-{cells}-t{t['trial']}-s{sd}", lambda: train_one(task, arm, t["cfg"], sd, "val"))
                            out.write_text(json.dumps({"task": task, "arm": arm, "trial": t["trial"], "seed": sd, "cfg": t["cfg"], **r}, indent=1), encoding="utf-8")
                print(cells, "tuned", flush=True)
            else:
                trials = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{cells}_trial*.json"))]
                top = sorted(trials, key=lambda t: t["val_nrmse"])[: P["confirm_top"]]

                def mean_val(t):
                    v = [math.log(max(t["val_nrmse"], 1e-9))] + [math.log(max(json.loads((RES / "confirm" / f"{cells}_trial{t['trial']:02d}_seed{sd}.json").read_text(encoding="utf-8"))["val_nrmse"], 1e-9)) for sd in P["confirm_seeds"]]
                    return float(np.mean(v))
                best = min(top, key=mean_val)
                (ROOT / "configs").mkdir(exist_ok=True)
                (ROOT / "configs" / f"best_{cells}.yaml").write_text(yaml.safe_dump({"task": task, "arm": arm, "trial": best["trial"], "mean_log_val_nrmse": mean_val(best), **best["cfg"]}), encoding="utf-8")
                for seed in P["final_seeds"]:
                    out = RES / "final" / f"{cells}_seed{seed}.json"
                    if not out.exists():
                        r = run_logged(f"final-{cells}-s{seed}", lambda: train_one(task, arm, best["cfg"], seed, "test"))
                        out.write_text(json.dumps({"task": task, "arm": arm, "seed": seed, "cfg": best["cfg"], **r}, indent=1), encoding="utf-8")
                print(cells, "final done", flush=True)


if __name__ == "__main__":
    main()
