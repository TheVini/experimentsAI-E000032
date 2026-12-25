import torch
import torch.nn as nn


def ste(w, q):
    return w + (q - w).detach()


class LogMul(nn.Module):
    """K product units over positive inputs: z_k = exp(sum_i W_ki log x_i); W dense (float) or ternary {-1, 0, +1} with straight-through gradients."""

    def __init__(self, d, k, ternary, init_std):
        super().__init__()
        self.ternary = ternary
        self.W = nn.Parameter(torch.randn(k, d) * init_std)

    def exponents(self):
        return torch.clamp(torch.round(self.W), -1, 1) if self.ternary else self.W

    def forward(self, x):
        W = ste(self.W, self.exponents().detach()) if self.ternary else self.W
        return torch.exp(torch.log(x) @ W.T)


class NMU(nn.Module):
    """Neural multiplication unit (Madsen and Johansen 2020): z_k = prod_i (m_ki x_i + 1 - m_ki), m clipped to [0, 1]. Cannot divide."""

    def __init__(self, d, k, init_std):
        super().__init__()
        self.m = nn.Parameter(0.5 + torch.randn(k, d) * init_std * 0.5)

    def mask(self):
        return self.m.clamp(0, 1)

    def forward(self, x):
        m = self.mask()
        return torch.prod(m[None] * x[:, None, :] + 1 - m[None], dim=-1)

    def reg(self):
        m = self.mask()
        return torch.minimum(m, 1 - m).sum()


class Net(nn.Module):
    def __init__(self, arm, d, k, third):
        super().__init__()
        self.arm = arm
        if arm in ("logmul_dense", "logmul_tern"):
            self.unit = LogMul(d, k, arm == "logmul_tern", third)
            self.out = nn.Linear(k, 1)
        elif arm == "nmu":
            self.unit = NMU(d, k, 0.5)
            self.out = nn.Linear(k, 1)
        else:                                                        # mlp, 64-64 SiLU as in E000012/E000019
            self.net = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
            for m in self.net:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=third)

    def forward(self, x):
        if self.arm == "mlp":
            return self.net(torch.log(x)).squeeze(-1)                # same log-input as the product units
        return self.out(self.unit(x)).squeeze(-1)

    @torch.no_grad()
    def recovered(self, truth, xs):
        """Exact recovery of the formula: the dominant unit (largest |readout| x std of its output on xs) has exponents equal to `truth`
        (for dense exponents: every entry within 0.1 of the integer, and the integer vector equals truth), and the other units carry
        under 5% of the dominant contribution. Not defined for the mlp (returns None) and for the nmu on formulas with negative exponents (returns False)."""
        if self.arm == "mlp":
            return None
        z = self.unit(xs)
        contrib = self.out.weight[0].abs() * z.std(0)
        k = int(contrib.argmax())
        others = float(contrib.sum() - contrib[k])
        if others > 0.05 * float(contrib[k]):
            return False
        if self.arm == "nmu":
            row = self.unit.mask()[k]
        else:
            row = self.unit.exponents()[k] if self.arm == "logmul_tern" else self.unit.W[k]
        near = bool(((row - row.round()).abs() <= 0.1).all())
        return bool(near and torch.equal(row.round().long(), torch.tensor(truth, device=row.device)))
