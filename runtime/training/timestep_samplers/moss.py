"""MOSS timestep distributions on the 1000-step grid.

``moss_logit_normal`` is kohya's first approximation. ``moss_truncated_logit_normal`` is the
final interval of the MOSS-Image pre-training (technical report eq. 4), sampled exactly:

    S = 1 - sigmoid(Z), Z ~ N(mu, s^2);  F(x) = Pr(S <= x) = 1 - Phi((log((1 - x) / x) - mu) / s)
    sigma_j = j / T;  p_j = (1 - rho) * (F(a * j / T) - F(a * (j - 1) / T)) / F(a) + rho / T

The cutoff ``a`` drops the noisiest samples, the rest is stretched back over the whole grid,
and ``rho`` of the samples are uniform, so the low-noise end is never empty.

``moss_staged`` walks the whole table of the report instead of only its last interval: each stage
has its own mean, width, cutoff, a share of samples at pure noise and a static shift of the grid
(sigma -> shift * sigma / (1 + (shift - 1) * sigma)). The report switches at fixed updates of a
very long run; here a stage takes the same share of whatever length the LoRA run has.
"""
import torch
from .baseline import BaselineTimestepSampler


class MossTimestepSampler(BaselineTimestepSampler):
    def __init__(self, mean=-1.09, std=0.95, schedule_shift=1.0):
        super().__init__()
        self.mean, self.std = float(mean), float(std)
        self.schedule_shift = float(schedule_shift)

    def sample(self, bs, device, *, token_counts=None):
        u = torch.sigmoid(torch.randn(bs, device=device) * self.std + self.mean)
        t = (1000 - (u * 1000).long()).float().div(1000)
        t = self.schedule_shift * t / (1 + (self.schedule_shift - 1) * t)
        return t.clamp(0.001, 0.999)

    def status(self):
        return {"kind": "moss_logit_normal", "mean": self.mean, "std": self.std, "schedule_shift": self.schedule_shift}


class MossTruncatedTimestepSampler(BaselineTimestepSampler):
    def __init__(self, mean=-1.09, std=0.95, cutoff=0.95, uniform=0.01, steps=1000):
        super().__init__()
        self.mean, self.std = float(mean), float(std)
        self.cutoff, self.uniform = float(cutoff), float(uniform)
        self.steps = int(steps)
        normal = torch.distributions.Normal(0.0, 1.0)
        x = (torch.arange(1, self.steps + 1, dtype=torch.float64) / self.steps * self.cutoff).clamp(max=1 - 1e-12)
        cdf = 1 - normal.cdf((torch.log((1 - x) / x) - self.mean) / self.std)
        bins = torch.diff(cdf, prepend=torch.zeros(1, dtype=torch.float64)) / cdf[-1]
        self.probs = ((1 - self.uniform) * bins + self.uniform / self.steps).float()

    def sample(self, bs, device, *, token_counts=None):
        index = torch.multinomial(self.probs.to(device), bs, replacement=True)
        return (index + 1).float().div(self.steps)

    def status(self):
        return {"kind": "moss_truncated_logit_normal", "mean": self.mean, "std": self.std,
                "cutoff": self.cutoff, "uniform": self.uniform}


#: (mean, std, shift, cutoff, share of samples at pure noise), MOSS-Image report, 1024px interval
MOSS_STAGES = (
    (0.0, 1.0, 3.0, 1.0, 0.01),
    (-1.45, 1.05, 1.0, 1.0, 0.01),
    (-1.45, 1.05, 1.0, 0.95, 0.0),
    (-1.09, 0.95, 1.0, 0.95, 0.0),
)
MOSS_STAGE_SHARES = (0.45, 0.215, 0.215, 0.12)


class MossStagedTimestepSampler(BaselineTimestepSampler):
    """``MOSS_STAGES`` one after another; the stage follows the optimizer step."""

    def __init__(self, total_steps, shares=MOSS_STAGE_SHARES, uniform=0.01, steps=1000):
        super().__init__()
        shares = [float(s) for s in shares]
        if len(shares) != len(MOSS_STAGES) or min(shares) < 0 or sum(shares) <= 0:
            raise ValueError(f"moss_stage_shares needs {len(MOSS_STAGES)} non-negative numbers, got {shares}")
        self.total_steps = max(1, int(total_steps or 1))
        self.shares = [s / sum(shares) for s in shares]
        self.uniform, self.steps = float(uniform), int(steps)
        self.starts, done = [], 0.0
        for share in self.shares:
            self.starts.append(round(done * self.total_steps))
            done += share
        self.stages = [self._stage(*stage) for stage in MOSS_STAGES]
        self._step = 0

    def _stage(self, mean, std, shift, cutoff, p_full):
        probs = MossTruncatedTimestepSampler(mean, std, cutoff, self.uniform, self.steps).probs * (1 - p_full)
        probs[-1] += p_full
        grid = torch.arange(1, self.steps + 1, dtype=torch.float32) / self.steps
        return probs, shift * grid / (1 + (shift - 1) * grid)

    @property
    def stage(self):
        return max(i for i, start in enumerate(self.starts) if start <= self._step)

    def sample(self, bs, device, *, token_counts=None):
        probs, sigma = self.stages[self.stage]
        index = torch.multinomial(probs.to(device), bs, replacement=True)
        return sigma.to(device)[index]

    def maybe_refresh(self, global_step):
        self._step = int(global_step)

    def state_dict(self):
        return {"step": self._step}

    def load_state_dict(self, state):
        self._step = int(state.get("step", self._step))

    def status(self):
        return {"kind": "moss_staged", "stage": self.stage + 1, "starts": list(self.starts)}


def build_staged(args, total_steps):
    return MossStagedTimestepSampler(total_steps,
                                     getattr(args, "moss_stage_shares", None) or MOSS_STAGE_SHARES,
                                     getattr(args, "moss_timestep_uniform", 0.01))


def build_truncated(args, total_steps):
    return MossTruncatedTimestepSampler(getattr(args, "moss_timestep_mean", -1.09),
                                        getattr(args, "moss_timestep_std", 0.95),
                                        getattr(args, "moss_timestep_cutoff", 0.95),
                                        getattr(args, "moss_timestep_uniform", 0.01))


def build(args, total_steps):
    return MossTimestepSampler(getattr(args, "moss_timestep_mean", -1.09),
                               getattr(args, "moss_timestep_std", 0.95),
                               getattr(args, "timestep_schedule_shift", 1.0))
