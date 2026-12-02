"""Cost-aware Bayesian discovery-rate bandit for adaptive slice scheduling.

Replaces hand-tuned scheduling weights (epsilon, warmup, mutate_prob, target_prob,
and alpha/beta proxy weights) with a single statistical objective: expected novel
bug species discovered per GPU-second.

Three components:
1. Good-Turing unseen probability for both bug species and dense proxy features
   (lowering features / knob-pair cells), naturally decaying depleted arms to 0.
2. Empirical calibration of P(novel bug | novel proxy, mode) and
   P(novel bug | repeat proxy, mode) via the Law of Total Probability, placing
   zero-bug arms on the same probability scale as bug-producing arms without
   arbitrary proxy weights.
3. Empirical-Bayes Beta posterior + cost-aware Thompson Sampling (p_tilde / sec),
   automatically balancing exploration of under-sampled arms and exploitation of
   fast, high-yield arms.
"""
from collections import Counter
import random

from .runtime import _SLICE_TARGETS

_CUDA_CAPABILITY = None


def _host_cuda_capability():
    """Cached (major, minor) of the local GPU, or None when running CPU-only."""
    global _CUDA_CAPABILITY
    if _CUDA_CAPABILITY is None:
        try:
            import torch

            if torch.cuda.is_available():
                _CUDA_CAPABILITY = tuple(torch.cuda.get_device_capability())
            else:
                _CUDA_CAPABILITY = ()
        except Exception:
            _CUDA_CAPABILITY = ()
    return _CUDA_CAPABILITY or None


def target_mode(target: str, backend: str) -> str:
    """Execution mode ('exec' or 'compile_only') for a compilation target."""
    if not target or target == "native":
        return "exec"
    if backend == "cutile":
        return "compile_only"
    spec = _SLICE_TARGETS.get(target)
    if spec is None:
        return "compile_only"
    kind, arch, _ = spec
    cap = _host_cuda_capability()
    if cap and kind == "cuda" and arch // 10 == cap[0] and arch % 10 <= cap[1]:
        return "exec"
    return "compile_only"


class NoveltyCalibrator:
    """Empirical P(novel bug | proxy novelty, execution mode) with global shrinkage."""

    def __init__(self):
        self.stats = {
            "exec": {"novel_tests": 0, "novel_bugs": 0, "repeat_tests": 0, "repeat_bugs": 0},
            "compile_only": {"novel_tests": 0, "novel_bugs": 0, "repeat_tests": 0, "repeat_bugs": 0},
        }

    def observe(self, mode: str, novel_proxy: bool, novel_bug: bool) -> None:
        bucket = self.stats.setdefault(
            mode, {"novel_tests": 0, "novel_bugs": 0, "repeat_tests": 0, "repeat_bugs": 0}
        )
        if novel_proxy:
            bucket["novel_tests"] += 1
            if novel_bug:
                bucket["novel_bugs"] += 1
        else:
            bucket["repeat_tests"] += 1
            if novel_bug:
                bucket["repeat_bugs"] += 1

    def total_bugs(self) -> int:
        return sum(b["novel_bugs"] + b["repeat_bugs"] for b in self.stats.values())

    def has_bug_signal(self) -> bool:
        return self.total_bugs() > 0

    def _global_q1_q0(self):
        nt = sum(b["novel_tests"] for b in self.stats.values())
        nb = sum(b["novel_bugs"] for b in self.stats.values())
        rt = sum(b["repeat_tests"] for b in self.stats.values())
        rb = sum(b["repeat_bugs"] for b in self.stats.values())
        total_tests = nt + rt
        total_bugs = nb + rb
        if total_bugs <= 0:
            rate = 1.0 / (total_tests + 2.0)
            return rate, rate
        p_bar = total_bugs / max(1, total_tests)
        prior = 2.0
        q1 = (nb + prior * p_bar) / (nt + prior)
        q0 = (rb + prior * p_bar) / (rt + prior)
        return q1, q0

    def q1_q0(self, mode: str):
        """Conditional novel-bug probabilities (q1, q0) for `mode`, shrunk toward global."""
        gq1, gq0 = self._global_q1_q0()
        b = self.stats.get(mode)
        if not b:
            return gq1, gq0
        prior = 2.0
        q1 = (b["novel_bugs"] + prior * gq1) / (b["novel_tests"] + prior)
        q0 = (b["repeat_bugs"] + prior * gq0) / (b["repeat_tests"] + prior)
        return q1, q0

    def summary(self) -> dict:
        out = {}
        for mode, b in self.stats.items():
            q1, q0 = self.q1_q0(mode)
            out[mode] = {**b, "q1": round(q1, 6), "q0": round(q0, 6)}
        return out

    def snapshot(self) -> dict:
        return {mode: dict(b) for mode, b in self.stats.items()}

    @classmethod
    def restore(cls, data: dict) -> "NoveltyCalibrator":
        cal = cls()
        for mode, b in (data or {}).items():
            cal.stats[mode] = {
                "novel_tests": int(b.get("novel_tests", 0)),
                "novel_bugs": int(b.get("novel_bugs", 0)),
                "repeat_tests": int(b.get("repeat_tests", 0)),
                "repeat_bugs": int(b.get("repeat_bugs", 0)),
            }
        return cal


class ArmStats:
    """Good-Turing species counts and moving-average runtime for one bandit arm."""

    def __init__(self):
        self.tests = 0
        self.seconds = 0.0
        self.bug_species = Counter()
        self.proxy_species = Counter()
        self.proxy_total = 0

    def bug_singletons(self) -> int:
        return sum(1 for c in self.bug_species.values() if c == 1)

    def proxy_singletons(self) -> int:
        return sum(1 for c in self.proxy_species.values() if c == 1)

    def unseen_proxy(self) -> float:
        """Good-Turing unseen mass of a proxy-feature draw (f1 / M), in [0, 1]."""
        if self.tests <= 0:
            return 1.0
        if self.proxy_total <= 0:
            return 0.0
        return self.proxy_singletons() / self.proxy_total

    def observe(self, seconds: float, bug_species_id=None, proxy_features=None) -> None:
        self.tests += 1
        sec = max(0.0, float(seconds))
        self.seconds = sec if self.tests == 1 else 0.9 * self.seconds + 0.1 * sec
        if bug_species_id:
            self.bug_species[bug_species_id] += 1
        if proxy_features:
            self.proxy_species.update(proxy_features)
            self.proxy_total += len(proxy_features)

    def snapshot(self) -> dict:
        return {
            "tests": self.tests,
            "seconds": self.seconds,
            "bug_species": dict(self.bug_species),
            "proxy_species": dict(self.proxy_species),
            "proxy_total": self.proxy_total,
        }

    @classmethod
    def restore(cls, data: dict) -> "ArmStats":
        arm = cls()
        arm.tests = int(data.get("tests", 0))
        arm.seconds = float(data.get("seconds", 0.0))
        arm.bug_species = Counter(data.get("bug_species", {}))
        arm.proxy_species = Counter(data.get("proxy_species", {}))
        arm.proxy_total = int(data.get("proxy_total", sum(arm.proxy_species.values())))
        return arm


class DiscoveryBandit:
    """Cost-aware Thompson Sampling bandit over a set of discrete arms."""

    def __init__(self, arms=(), m0: float = 2.0, min_seconds: float = 0.2):
        self.arms = {name: ArmStats() for name in arms}
        self.m0 = float(m0)
        self.min_seconds = float(min_seconds)

    def _default_seconds(self) -> float:
        observed = [a.seconds for a in self.arms.values() if a.tests > 0 and a.seconds > 0]
        return sum(observed) / len(observed) if observed else 1.0

    def expected_rate(self, name: str, mode: str, calibrator: NoveltyCalibrator) -> float:
        """Posterior mean discovery rate per second (for reporting and diagnostics)."""
        arm = self.arms.setdefault(name, ArmStats())
        n = arm.tests
        u_proxy = arm.unseen_proxy()
        cost = max(arm.seconds if arm.tests > 0 and arm.seconds > 0 else self._default_seconds(), self.min_seconds)
        if not calibrator.has_bug_signal():
            eff = n * u_proxy
            mean_p = (eff + 1.0) / (n + 2.0)
        else:
            q1, q0 = calibrator.q1_q0(mode)
            p_pred = q1 * u_proxy + q0 * (1.0 - u_proxy)
            f1_bug = min(n, arm.bug_singletons())
            mean_p = (f1_bug + self.m0 * p_pred) / (n + self.m0)
        return mean_p / cost

    def sample_rate(self, name: str, mode: str, calibrator: NoveltyCalibrator, rng=random) -> float:
        """Draw one Thompson-sampled discovery rate per second for arm `name`."""
        arm = self.arms.setdefault(name, ArmStats())
        n = arm.tests
        u_proxy = arm.unseen_proxy()
        cost = max(arm.seconds if arm.tests > 0 and arm.seconds > 0 else self._default_seconds(), self.min_seconds)
        if not calibrator.has_bug_signal():
            eff = n * u_proxy
            alpha = max(1e-3, eff + 1.0)
            beta = max(1e-3, max(0.0, n - eff) + 1.0)
        else:
            q1, q0 = calibrator.q1_q0(mode)
            p_pred = q1 * u_proxy + q0 * (1.0 - u_proxy)
            f1_bug = min(n, arm.bug_singletons())
            alpha = max(1e-3, f1_bug + self.m0 * p_pred)
            beta = max(1e-3, max(0.0, n - f1_bug) + self.m0 * (1.0 - p_pred))
        return rng.betavariate(alpha, beta) / cost

    def choose(self, eligible, mode_of, calibrator: NoveltyCalibrator, rng=random) -> str:
        """Select the eligible arm with the highest sampled discovery rate per second."""
        candidates = list(eligible)
        if not candidates:
            raise ValueError("DiscoveryBandit.choose called with no eligible arms")
        if len(candidates) == 1:
            return candidates[0]
        best_arm, best_score = candidates[0], -1.0
        for name in candidates:
            mode = mode_of(name) if callable(mode_of) else mode_of
            score = self.sample_rate(name, mode, calibrator, rng)
            if score > best_score:
                best_arm, best_score = name, score
        return best_arm

    def observe(self, name: str, seconds: float, bug_species_id=None, proxy_features=None) -> None:
        self.arms.setdefault(name, ArmStats()).observe(seconds, bug_species_id, proxy_features)

    def stats(self, mode_of, calibrator: NoveltyCalibrator) -> dict:
        out = {}
        for name, arm in self.arms.items():
            mode = mode_of(name) if callable(mode_of) else mode_of
            out[name] = {
                "tests": arm.tests,
                "mean_seconds": round(arm.seconds, 2),
                "bug_species": len(arm.bug_species),
                "bug_singletons": arm.bug_singletons(),
                "unseen_proxy": round(arm.unseen_proxy(), 4),
                "expected_rate": round(self.expected_rate(name, mode, calibrator), 5),
            }
        return out

    def snapshot(self) -> dict:
        return {
            "m0": self.m0,
            "min_seconds": self.min_seconds,
            "arms": {name: arm.snapshot() for name, arm in self.arms.items()},
        }

    @classmethod
    def restore(cls, data: dict) -> "DiscoveryBandit":
        bandit = cls(m0=data.get("m0", 2.0), min_seconds=data.get("min_seconds", 0.2))
        for name, arm_data in (data.get("arms") or {}).items():
            bandit.arms[name] = ArmStats.restore(arm_data)
        return bandit
