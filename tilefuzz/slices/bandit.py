"""Non-stationary rare-event-safe Bayesian discovery-rate bandit for adaptive fuzzing.

Optimizes expected novel bug species per GPU-second across five hierarchical
decision levels (slice, generation strategy, execution mode, target architecture,
and compiler stress transform):

1. Rare-event-safe Jeffreys-stabilized Empirical-Bayes prior (alpha0=0.5):
   prevents Beta(alpha << 1, beta) pole collapse at 0 when empirical bug rates
   are small (e.g. p_bar ~ 1e-3 in mature backends), while preserving exact
   Empirical-Bayes calibration of the prior mean E[theta] = p_eff.
2. Non-stationary discounted discovery tracking (gamma=0.985): reacts rapidly to
   newly struck bug veins and decays depleted arms smoothly even when core
   quarantine prevents old singleton bugs from repeating.
3. Empirical mode-mixture calibration (Law of Total Probability): estimates
   P(novel bug | novel proxy, mode) separately for 'exec' vs 'compile_only'
   modes with shrinkage toward the global rate, and weights each arm by its
   true empirical exec/compile_only mixture.
4. Idle-age posterior variance restoration (idle_gamma=0.992) + cold-start
   warmup: widens the Beta posterior of unvisited arms as global steps advance,
   guaranteeing strictly positive exploration probability (zero starvation)
   without a fixed epsilon.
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
    """Discounted discovery counts, mode mixture, and runtime for one bandit arm."""

    def __init__(self):
        self.tests = 0
        self.exec_tests = 0
        self.seconds = 0.0
        self.bug_species = Counter()
        self.proxy_species = Counter()
        self.proxy_total = 0
        # Non-stationary discounted statistics (immune to quarantined singleton lock-in).
        self.disc_n = 0.0
        self.disc_bugs = 0.0
        self.last_step = 0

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

    def exec_share(self) -> float:
        """Empirical share of executable (non-compile-only) tests in this arm."""
        return (self.exec_tests + 1.0) / (self.tests + 2.0)

    def observe(
        self,
        seconds: float,
        bug_species_id=None,
        proxy_features=None,
        mode: str = "exec",
        step: int = 0,
        gamma: float = 0.985,
    ) -> None:
        self.tests += 1
        if mode == "exec":
            self.exec_tests += 1
        sec = max(0.0, float(seconds))
        self.seconds = sec if self.tests == 1 else 0.9 * self.seconds + 0.1 * sec
        novel_bug = False
        if bug_species_id:
            novel_bug = bug_species_id not in self.bug_species
            self.bug_species[bug_species_id] += 1
        if proxy_features:
            self.proxy_species.update(proxy_features)
            self.proxy_total += len(proxy_features)
        self.disc_n = gamma * self.disc_n + 1.0
        self.disc_bugs = gamma * self.disc_bugs + (1.0 if novel_bug else 0.0)
        self.last_step = max(self.last_step, int(step))

    def snapshot(self) -> dict:
        return {
            "tests": self.tests,
            "exec_tests": self.exec_tests,
            "seconds": self.seconds,
            "bug_species": dict(self.bug_species),
            "proxy_species": dict(self.proxy_species),
            "proxy_total": self.proxy_total,
            "disc_n": self.disc_n,
            "disc_bugs": self.disc_bugs,
            "last_step": self.last_step,
        }

    @classmethod
    def restore(cls, data: dict) -> "ArmStats":
        arm = cls()
        arm.tests = int(data.get("tests", 0))
        arm.exec_tests = int(data.get("exec_tests", arm.tests))
        arm.seconds = float(data.get("seconds", 0.0))
        arm.bug_species = Counter(data.get("bug_species", {}))
        arm.proxy_species = Counter(data.get("proxy_species", {}))
        arm.proxy_total = int(data.get("proxy_total", sum(arm.proxy_species.values())))
        arm.disc_n = float(data.get("disc_n", arm.tests))
        arm.disc_bugs = float(data.get("disc_bugs", arm.bug_singletons()))
        arm.last_step = int(data.get("last_step", 0))
        return arm


class DiscoveryBandit:
    """Cost-aware Jeffreys-stabilized discounted Thompson Sampling bandit."""

    def __init__(
        self,
        arms=(),
        alpha0: float = 0.5,
        p_floor: float = 0.005,
        min_seconds: float = 0.2,
        gamma: float = 0.985,
        idle_gamma: float = 0.992,
        warmup: int = 2,
    ):
        self.arms = {name: ArmStats() for name in arms}
        self.alpha0 = float(alpha0)
        self.p_floor = float(p_floor)
        self.min_seconds = float(min_seconds)
        self.gamma = float(gamma)
        self.idle_gamma = float(idle_gamma)
        self.warmup = int(warmup)
        self.step = 0

    def _default_seconds(self) -> float:
        observed = [a.seconds for a in self.arms.values() if a.tests > 0 and a.seconds > 0]
        return sum(observed) / len(observed) if observed else 1.0

    def _prior_bug_prob(self, arm: ArmStats, mode, calibrator: NoveltyCalibrator, u_proxy: float) -> float:
        """Expected novel-bug prior via Law of Total Probability (exact mode or arm mixture)."""
        if mode == "mix":
            q1_e, q0_e = calibrator.q1_q0("exec")
            q1_c, q0_c = calibrator.q1_q0("compile_only")
            pe = q1_e * u_proxy + q0_e * (1.0 - u_proxy)
            pc = q1_c * u_proxy + q0_c * (1.0 - u_proxy)
            w = arm.exec_share()
            return w * pe + (1.0 - w) * pc
        q1, q0 = calibrator.q1_q0(mode)
        return q1 * u_proxy + q0 * (1.0 - u_proxy)

    def _posterior_params(self, name: str, mode, calibrator: NoveltyCalibrator):
        arm = self.arms.setdefault(name, ArmStats())
        u_proxy = arm.unseen_proxy()
        cost = max(arm.seconds if arm.tests > 0 and arm.seconds > 0 else self._default_seconds(), self.min_seconds)
        # Idle-age uncertainty inflation: unvisited arms smoothly recover prior variance -> zero starvation.
        idle = max(0, self.step - arm.last_step) if arm.tests > 0 else 0
        idle_w = self.idle_gamma**idle if idle > 0 else 1.0
        n_eff = arm.disc_n * idle_w
        if not calibrator.has_bug_signal():
            eff_s = n_eff * u_proxy
            alpha = max(self.alpha0, eff_s + self.alpha0)
            beta = max(self.alpha0, max(0.0, n_eff - eff_s) + self.alpha0)
        else:
            # Jeffreys shape floor (alpha0=0.5) prevents Beta(alpha<<1, beta) pole collapse
            # under rare bug discovery rates while matching prior mean E[theta] = p_eff.
            p_pred = self._prior_bug_prob(arm, mode, calibrator, u_proxy)
            p_eff = min(0.5, max(self.p_floor, p_pred))
            beta_prior = self.alpha0 * (1.0 - p_eff) / p_eff
            s_eff = min(n_eff, arm.disc_bugs * idle_w)
            alpha = self.alpha0 + s_eff
            beta = max(self.alpha0, beta_prior + max(0.0, n_eff - s_eff))
        return alpha, beta, cost

    def expected_rate(self, name: str, mode, calibrator: NoveltyCalibrator) -> float:
        """Posterior mean discovery rate per second (for reporting and diagnostics)."""
        alpha, beta, cost = self._posterior_params(name, mode, calibrator)
        return (alpha / (alpha + beta)) / cost

    def sample_rate(self, name: str, mode, calibrator: NoveltyCalibrator, rng=random) -> float:
        """Draw one Thompson-sampled discovery rate per second for arm `name`."""
        alpha, beta, cost = self._posterior_params(name, mode, calibrator)
        return rng.betavariate(alpha, beta) / cost

    def choose(self, eligible, mode_of, calibrator: NoveltyCalibrator, rng=random) -> str:
        """Select the eligible arm with warmup fairness, then Thompson-sampled rate/second."""
        candidates = list(eligible)
        if not candidates:
            raise ValueError("DiscoveryBandit.choose called with no eligible arms")
        if len(candidates) == 1:
            return candidates[0]
        if self.warmup > 0:
            cold = [n for n in candidates if self.arms.setdefault(n, ArmStats()).tests < self.warmup]
            if cold:
                min_t = min(self.arms[n].tests for n in cold)
                least = [n for n in cold if self.arms[n].tests == min_t]
                return rng.choice(least)
        best_arm, best_score = candidates[0], -1.0
        for name in candidates:
            mode = mode_of(name) if callable(mode_of) else mode_of
            score = self.sample_rate(name, mode, calibrator, rng)
            if score > best_score:
                best_arm, best_score = name, score
        return best_arm

    def observe(
        self,
        name: str,
        seconds: float,
        bug_species_id=None,
        proxy_features=None,
        mode: str = "exec",
    ) -> None:
        self.step += 1
        self.arms.setdefault(name, ArmStats()).observe(
            seconds, bug_species_id, proxy_features, mode=mode, step=self.step, gamma=self.gamma
        )

    def stats(self, mode_of, calibrator: NoveltyCalibrator) -> dict:
        out = {}
        for name, arm in self.arms.items():
            mode = mode_of(name) if callable(mode_of) else mode_of
            out[name] = {
                "tests": arm.tests,
                "mean_seconds": round(arm.seconds, 2),
                "bug_species": len(arm.bug_species),
                "disc_bugs": round(arm.disc_bugs, 3),
                "unseen_proxy": round(arm.unseen_proxy(), 4),
                "expected_rate": round(self.expected_rate(name, mode, calibrator), 5),
            }
        return out

    def snapshot(self) -> dict:
        return {
            "alpha0": self.alpha0,
            "p_floor": self.p_floor,
            "min_seconds": self.min_seconds,
            "gamma": self.gamma,
            "idle_gamma": self.idle_gamma,
            "warmup": self.warmup,
            "step": self.step,
            "arms": {name: arm.snapshot() for name, arm in self.arms.items()},
        }

    @classmethod
    def restore(cls, data: dict) -> "DiscoveryBandit":
        bandit = cls(
            alpha0=data.get("alpha0", 0.5),
            p_floor=data.get("p_floor", 0.005),
            min_seconds=data.get("min_seconds", 0.2),
            gamma=data.get("gamma", 0.985),
            idle_gamma=data.get("idle_gamma", 0.992),
            warmup=data.get("warmup", 2),
        )
        bandit.step = int(data.get("step", 0))
        for name, arm_data in (data.get("arms") or {}).items():
            bandit.arms[name] = ArmStats.restore(arm_data)
        return bandit


class ContextualDiscoveryBandit:
    """Hierarchical Empirical-Bayes contextual bandit with partial pooling (Pillar 9).

    Models conditional discovery rates theta_{c, a} for (context c, arm a) pairs
    (e.g., slice x transform or slice x target) by shrinking each conditional Beta
    posterior toward the marginal DiscoveryBandit posterior mean p_marg(a) with a
    Jeffreys shape floor (alpha0=0.5). Cold (c, a) pairs inherit the marginal rate
    with zero cold-start curse of dimensionality, while active pairs rapidly adapt
    to context-specific bug veins and decay when saturated.
    """

    def __init__(
        self,
        arms=(),
        alpha0: float = 0.5,
        p_floor: float = 0.005,
        min_seconds: float = 0.2,
        gamma: float = 0.985,
        idle_gamma: float = 0.99,
        warmup: int = 1,
        marg_weight: float = 0.7,
    ):
        self.marginal = DiscoveryBandit(
            arms=arms,
            alpha0=alpha0,
            p_floor=p_floor,
            min_seconds=min_seconds,
            gamma=gamma,
            idle_gamma=idle_gamma,
            warmup=warmup,
        )
        self.cond = {}  # (context, arm) -> ArmStats
        self.marg_weight = float(marg_weight)

    @property
    def arms(self):
        return self.marginal.arms

    @property
    def step(self):
        return self.marginal.step

    def _cond_posterior_params(self, context: str, name: str, mode, calibrator: NoveltyCalibrator):
        m = self.marginal
        ma, mb, m_cost = m._posterior_params(name, mode, calibrator)
        p_marg = ma / (ma + mb)
        c_arm = self.cond.get((context, name))
        if c_arm is None or c_arm.tests <= 0:
            return ma, mb, m_cost

        u_proxy = c_arm.unseen_proxy()
        p_proxy = m._prior_bug_prob(c_arm, mode, calibrator, u_proxy) if calibrator.has_bug_signal() else p_marg
        p_prior = self.marg_weight * p_marg + (1.0 - self.marg_weight) * p_proxy
        p_eff = min(0.5, max(m.p_floor, p_prior))
        beta_prior = m.alpha0 * (1.0 - p_eff) / p_eff

        idle = max(0, m.step - c_arm.last_step)
        idle_w = m.idle_gamma**idle if idle > 0 else 1.0
        n_eff = c_arm.disc_n * idle_w
        s_eff = min(n_eff, c_arm.disc_bugs * idle_w)

        alpha = m.alpha0 + s_eff
        beta = max(m.alpha0, beta_prior + max(0.0, n_eff - s_eff))
        cost = max(c_arm.seconds if c_arm.seconds > 0 else m_cost, m.min_seconds)
        return alpha, beta, cost

    def expected_rate(self, context: str, name: str, mode, calibrator: NoveltyCalibrator) -> float:
        alpha, beta, cost = self._cond_posterior_params(context, name, mode, calibrator)
        return (alpha / (alpha + beta)) / cost

    def choose(self, context: str, eligible, mode_of, calibrator: NoveltyCalibrator, rng=random) -> str:
        candidates = list(eligible)
        if not candidates:
            raise ValueError("ContextualDiscoveryBandit.choose called with no eligible arms")
        if len(candidates) == 1:
            return candidates[0]
        # Marginal warmup ensures every global arm is explored before contextual specialization.
        if self.marginal.warmup > 0:
            cold = [n for n in candidates if self.marginal.arms.setdefault(n, ArmStats()).tests < self.marginal.warmup]
            if cold:
                min_t = min(self.marginal.arms[n].tests for n in cold)
                least = [n for n in cold if self.marginal.arms[n].tests == min_t]
                return rng.choice(least)
        best_arm, best_score = candidates[0], -1.0
        for name in candidates:
            mode = mode_of(name) if callable(mode_of) else mode_of
            alpha, beta, cost = self._cond_posterior_params(context, name, mode, calibrator)
            score = rng.betavariate(alpha, beta) / cost
            if score > best_score:
                best_arm, best_score = name, score
        return best_arm

    def observe(
        self,
        context: str,
        name: str,
        seconds: float,
        bug_species_id=None,
        proxy_features=None,
        mode: str = "exec",
    ) -> None:
        self.marginal.observe(name, seconds, bug_species_id, proxy_features, mode=mode)
        self.cond.setdefault((context, name), ArmStats()).observe(
            seconds, bug_species_id, proxy_features, mode=mode, step=self.marginal.step, gamma=self.marginal.gamma
        )

    def stats(self, mode_of, calibrator: NoveltyCalibrator) -> dict:
        out = self.marginal.stats(mode_of, calibrator)
        # Attach top active contextual pairs for research telemetry.
        top_ctx = sorted(
            ((ctx, arm, st) for (ctx, arm), st in self.cond.items() if st.tests >= 3),
            key=lambda item: (len(item[2].bug_species), item[2].disc_bugs, item[2].tests),
            reverse=True,
        )[:12]
        out["_contextual_top"] = [
            {
                "context": ctx,
                "arm": arm,
                "tests": st.tests,
                "bug_species": len(st.bug_species),
                "disc_bugs": round(st.disc_bugs, 3),
                "expected_rate": round(
                    self.expected_rate(ctx, arm, mode_of(arm) if callable(mode_of) else mode_of, calibrator), 5
                ),
            }
            for ctx, arm, st in top_ctx
        ]
        return out

    def snapshot(self) -> dict:
        data = self.marginal.snapshot()
        data["marg_weight"] = self.marg_weight
        data["cond"] = {f"{ctx}|{arm}": st.snapshot() for (ctx, arm), st in self.cond.items()}
        return data

    @classmethod
    def restore(cls, data: dict) -> "ContextualDiscoveryBandit":
        # Backward-compatible with flat DiscoveryBandit snapshots (missing 'cond').
        cb = cls(
            alpha0=data.get("alpha0", 0.5),
            p_floor=data.get("p_floor", 0.005),
            min_seconds=data.get("min_seconds", 0.2),
            gamma=data.get("gamma", 0.985),
            idle_gamma=data.get("idle_gamma", 0.99),
            warmup=data.get("warmup", 1),
            marg_weight=data.get("marg_weight", 0.7),
        )
        cb.marginal = DiscoveryBandit.restore(data)
        for key, st_data in (data.get("cond") or {}).items():
            if "|" in key:
                ctx, arm = key.split("|", 1)
                cb.cond[(ctx, arm)] = ArmStats.restore(st_data)
        return cb
