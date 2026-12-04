"""Adaptive scheduling over feature slices, strategies, targets, and compiler stress modes.

Supports three scheduler modes:
- 'stads' (default): Good-Turing / STADS expected discovery per second across
  slices (Böhme, TOSEM'18), AETG greedy pairwise knob selection within a slice
  (Cohen et al., TSE'97), Zest/FairFuzz rarity-weighted lowering-seed mutation,
  and known-core / known-mechanism quarantine.
- 'bayesian': Non-stationary discounted Bayesian discovery-rate Thompson Sampling
  (tilefuzz.slices.bandit) unifying slice selection, generation strategy
  ({aetg, mutate_seed, mutate_interesting, crossover}), target selection, and
  compiler-stress regime ({default, opt_bundle, emi, emi_and_opt}) under expected
  novel bug species per GPU-second, with inverse-frequency pair + 3-way core-triple
  novelty candidate scoring and idle-age anti-starvation.
- 'uniform': Uniform random slice and knob sampling baseline for ablation.
"""
from collections import Counter
import itertools
import random
import zlib

from tilefuzz.triage import NOISE_ROOTS, species

from . import SLICES, available, path_features
from .bandit import ContextualDiscoveryBandit, DiscoveryBandit, NoveltyCalibrator, target_mode
from .base import (
    CONFIG_KNOBS,
    DEFAULT_CONFIG_PROB,
    HIP_TARGETS,
    PDL_TARGETS,
    TARGETS,
    drop_inert_configs,
)
from .knob_schema import SCHEMA_TRIPLE_KNOBS, SYMMETRIC_KNOB_PAIRS

SCHEDULER_MODES = ("stads", "bayesian", "uniform")
STRATEGIES = ("aetg", "mutate_seed", "mutate_interesting", "crossover", "mutate_core_boundary")
TRANSFORMS = ("default", "opt_bundle", "emi", "emi_and_opt")

# High-impact core and compiler-stress knobs used for 3-way interaction novelty.
_TRIPLE_KNOBS = SCHEMA_TRIPLE_KNOBS | frozenset((
    "dt", "in_dt", "out_dt", "mma_dt", "acc",
    "op", "kind", "fn", "layout", "regime", "mode", "case", "loop", "stage",
    "stage2", "stage3", "mid_stage",
))


def pairs(params):
    items = sorted((k, str(v)) for k, v in params.items())
    return {f"{a}={x}&{b}={y}" for (a, x), (b, y) in itertools.combinations(items, 2)}


def core_triples(params):
    """3-way interaction tuples over high-impact semantic + compiler-stress knobs."""
    items = sorted((k, str(v)) for k, v in params.items() if k in _TRIPLE_KNOBS)[:10]
    if len(items) < 3:
        return set()
    return {
        f"{a}={x}&{b}={y}&{c}={z}"
        for (a, x), (b, y), (c, z) in itertools.combinations(items, 3)
    }


def _classify_transform(params) -> str:
    """Identify which compiler-stress transform regime produced `params`."""
    has_emi = params.get("cfg_emi", "none") != "none"
    has_opt = (
        params.get("cfg_pass", "none") != "none"
        or params.get("cfg_pass2", "none") != "none"
        or params.get("cfg_opt_extra", "none") != "none"
        or params.get("cfg_maxnreg", 0) != 0
        or params.get("cfg_fusion", 1) == 0
        or params.get("cfg_stages", 0) != 0
        or params.get("cfg_ftz", 1) == 0
        or params.get("cfg_amd", "none") != "none"
        or params.get("cfg_amd2", "none") != "none"
        or params.get("cfg_pdl", "none") != "none"
        or params.get("cfg_occupancy", 0) != 0
        or params.get("cfg_ctas", 1) > 1
        or params.get("cfg_worker_warps", 0) != 0
        or params.get("cfg_static", 0) != 0
    )
    if has_emi and has_opt:
        return "emi_and_opt"
    if has_emi:
        return "emi"
    if has_opt:
        return "opt_bundle"
    return "default"


class SliceState:
    def __init__(self):
        self.tests = 0
        self.passed = 0
        self.rejected = 0
        self.covered = set()       # pair cells seen at least once
        self.single = set()        # pair cells seen in exactly one test
        self.pair_counts = Counter()    # pair cell -> observation count (anti-redundancy)
        self.triple_counts = Counter()  # 3-way core triple -> observation count
        self.buckets = Counter()   # non-noise failure buckets of this slice
        self.species = Counter()   # deduplicated bug species ('mechanism:<id>' or bucket)
        self.noise = Counter()     # noise roots
        self.interesting = []      # params dicts worth mutating, newest last
        self.seconds = 0.0         # moving average test time
        self.cells_per_test = 0    # knob-pair cells of one program
        self.cores = []            # [core dict, bucket, root cause] from reduced failures
        self.soft_cores = []       # [core dict, bucket] inferred from repeated unminimized hits
        self.bucket_samples = {}   # bucket -> recent params dicts (max 4) for soft-core inference
        self.lowering = Counter()  # lowering feature -> tests that showed it
        self.lowered = 0           # tests that reported lowering features
        self.seeds = []            # [params, novel lowering features] of passing programs

    def discovery(self, cell_weight, lowering_weight=0.0):
        bugs = sum(1 for c in self.species.values() if c == 1)
        cells = len(self.single) / max(1, self.tests * self.cells_per_test)
        lowering = self.lowering_single() / max(1, self.lowered)
        return (bugs + 1) / (self.tests + 2) + cell_weight * cells + lowering_weight * lowering

    def lowering_single(self):
        return sum(1 for c in self.lowering.values() if c == 1)

    def rarity(self, seed):
        return 1.0 / min(self.lowering[f] or 1 for f in seed[1])

    def novelty_score(self, params) -> float:
        """Inverse-frequency information gain over 2-way pairs + 3-way core triples."""
        pc = self.pair_counts
        tc = self.triple_counts
        p_gain = sum(1.0 / (1.0 + pc.get(cell, 0)) for cell in pairs(params))
        t_gain = sum(1.0 / (1.0 + tc.get(tri, 0)) for tri in core_triples(params))
        return p_gain + 1.5 * t_gain

    def snapshot(self):
        return {
            "tests": self.tests,
            "passed": self.passed,
            "rejected": self.rejected,
            "covered": sorted(self.covered),
            "single": sorted(self.single),
            "pair_counts": dict(self.pair_counts),
            "triple_counts": dict(self.triple_counts),
            "buckets": dict(self.buckets),
            "species": dict(self.species),
            "noise": dict(self.noise),
            "interesting": self.interesting,
            "seconds": self.seconds,
            "cells_per_test": self.cells_per_test,
            "cores": self.cores,
            "soft_cores": self.soft_cores,
            "lowering": dict(self.lowering),
            "lowered": self.lowered,
            "seeds": self.seeds,
        }

    @classmethod
    def restore(cls, data):
        state = cls()
        state.tests, state.passed, state.rejected = data["tests"], data["passed"], data["rejected"]
        state.covered, state.single = set(data["covered"]), set(data["single"])
        if "pair_counts" in data:
            state.pair_counts = Counter(data["pair_counts"])
        else:
            state.pair_counts = Counter({c: (1 if c in state.single else 2) for c in state.covered})
        state.triple_counts = Counter(data.get("triple_counts", {}))
        state.buckets, state.noise = Counter(data["buckets"]), Counter(data["noise"])
        state.species = Counter(data.get("species", data["buckets"]))
        state.interesting, state.seconds = list(data["interesting"]), float(data["seconds"])
        state.cells_per_test = int(data.get("cells_per_test", 0))
        state.cores = [[dict(kept), bucket, cause] for kept, bucket, cause in data.get("cores", [])]
        state.soft_cores = [[dict(kept), bucket] for kept, bucket in data.get("soft_cores", [])]
        state.lowering = Counter(data.get("lowering", {}))
        state.lowered = int(data.get("lowered", 0))
        state.seeds = [[dict(params), list(novel)] for params, novel in data.get("seeds", [])]
        return state


SHAPE_KNOBS = frozenset((
    "shape", "tail", "dynamic", "batch", "m", "n", "k", "kloop", "bm", "bn", "bk", "gm", "gn",
    "gk", "sq", "sk", "d", "qtail", "ktail", "rows", "cols", "block", "blocks", "slots", "trips",
    "row_extent", "col_extent", "row_pad", "tile", "grid", "origin", "pad", "step", "axis_flip", "dyn_stride",
))
CONFIGURATION_KNOBS = frozenset((
    "warps", "warps2", "threads", "threads2", "pair", "stages", "opt", "opt2", "lat",
    "tma", "policy", "kpack", "unroll", "sched", "flatten", "ws", "disallow", "hint",
    "cache", "evict", "scache", "sevict", "coalesced", "disable_tma",
))


def variable_knobs(slice_, backend, dtypes=False):
    """Knobs varied in fixed-structure ablation (plus dtype knobs when dtypes=True)."""
    from .dtypes import DTYPES

    space = slice_.space(backend)
    free = {
        k
        for k in space
        if k in SHAPE_KNOBS or k in CONFIGURATION_KNOBS or k in CONFIG_KNOBS or k.startswith("cfg_")
    }
    if dtypes:
        free |= {k for k, values in space.items() if all(v in DTYPES for v in values)}
    return free


def _apply_target(params, space, target, rng):
    """Apply bandit-selected target to sampled params, activating target-gated knobs."""
    if target is None or "cfg_target" not in space or target not in space["cfg_target"]:
        return params
    prev = params.get("cfg_target", "native")
    params["cfg_target"] = target
    if target != prev:
        if "cfg_amd" in space and target in HIP_TARGETS and rng.random() >= DEFAULT_CONFIG_PROB:
            params["cfg_amd"] = rng.choice(space["cfg_amd"])
            if "cfg_amd2" in space and params["cfg_amd"] != "none" and rng.random() < 0.5:
                params["cfg_amd2"] = rng.choice(space["cfg_amd2"])
        if "cfg_pdl" in space and target in PDL_TARGETS and rng.random() >= DEFAULT_CONFIG_PROB:
            params["cfg_pdl"] = rng.choice(space["cfg_pdl"])
    drop_inert_configs(params)
    return params


def _apply_transform(params, space, transform: str, rng):
    """Apply bandit-selected compiler-stress regime ('default', 'opt_bundle', 'emi', 'emi_and_opt')."""
    opt_knobs = [k for k in CONFIG_KNOBS if k in space and k != "cfg_emi"]
    if transform in ("default", "emi"):
        for k in opt_knobs:
            params[k] = space[k][0]
    else:
        # Activate 1-2 non-default compiler options (pairwise flag interaction).
        non_default_pool = [k for k in opt_knobs if len(space[k]) > 1]
        if non_default_pool:
            for k in rng.sample(non_default_pool, k=min(len(non_default_pool), rng.choice((1, 2)))):
                params[k] = rng.choice(space[k][1:])
            # For TileLang, encourage true 2-pass bundles when cfg_pass is set.
            if "cfg_pass2" in space and params.get("cfg_pass", "none") != "none" and len(space["cfg_pass2"]) > 1:
                if rng.random() < 0.6:
                    params["cfg_pass2"] = rng.choice(space["cfg_pass2"][1:])
            # For Triton on HIP targets, encourage pairwise AMD option bundles (cfg_amd + cfg_amd2).
            if (
                "cfg_amd" in space
                and params.get("cfg_target", "native") in HIP_TARGETS
                and len(space["cfg_amd"]) > 1
            ):
                if params.get("cfg_amd", "none") == "none":
                    params["cfg_amd"] = rng.choice(space["cfg_amd"][1:])
                if "cfg_amd2" in space and len(space["cfg_amd2"]) > 1 and rng.random() < 0.6:
                    params["cfg_amd2"] = rng.choice(space["cfg_amd2"][1:])
    if "cfg_emi" in space:
        if transform in ("emi", "emi_and_opt") and len(space["cfg_emi"]) > 1:
            params["cfg_emi"] = rng.choice(space["cfg_emi"][1:])
        else:
            params["cfg_emi"] = "none"
    drop_inert_configs(params)
    return params


class SliceScheduler:
    def __init__(
        self,
        backend,
        names=None,
        candidates=16,
        mutate_prob=0.3,
        epsilon=0.15,
        cell_weight=0.25,
        interesting_max=64,
        adaptive=True,
        scheduler_mode=None,
        warmup=3,
        min_explore=0.02,
        lowering_weight=0.25,
        seeds_max=256,
        structures=0,
        structure_dtypes=False,
        structure_seed=0,
        mechanisms=None,
    ):
        if scheduler_mode is None:
            scheduler_mode = "stads" if adaptive else "uniform"
        if scheduler_mode not in SCHEDULER_MODES:
            raise ValueError(f"Unknown scheduler mode {scheduler_mode!r}; expected one of {SCHEDULER_MODES}")
        self.backend = backend
        self.scheduler_mode = scheduler_mode
        self.adaptive = scheduler_mode != "uniform"
        self.mechanisms = mechanisms
        self.structure_count, self.structure_dtypes = structures, structure_dtypes
        self.structure_seed = structure_seed
        self._structures = {}
        self.names = available(backend, names)
        if not self.names:
            raise ValueError(f"No slices available for {backend}")
        self.candidates, self.mutate_prob, self.epsilon = candidates, mutate_prob, epsilon
        self.cell_weight, self.interesting_max = cell_weight, interesting_max
        self.lowering_weight, self.seeds_max = lowering_weight, seeds_max
        self.warmup, self.min_explore = warmup, min_explore
        self.avoided = Counter()
        self.states = {name: SliceState() for name in self.names}
        self.choices = Counter()

        # Cross-slice compiler-flag quarantine (stops global cfg_* crash storms across slices).
        self.global_cores = []           # [cfg_core_dict, bucket]
        self.global_bucket_hits = Counter()
        self._global_bucket_slices = {}  # bucket -> set of slices that hit it
        self._global_bucket_cfgs = {}    # bucket -> list of recent cfg_* dicts

        # Hierarchical rare-event-safe discounted Bayesian bandits (contextual on slice for target & transform).
        self.calibrator = NoveltyCalibrator()
        self.slice_bandit = DiscoveryBandit(self.names, warmup=2, idle_gamma=0.992)
        self.strategy_bandit = DiscoveryBandit(STRATEGIES, warmup=2, idle_gamma=0.985)
        self.mode_bandit = DiscoveryBandit(("exec", "compile_only"), warmup=2, idle_gamma=0.985)
        self.target_bandit = ContextualDiscoveryBandit(TARGETS.get(backend, ("native",)), warmup=1, idle_gamma=0.99)
        self.transform_bandit = ContextualDiscoveryBandit(TRANSFORMS, warmup=2, idle_gamma=0.985)
        self._last_decision = None  # (slice_name, strategy, target, transform)

    # ---- selection ----------------------------------------------------------
    def estimate(self, name):
        if self.scheduler_mode == "bayesian":
            return self.slice_bandit.expected_rate(name, "mix", self.calibrator)
        state = self.states[name]
        return state.discovery(self.cell_weight, self.lowering_weight) / max(state.seconds, 0.5)

    def choose_slice(self, rng=random):
        if self.scheduler_mode == "uniform":
            return rng.choice(self.names)
        if self.scheduler_mode == "bayesian":
            return self.slice_bandit.choose(self.names, "mix", self.calibrator, rng)
        if rng.random() < self.epsilon:
            return rng.choice(self.names)
        cold = [name for name in self.names if self.states[name].tests < self.warmup]
        if cold:
            return min(cold, key=lambda name: (self.states[name].tests, self.names.index(name)))
        weights = [self.estimate(name) for name in self.names]
        return rng.choices(self.names, weights=weights, k=1)[0]

    def structures(self, name):
        """Fixed structural knobs for fixed-structure ablation."""
        if name not in self._structures:
            from . import make_program

            slice_ = SLICES[name]
            srng = random.Random(self.structure_seed * 1000003 + zlib.crc32(f"{self.backend}:{name}".encode()))
            free = variable_knobs(slice_, self.backend, self.structure_dtypes)
            self._structures[name] = [
                {
                    k: v
                    for k, v in make_program(name, slice_.sample(srng, self.backend), self.backend).params.items()
                    if k not in free
                }
                for _ in range(self.structure_count)
            ]
        return self._structures[name]

    def _with_structure(self, name, params, rng, keep=False):
        if not self.structure_count:
            return params
        options = self.structures(name)
        if keep:
            chosen = max(options, key=lambda option: sum(params.get(k) == v for k, v in option.items()))
        else:
            chosen = rng.choice(options)
        return dict(params, **chosen)

    def sample(self, rng=random):
        """Fallback: draw one legalized program without duplicate or quarantine filtering."""
        from . import make_program

        name = self.choose_slice(rng)
        self.choices[name] += 1
        params = self._with_structure(name, SLICES[name].sample(rng, self.backend), rng)
        program = make_program(name, params, self.backend)
        self._last_decision = (
            name,
            "aetg",
            program.params.get("cfg_target", "native"),
            _classify_transform(program.params),
        )
        return program

    def _choose_strategy(self, state, rng):
        if self.scheduler_mode == "uniform":
            return "aetg"
        if self.scheduler_mode == "bayesian":
            eligible = ["aetg"]
            if state.seeds:
                eligible.append("mutate_seed")
            if state.interesting:
                eligible.append("mutate_interesting")
            if len(state.seeds) + len(state.interesting) >= 2:
                eligible.append("crossover")
            if state.cores or state.soft_cores or self.global_cores:
                eligible.append("mutate_core_boundary")
            return self.strategy_bandit.choose(eligible, "mix", self.calibrator, rng)
        if (state.interesting or state.seeds) and rng.random() < self.mutate_prob:
            if state.seeds and (not state.interesting or rng.random() < 0.5):
                return "mutate_seed"
            return "mutate_interesting"
        return "aetg"

    def _pick_parent(self, state, rng, prefer_seed=True):
        if prefer_seed and state.seeds:
            return dict(rng.choices(state.seeds, weights=[state.rarity(s) for s in state.seeds], k=1)[0][0])
        if state.interesting:
            return dict(rng.choice(state.interesting[-16:]))
        if state.seeds:
            return dict(rng.choices(state.seeds, weights=[state.rarity(s) for s in state.seeds], k=1)[0][0])
        return None

    def _mutate(self, name, slice_, state, strategy, space, free, rng, accept, transform=None):
        from . import make_program

        mutable = sorted(k for k in space if free is None or k in free)
        if not mutable:
            return None
        best, best_score = None, -1.0
        draws = 6 if self.scheduler_mode == "bayesian" else 4
        for _ in range(draws):
            if strategy == "crossover":
                p1 = self._pick_parent(state, rng, prefer_seed=True)
                p2 = self._pick_parent(state, rng, prefer_seed=False)
                if p1 is None or p2 is None:
                    return None
                base = dict(p1)
                # Splice compiler/config/launch knobs from parent 2 onto parent 1's structure.
                for knob in mutable:
                    if knob in CONFIGURATION_KNOBS or knob in CONFIG_KNOBS or knob.startswith("cfg_"):
                        if knob in p2 and rng.random() < 0.7:
                            base[knob] = p2[knob]
                # Plus 1 local semantic/config tweak to keep novelty high.
                tweak = rng.choice(mutable)
                base[tweak] = rng.choice(space[tweak])
            else:
                base = self._pick_parent(state, rng, prefer_seed=(strategy == "mutate_seed"))
                if base is None:
                    return None
                for knob in rng.sample(mutable, k=min(len(mutable), rng.choice((1, 1, 2)))):
                    base[knob] = rng.choice(space[knob])
            if transform is not None:
                _apply_transform(base, space, transform, rng)
            program = make_program(name, self._with_structure(name, base, rng, keep=True), self.backend)
            if accept is not None and not accept(program):
                continue
            if self.adaptive and self.known(program, rng):
                continue
            if self.scheduler_mode != "bayesian":
                return program
            score = state.novelty_score(program.params)
            if score > best_score:
                best, best_score = program, score
        return best

    def _mutate_core_boundary(self, name, slice_, state, space, free, rng, accept, transform=None):
        """Pillar 9: Fault-neighborhood boundary perturbation around minimized bug cores.

        Keeps |C|-1 knobs of a known minimal bug core C pinned while perturbing exactly
        one core knob away from C (escaping quarantine while staying at Hamming distance 1
        in the same compiler pass/lowering neighborhood) and freshly randomizing non-core knobs.
        """
        from . import make_program

        core_pool = []
        for kept, _, _ in state.cores:
            if kept:
                # Strongly prioritize multi-knob minimized cores (richer fault boundary).
                core_pool.append((kept, 3.0 if len(kept) >= 2 else 1.5))
        for kept, _ in state.soft_cores:
            if kept:
                core_pool.append((kept, 1.0))
        for kept, _ in self.global_cores:
            if kept:
                core_pool.append((kept, 0.8))
        if not core_pool:
            return None

        cores, weights = zip(*core_pool)
        best, best_score = None, -1.0
        for _ in range(6):
            kept = rng.choices(cores, weights=weights, k=1)[0]
            mutable_core = [
                k for k in kept
                if k in space and len(space[k]) > 1 and (free is None or k in free)
            ]
            if not mutable_core:
                continue
            drop_k = rng.choice(mutable_core)
            alts = [v for v in space[drop_k] if v != kept[drop_k]]
            if not alts:
                continue

            base = slice_.sample(rng, self.backend)
            if transform is not None:
                _apply_transform(base, space, transform, rng)

            # Pin all remaining core knobs so we stay inside the same pass/feature neighborhood.
            for k, v in kept.items():
                if k == drop_k or k not in space or v not in space[k]:
                    continue
                if free is not None and k not in free:
                    continue
                base[k] = v

            # Perturb the chosen boundary knob (prefer non-default alternatives for 1-knob cores).
            if len(mutable_core) == 1:
                non_def = [v for v in alts if v != space[drop_k][0]]
                base[drop_k] = rng.choice(non_def or alts)
            else:
                base[drop_k] = rng.choice(alts)

            # Prevent symmetric partner from accidentally re-supplying the perturbed value.
            for a, b in SYMMETRIC_KNOB_PAIRS:
                if drop_k == a and b in base and base[b] == kept[drop_k]:
                    base[b] = "none"
                elif drop_k == b and a in base and base[a] == kept[drop_k]:
                    base[a] = "none"

            program = make_program(name, self._with_structure(name, base, rng), self.backend)
            if accept is not None and not accept(program):
                continue
            if self.adaptive and self.known(program, rng):
                continue
            score = state.novelty_score(program.params)
            if score > best_score:
                best, best_score = program, score
        return best

    def next(self, rng=random, accept=None):
        """Return the next legalized SliceProgram, or None if all candidates were filtered."""
        from . import make_program

        name = self.choose_slice(rng)
        slice_ = SLICES[name]
        state = self.states[name]
        space = slice_.space(self.backend)
        free = variable_knobs(slice_, self.backend, self.structure_dtypes) if self.structure_count else None
        strategy = self._choose_strategy(state, rng)

        transform = None
        if self.scheduler_mode == "bayesian":
            eligible_t = ["default", "opt_bundle"]
            if "cfg_emi" in space and len(space["cfg_emi"]) > 1:
                eligible_t.extend(["emi", "emi_and_opt"])
            transform = self.transform_bandit.choose(name, eligible_t, "mix", self.calibrator, rng)

        if strategy == "mutate_core_boundary":
            program = self._mutate_core_boundary(name, slice_, state, space, free, rng, accept, transform=transform)
            if program is not None:
                self.choices[name] += 1
                self._last_decision = (
                    name,
                    strategy,
                    program.params.get("cfg_target", "native"),
                    _classify_transform(program.params),
                )
                return program
            strategy = "aetg"

        if strategy in ("mutate_seed", "mutate_interesting", "crossover"):
            program = self._mutate(name, slice_, state, strategy, space, free, rng, accept, transform=transform)
            if program is not None:
                self.choices[name] += 1
                self._last_decision = (
                    name,
                    strategy,
                    program.params.get("cfg_target", "native"),
                    _classify_transform(program.params),
                )
                return program
            strategy = "aetg"

        target = None
        if self.scheduler_mode == "bayesian" and "cfg_target" in space:
            eligible_targets = list(space["cfg_target"])
            exec_targets = [t for t in eligible_targets if target_mode(t, self.backend) == "exec"]
            comp_targets = [t for t in eligible_targets if target_mode(t, self.backend) != "exec"]
            if exec_targets and comp_targets:
                chosen_mode = self.mode_bandit.choose(
                    ("exec", "compile_only"), lambda m: m, self.calibrator, rng
                )
                pool = exec_targets if chosen_mode == "exec" else comp_targets
            else:
                pool = eligible_targets
            target = self.target_bandit.choose(
                name,
                pool,
                lambda t: target_mode(t, self.backend),
                self.calibrator,
                rng,
            )

        best, best_score = None, -1.0
        for _ in range(self.candidates):
            sampled = slice_.sample(rng, self.backend)
            if target is not None:
                _apply_target(sampled, space, target, rng)
            if transform is not None:
                _apply_transform(sampled, space, transform, rng)
            program = make_program(name, self._with_structure(name, sampled, rng), self.backend)
            if accept is not None and not accept(program):
                continue
            if self.adaptive and self.known(program, rng):
                continue
            if self.scheduler_mode == "bayesian":
                score = state.novelty_score(program.params)
            elif self.adaptive:
                score = float(len(pairs(program.params) - state.covered))
            else:
                score = 0.0
            if score > best_score:
                best, best_score = program, score
            if not self.adaptive:
                break
        if best is not None:
            self.choices[name] += 1
            self._last_decision = (
                name,
                "aetg",
                best.params.get("cfg_target", "native"),
                _classify_transform(best.params),
            )
        return best

    def known(self, program, rng=random):
        """True to skip a candidate matching a saturated bug core, soft core, global cfg core, or known mechanism."""
        from .minimize import matches

        state = self.states[program.slice]
        for kept, bucket, _ in state.cores:
            hits = state.buckets[bucket]
            if hits >= 3 and matches(program.params, kept) and rng.random() >= max(self.min_explore, 3 / hits):
                self.avoided[program.slice, bucket] += 1
                return True
        for kept, bucket in state.soft_cores:
            hits = state.buckets[bucket]
            if hits >= 4 and matches(program.params, kept) and rng.random() >= max(self.min_explore, 3 / hits):
                self.avoided[program.slice, bucket] += 1
                return True
        for kept, bucket in self.global_cores:
            hits = self.global_bucket_hits[bucket]
            if hits >= 3 and matches(program.params, kept) and rng.random() >= max(self.min_explore, 3 / hits):
                self.avoided[program.slice, "global:" + bucket] += 1
                return True
        if self.mechanisms is not None:
            found = self.mechanisms.match(program.slice, program.params)
            if found is not None and rng.random() >= found[1]:
                self.avoided[program.slice, "mechanism:" + found[0]] += 1
                return True
        return False

    @staticmethod
    def _nondefault_cfg(params) -> dict:
        return {
            k: v
            for k, v in params.items()
            if k.startswith("cfg_") and v not in ("none", "native", 0, 1, False, None)
        }

    @staticmethod
    def _intersect_params(samples, cfg_only=False) -> dict:
        """Non-default parameter intersection across failing samples (symmetric on paired cfg knobs)."""
        if len(samples) < 2:
            return {}
        out = {}
        sym_keys = set()
        for a, b in SYMMETRIC_KNOB_PAIRS:
            sym_keys.add(a)
            sym_keys.add(b)
            val_sets = [{s.get(a, "none"), s.get(b, "none")} - {"none", None} for s in samples]
            common = set.intersection(*val_sets) if val_sets else set()
            if len(common) == 1:
                out[a] = next(iter(common))
            elif len(common) == 2:
                v1, v2 = sorted(common)
                out[a], out[b] = v1, v2
        # Direct key intersection for all other non-default knobs.
        keys = set.intersection(*(set(s.keys()) for s in samples))
        for k in sorted(keys):
            if k in sym_keys:
                continue
            if cfg_only and (not k.startswith("cfg_") or k == "cfg_target"):
                continue
            vals = {s[k] for s in samples}
            if len(vals) == 1:
                v = next(iter(vals))
                if v not in ("none", "native", 0, False, None) and not (k in ("cfg_fusion", "cfg_ftz", "cfg_ctas") and v == 1):
                    out[k] = v
        return out

    def add_core(self, program, kept, bucket, root_cause):
        state = self.states.get(program.slice)
        entry = [dict(kept), bucket, root_cause]
        if state is not None and entry not in state.cores:
            state.cores.append(entry)
        # Pure compiler-transformation cores (excluding coarse cfg_target alone) generalize across slices.
        if kept and all(k.startswith("cfg_") for k in kept) and any(k != "cfg_target" for k in kept):
            gentry = [dict(kept), bucket]
            if gentry not in self.global_cores:
                self.global_cores.append(gentry)

    def find_core(self, program, root_cause, bucket=None, accept=None):
        """Return (core, bucket) of a recorded core matching `program`, or None."""
        from .minimize import matches

        state = self.states.get(program.slice)
        for kept, known, cause in (state.cores if state else []):
            if (
                cause == root_cause
                and bucket in (None, known)
                and (accept is None or accept(known))
                and matches(program.params, kept)
            ):
                return kept, known
        return None

    def cores_of(self, program, bucket):
        state = self.states.get(program.slice)
        return sum(1 for _, known, _ in (state.cores if state else []) if known == bucket)

    # ---- feedback -----------------------------------------------------------
    def observe(self, program, root_cause=None, bucket=None, seconds=0.0, lowering=None, mechanism=None):
        """Record one executed test result and update coverage + bandit statistics."""
        state = self.states.get(program.slice)
        if state is None:
            return False
        fresh_lowering = []
        if lowering:
            state.lowered += 1
            fresh_lowering = sorted(f for f in lowering if f not in state.lowering)
            state.lowering.update(lowering)
            if fresh_lowering and bucket is None:
                state.seeds.append([dict(program.params), fresh_lowering])
                if len(state.seeds) > self.seeds_max:
                    state.seeds.remove(min(state.seeds, key=state.rarity))
        state.tests += 1
        state.seconds = seconds if state.tests == 1 else 0.9 * state.seconds + 0.1 * seconds
        cells = pairs(program.params)
        triples = core_triples(program.params)
        state.cells_per_test = max(state.cells_per_test, len(cells))
        fresh = cells - state.covered
        fresh_triples = {t for t in triples if t not in state.triple_counts}
        state.single -= cells - fresh
        state.single |= fresh
        state.covered |= fresh
        state.pair_counts.update(cells)
        state.triple_counts.update(triples)
        novel_bucket = False
        species_id = None
        novel_species = False
        if bucket is None:
            state.passed += 1
        elif root_cause in NOISE_ROOTS:
            state.noise[root_cause] += 1
            state.rejected += root_cause == "unsupported_feature"
        else:
            novel_bucket = bucket not in state.buckets
            state.buckets[bucket] += 1
            self.global_bucket_hits[bucket] += 1
            species_id = "mechanism:" + mechanism if mechanism else bucket
            novel_species = species_id not in state.species
            state.species[species_id] += 1

            # Infer soft quarantine core when a bucket repeats >=4x in one slice without a covering core.
            from .minimize import matches

            covered = any(b == bucket and matches(program.params, k) for k, b, _ in state.cores)
            if not covered:
                bs = state.bucket_samples.setdefault(bucket, [])
                bs.append(dict(program.params))
                del bs[:-4]
                if state.buckets[bucket] >= 4 and len(bs) >= 3:
                    inferred = self._intersect_params(bs[-3:], cfg_only=False)
                    if inferred:
                        entry = [inferred, bucket]
                        if entry not in state.soft_cores and len(state.soft_cores) < 32:
                            state.soft_cores.append(entry)

            # Infer cross-slice global cfg_* quarantine when a bucket hits >=3x across >=2 slices.
            gslices = self._global_bucket_slices.setdefault(bucket, set())
            gslices.add(program.slice)
            gcfgs = self._global_bucket_cfgs.setdefault(bucket, [])
            gcfgs.append(dict(program.params))
            del gcfgs[:-4]
            if self.global_bucket_hits[bucket] >= 3 and len(gslices) >= 2 and len(gcfgs) >= 3:
                gcore = self._intersect_params(gcfgs[-3:], cfg_only=True)
                if gcore:
                    gentry = [gcore, bucket]
                    if gentry not in self.global_cores and len(self.global_cores) < 32:
                        self.global_cores.append(gentry)
        if mechanism is None and (novel_bucket or len(fresh) >= 8 or len(fresh_triples) >= 12):
            state.interesting.append(dict(program.params))
            del state.interesting[: -self.interesting_max]

        if self.scheduler_mode == "bayesian":
            last = self._last_decision
            strategy = last[1] if last and last[0] == program.slice else "aetg"
            target = program.params.get("cfg_target", "native")
            transform = _classify_transform(program.params)
            mode = target_mode(target, self.backend)
            proxy_features = lowering if lowering else path_features(program)
            self.calibrator.observe(mode, bool(fresh_lowering) or bool(fresh) or bool(fresh_triples), novel_species)
            self.slice_bandit.observe(program.slice, seconds, species_id, proxy_features, mode=mode)
            self.strategy_bandit.observe(strategy, seconds, species_id, proxy_features, mode=mode)
            self.mode_bandit.observe(mode, seconds, species_id, proxy_features, mode=mode)
            self.target_bandit.observe(program.slice, target, seconds, species_id, proxy_features, mode=mode)
            self.transform_bandit.observe(program.slice, transform, seconds, species_id, proxy_features, mode=mode)
        self._last_decision = None
        return novel_bucket or bool(fresh) or bool(fresh_lowering)

    def merge_species(self, slice_name, mechanisms):
        """Fold restored buckets belonging to known mechanisms into one species each."""
        state = self.states.get(slice_name)
        if state is None:
            return 0
        merged_species, merged = Counter(), 0
        for bucket, count in state.buckets.items():
            mechanism = mechanisms.get(bucket)
            merged_species["mechanism:" + mechanism if mechanism else bucket] += count
            merged += mechanism is not None
        state.species = merged_species
        return merged

    # ---- reporting and persistence ------------------------------------------
    def stats(self):
        return {
            name: {
                "tests": s.tests,
                "passed": s.passed,
                "rejected": s.rejected,
                "noise": dict(s.noise),
                "buckets": dict(s.buckets.most_common()),
                "bug_species": species(s.buckets, samples=s.tests),
                "pair_cells_covered": len(s.covered),
                "pair_cells_single": len(s.single),
                "core_triples_covered": len(s.triple_counts),
                "lowering_features": len(s.lowering),
                "lowering_single": s.lowering_single(),
                "lowering_tests": s.lowered,
                "lowering_seeds": len(s.seeds),
                "mean_seconds": round(s.seconds, 2),
                "estimate": round(self.estimate(name), 5),
                "chosen": self.choices[name],
                "cores": [
                    {"bucket": bucket, "root_cause": cause, "core": kept} for kept, bucket, cause in s.cores
                ],
                "avoided": {b: n for (slice_name, b), n in self.avoided.items() if slice_name == name},
            }
            for name, s in self.states.items()
        }

    def bandit_stats(self):
        """Bayesian scheduler summary across all hierarchical bandit levels."""
        if self.scheduler_mode != "bayesian":
            return None
        return {
            "calibrator": self.calibrator.summary(),
            "slices": self.slice_bandit.stats("mix", self.calibrator),
            "strategies": self.strategy_bandit.stats("mix", self.calibrator),
            "modes": self.mode_bandit.stats(lambda m: m, self.calibrator),
            "targets": self.target_bandit.stats(lambda t: target_mode(t, self.backend), self.calibrator),
            "transforms": self.transform_bandit.stats("mix", self.calibrator),
        }

    def lowering_stats(self):
        """Lowering features aggregated across all slices."""
        union = Counter()
        for state in self.states.values():
            union.update(state.lowering)
        kinds = Counter(feature.split(":", 1)[0] for feature in union)
        return {
            "features": len(union),
            "single": sum(1 for c in union.values() if c == 1),
            "tests": sum(s.lowered for s in self.states.values()),
            "by_kind": dict(kinds.most_common()),
            "seeds": sum(len(s.seeds) for s in self.states.values()),
        }

    def snapshot(self):
        data = {
            "version": 1,
            "backend": self.backend,
            "scheduler_mode": self.scheduler_mode,
            "names": self.names,
            "states": {name: s.snapshot() for name, s in self.states.items()},
            "choices": dict(self.choices),
            "avoided": [[slice_name, bucket, n] for (slice_name, bucket), n in self.avoided.items()],
            "global_cores": self.global_cores,
            "global_bucket_hits": dict(self.global_bucket_hits),
        }
        if self.scheduler_mode == "bayesian":
            data["bandits"] = {
                "calibrator": self.calibrator.snapshot(),
                "slices": self.slice_bandit.snapshot(),
                "strategies": self.strategy_bandit.snapshot(),
                "modes": self.mode_bandit.snapshot(),
                "targets": self.target_bandit.snapshot(),
                "transforms": self.transform_bandit.snapshot(),
            }
        return data

    def restore(self, data):
        if data.get("version") != 1 or data.get("backend") != self.backend:
            raise ValueError("Incompatible slice scheduler state")
        for name, state in data["states"].items():
            if name in self.states:
                self.states[name] = SliceState.restore(state)
        self.choices = Counter(data.get("choices", {}))
        avoided = data.get("avoided", [])
        self.avoided = Counter(
            {(entry[0], entry[1]): entry[2] for entry in avoided} if isinstance(avoided, list) else {}
        )
        # Drop stale target-only global cores (e.g., from pre-e8895d8 snapshots).
        self.global_cores = [
            [dict(k), b]
            for k, b in data.get("global_cores", [])
            if any(key != "cfg_target" for key in k)
        ]
        self.global_bucket_hits = Counter(data.get("global_bucket_hits", {}))
        bandits = data.get("bandits")
        if isinstance(bandits, dict):
            self.calibrator = NoveltyCalibrator.restore(bandits.get("calibrator"))
            self.slice_bandit = DiscoveryBandit.restore(bandits.get("slices", {}))
            self.strategy_bandit = DiscoveryBandit.restore(bandits.get("strategies", {}))
            if "modes" in bandits:
                self.mode_bandit = DiscoveryBandit.restore(bandits["modes"])
            self.target_bandit = ContextualDiscoveryBandit.restore(bandits.get("targets", {}))
            if "transforms" in bandits:
                self.transform_bandit = ContextualDiscoveryBandit.restore(bandits["transforms"])
