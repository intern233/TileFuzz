"""Known bug mechanisms as generation priors for the slice scheduler.

A failure bucket is keyed by the normalized diagnostic of one program, so one
compiler defect usually shows up as many buckets: in the release campaign the
same missing-barrier defect filled dozens of TileLang schedule buckets and one
tileiras extract defect thirteen cuTile layout buckets. The per-bucket
quarantine (`SliceScheduler.known`) only learns a bucket's own reduced core,
so the next bucket of the same mechanism costs the full test budget again.

The campaign's triage keeps curated mechanisms, each with the knob patterns
that reach it (`tools/mechanism_priors.py` converts them): a list of
alternatives, each mapping a knob to the values that trigger the defect. A
slice candidate matching an alternative of a mechanism of its backend (and
slice, when the mechanism names one) is skipped with probability
1 - explore (the alternative's own share, or the fuzzer's default), so most of the budget moves to knob combinations without a known
defect while a small share keeps checking whether the defect is still there
(a fix on main, or a regression). This follows history-guided diversification
of compiler test generation (HiCOND, Chen et al., ASE'18) and the observation
that duplicate reports dominate compiler fuzzing output (Chen et al., "Taming
compiler fuzzers", PLDI'13).

The file is re-read when it changes, so mechanisms confirmed during a running
campaign take effect without a restart.
"""
import json
import os


def _matches(params, alternative):
    for knob, values in alternative.items():
        if knob not in params:
            return False
        if str(params[knob]) not in values:
            return False
    return True


class MechanismPriors:
    """Knob patterns of known mechanisms for one backend, reloaded on change."""

    def __init__(self, path, backend, explore=0.05, check_every=200):
        self.path, self.backend, self.explore = path, backend, explore
        self.check_every = check_every
        self._calls, self._mtime = 0, None
        self.entries = []   # (id, slice or None, [(alternative {knob: set(str values)}, explore or None)])
        self.reload()

    def reload(self):
        try:
            mtime = os.path.getmtime(self.path)
        except OSError:
            return False
        if mtime == self._mtime:
            return False
        try:
            with open(self.path, encoding='utf-8') as f:
                data = json.loads(f.read())
        except (OSError, ValueError):
            return False
        entries = []
        for item in data.get('mechanisms', []):
            if item.get('backend') not in (None, self.backend):
                continue
            alternatives = []
            for alt in item.get('alternatives', []):
                knobs, explore = (alt.get('knobs'), alt.get('explore')) if 'knobs' in alt else (alt, None)
                if knobs:
                    alternatives.append(({k: {str(v) for v in values} for k, values in knobs.items()}, explore))
            if alternatives:
                entries.append((item['id'], item.get('slice'), alternatives))
        self.entries, self._mtime = entries, mtime
        return True

    def match(self, slice_name, params):
        """(id, explore share) of the first known mechanism whose pattern params
        contains, or None. The share is the pattern's own (a broad, one-knob
        pattern keeps more) or the fuzzer's default."""
        self._calls += 1
        if self._calls % self.check_every == 0:
            self.reload()
        for mechanism, slice_, alternatives in self.entries:
            if slice_ not in (None, slice_name):
                continue
            for knobs, explore in alternatives:
                if _matches(params, knobs):
                    return mechanism, self.explore if explore is None else explore
        return None


class MechanismRules:
    """The campaign's triage rules for known mechanisms (its
    known_mechanisms.json), for one backend, reloaded on change.

    tag() names the mechanism a failure belongs to, as the campaign's check
    tags a bucket from its first report: the bucket and its normalized
    diagnostic must contain every key_all string (and one key_any string),
    the program's slice must be the rule's, and its knobs (with the reduced
    core over them) must have the rule's core values and one params_any
    alternative; reduced constrains the reduced core alone and layer_any
    the localizer's verdict. The fuzzer uses it to count a known mechanism's
    many buckets as one species and to keep its programs out of the
    mutation pool, and records it in the report."""

    FIELDS = ('key_any', 'key_all', 'slice', 'core', 'reduced', 'params_any', 'layer_any')

    def __init__(self, path, backend, check_every=50):
        self.path, self.backend, self.check_every = path, backend, check_every
        self._calls, self._mtime = 0, None
        self.rules = []
        self.reload()

    def reload(self):
        try:
            mtime = os.path.getmtime(self.path)
        except OSError:
            return False
        if mtime == self._mtime:
            return False
        try:
            with open(self.path, encoding='utf-8') as f:
                data = json.loads(f.read())
        except (OSError, ValueError):
            return False
        self.rules = [{k: item[k] for k in ('id',) + self.FIELDS if k in item}
                      for item in data.get('mechanisms', [])
                      if item.get('backend') in (None, self.backend) and item.get('id')]
        self._mtime = mtime
        return True

    def tag(self, bucket, key, slice_name, params, core=None, layer=None):
        """Id of the first rule the failure satisfies, or None."""
        self._calls += 1
        # One stat per call (tag runs once per failure): a rule added while the campaign runs must apply to
        # the next failure. Under a call-count cadence a backend with a few failures an hour (cuTile) kept
        # stale rules for many hours, and the scheduler kept mutating a known mechanism's programs.
        self.reload()
        text = f'{bucket} {key}'
        core = core or {}
        merged = {**(params or {}), **core}
        for rule in self.rules:
            if 'key_any' in rule and not any(s in text for s in rule['key_any']):
                continue
            if not all(s in text for s in rule.get('key_all', ())):
                continue
            if 'slice' in rule and slice_name != rule['slice']:
                continue
            if any(merged.get(k) not in values for k, values in rule.get('core', {}).items()):
                continue
            if any(core.get(k) not in values for k, values in rule.get('reduced', {}).items()):
                continue
            if 'params_any' in rule and not any(all(merged.get(k) in values for k, values in alternative.items())
                                                for alternative in rule['params_any']):
                continue
            if 'layer_any' in rule and layer not in rule['layer_any']:
                continue
            return rule['id']
        return None
