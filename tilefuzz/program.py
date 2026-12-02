"""Feature-slice program IR: a legalized flat assignment of discrete knobs.

A SliceProgram stores only (slice, params, backend) — never generated source
code. Kernel code, exact dyadic inputs, and CPU float64 references are derived
deterministically on emit by `tilefuzz.slices`.
"""
from dataclasses import dataclass, field


@dataclass
class SliceProgram:
    slice: str
    params: dict = field(default_factory=dict)
    backend: str = ""

    def to_dict(self) -> dict:
        return {
            "type": "slice",
            "version": 1,
            "slice": self.slice,
            "backend": self.backend,
            "params": dict(sorted(self.params.items())),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SliceProgram":
        """Restore a saved program, re-legalized under the current knob space."""
        if "slice_program" in data:
            data = data["slice_program"]
        elif "params" in data and isinstance(data["params"], dict) and "slice_program" in data["params"]:
            data = data["params"]["slice_program"]
        if data.get("version") != 1:
            raise ValueError(f"Unsupported slice IR version: {data.get('version')!r}")
        from tilefuzz.slices import SLICES, make_program

        name = data["slice"]
        if name not in SLICES:
            raise ValueError(f"Unknown slice: {name!r}")
        return make_program(name, dict(data["params"]), data.get("backend", ""))

    @property
    def params_dict(self) -> dict:
        return {"slice_program": self.to_dict()}

    def validate(self) -> None:
        from tilefuzz.slices import validate_program

        validate_program(self)

    def features(self) -> set:
        """Knob assignments plus position-free operations and conversions."""
        from tilefuzz.slices import path_features

        return (
            {f"slice={self.slice}"}
            | {f"{self.slice}.{k}={v}" for k, v in self.params.items()}
            | path_features(self)
        )
