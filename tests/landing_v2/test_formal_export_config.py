"""Exercise post-episode configuration export without Kit."""

from dataclasses import dataclass, replace

from quadcopter_waypoint.landing_v2 import runner


@dataclass
class TaskConfig:
    """Simulate the SDK's mapping-key constraint on sea-wave config export."""

    sea_waves: dict | None

    def replace(self, **changes):
        """Return an independent config with the supplied attribute changes."""
        return replace(self, **changes)

    def to_dict(self):
        """Serialize only string-keyed wave tables as expected by the SDK."""
        if self.sea_waves is not None:
            for key in self.sea_waves:
                key.startswith("__")
        return {"sea_waves": self.sea_waves}


def test_evaluation_config_exports_integer_seed_keys_without_mutating_runtime():
    """Wave seeds remain integers in the scenario config and become strings only in the JSON view."""
    wave = [{"height_m": 0.18, "phase_rad": 0.4}]
    config = TaskConfig({62000: wave})
    assert runner._evaluation_config(config) == {"sea_waves": {"62000": wave}}
    assert config.sea_waves == {62000: wave}
    assert runner._evaluation_config(TaskConfig(None)) == {"sea_waves": None}
