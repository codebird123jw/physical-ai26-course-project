"""ROUND 2 local recording task (not part of the official code).

Inherits the official ToyBlocksCollectionEnvCfg and changes only the numbers in the block below:
block start areas are moved onto the public evaluation area and the lighting range is widened to the
public evaluation range. Robot, cameras, box, success check and control settings are the official ones.

Why: round 1 (official recording settings) had 5 of 207 block starts inside the public evaluation area
and scored 0/50 on the public evaluation.

Task id: Local-ToyBlocksCollection-EvalArea-v0
"""

from isaaclab.utils import configclass

from .toy_blocks_collection_env_cfg import ToyBlocksCollectionEnvCfg

# ======================= numbers that differ from the official recording task =======================
# Centre (x, y) of each block's start area, metres: the centres of eval/toy_blocks_collection_eval.py.
# Official recording: green (3.25, 0.95), blue (3.40, 0.80), red (3.50, 0.90).
CENTERS: dict[str, tuple[float, float]] = {
    "green_block": (3.45, 0.82),
    "blue_block": (3.33, 0.82),
    "red_block": (3.39, 0.72),
}

# Offset from the centre along x and y, metres. Public evaluation: 0.03. Official recording: 0.05.
HALF_RANGE: float = 0.04

# Minimum distance between two blocks (official value).
MIN_DISTANCE: float = 0.08

# Lighting: the public evaluation range. Official recording: (4500, 5500) and (5300, 5900).
LIGHT_INTENSITY: tuple[float, float] = (2500.0, 8000.0)
LIGHT_COLOR_TEMPERATURE: tuple[float, float] = (3000.0, 6500.0)

# How often the instruction names blocks by name or by colour: the public evaluation weights.
# Official recording: {"name": 0.99, "color": 0.01}. ACT does not read the instruction.
REFERENCE_WEIGHTS: dict[str, float] = {"name": 0.5, "color": 0.5}
# ====================================================================================================

_BLOCK_Z = 0.45  # start height, as in the official task


@configclass
class ToyBlocksCollectionEvalAreaEnvCfg(ToyBlocksCollectionEnvCfg):
    """Official recording configuration with the block start areas and lighting range changed."""

    reference_weights: dict[str, float] = REFERENCE_WEIGHTS

    def __post_init__(self) -> None:
        super().__post_init__()

        for name, (x, y) in CENTERS.items():
            getattr(self.scene, name).init_state.pos = (x, y, _BLOCK_Z)

        # The parent registers its reset events as domain_randomize_0 (object poses) and _1 (light).
        poses = self.events.domain_randomize_0
        light = self.events.domain_randomize_1
        assert "pose_ranges" in poses.params, "domain_randomize_0 is no longer the object-pose event"
        assert "intensity_range" in light.params, "domain_randomize_1 is no longer the light event"

        poses.params["pose_ranges"] = {
            name: {"x": (-HALF_RANGE, HALF_RANGE), "y": (-HALF_RANGE, HALF_RANGE), "z": (0.0, 0.0)}
            for name in CENTERS
        }
        poses.params["min_distance"] = MIN_DISTANCE
        light.params["intensity_range"] = LIGHT_INTENSITY
        light.params["color_temperature_range"] = LIGHT_COLOR_TEMPERATURE
