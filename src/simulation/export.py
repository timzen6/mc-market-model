import numpy as np
import numpy.typing as npt
import polars as pl


def macro_to_polars(
    histories: npt.NDArray[np.int8],
    returns: npt.NDArray[np.float32],
    asset_names: tuple[str, ...] = ("stocks", "bonds", "cash"),
) -> pl.DataFrame:
    """Convert macro phase histories (S, T) and log-returns (S, T, A) to a Polars DataFrame."""
    num_scenarios, num_steps = histories.shape

    # Flatten (S, T) -> (S * T,) in C-order (scenario by scenario)
    scenario_ids = np.repeat(np.arange(num_scenarios, dtype=np.int32), num_steps)
    steps = np.tile(np.arange(num_steps, dtype=np.int16), num_scenarios)

    data: dict[str, npt.NDArray[np.generic]] = {
        "scenario": scenario_ids,
        "step": steps,
        "year": (steps // 4) + 1,
        "quarter": (steps % 4) + 1,
        "phase": histories.reshape(-1),
    }

    for idx, name in enumerate(asset_names):
        data[name] = returns[:, :, idx].reshape(-1)

    return pl.DataFrame(data)
