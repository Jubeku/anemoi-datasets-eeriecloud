"""Variable and pressure level selection from EERIE xarray datasets."""

import atexit
import logging
import os
from collections import defaultdict

import xarray as xr

logger = logging.getLogger(__name__)

# Known dimension names for pressure levels across EERIE datasets
_LEVEL_DIM_NAMES = ("plev", "lev", "level", "pressure", "depth")

# Known dimension names for time
_TIME_DIM_NAMES = ("time", "valid_time", "forecast_time")

# Valid policies for handling missing timestamps in select_time.
_MISSING_TIME_POLICIES = ("error", "fill", "skip")

# Process-wide registry of missing timestamps, keyed by source label.
# Each value is a list of pandas.Timestamp.
_missing_time_records: "dict[str, list]" = defaultdict(list)
# Track how many timesteps were requested per source label so the summary
# can report a missing fraction.
_requested_time_counts: "dict[str, int]" = defaultdict(int)
_summary_emitted = False


def _resolve_default_missing_policy() -> str:
    """Return the default missing-timestamp policy.

    Reads ANEMOI_EERIECLOUD_ON_MISSING_TIME if set, otherwise "error".
    """
    value = os.environ.get("ANEMOI_EERIECLOUD_ON_MISSING_TIME", "error").lower()
    if value not in _MISSING_TIME_POLICIES:
        logger.warning(
            "Ignoring invalid ANEMOI_EERIECLOUD_ON_MISSING_TIME=%r; "
            "expected one of %s. Falling back to 'error'.",
            value,
            _MISSING_TIME_POLICIES,
        )
        return "error"
    return value


def record_missing_times(source_label: str, requested_count: int, missing) -> None:
    """Record missing timestamps for later summary emission.

    Parameters
    ----------
    source_label : str
        Identifier of the source (e.g. "<collection>/<item>").
    requested_count : int
        Number of timestamps that were requested in this call.
    missing : iterable
        Iterable of missing timestamps (pandas.Timestamp or np.datetime64).
    """
    import pandas as pd

    _requested_time_counts[source_label] += int(requested_count)
    if len(missing) == 0:
        return
    _missing_time_records[source_label].extend(pd.Timestamp(t) for t in missing)


def log_missing_time_summary() -> None:
    """Emit a single aggregated summary of missing timestamps to the logger.

    Safe to call multiple times; only the first call emits output.
    """
    global _summary_emitted
    if _summary_emitted:
        return
    _summary_emitted = True

    if not _missing_time_records:
        logger.info(
            "select_time summary: no missing timestamps detected across %d source(s).",
            len(_requested_time_counts),
        )
        return

    total_missing = sum(len(v) for v in _missing_time_records.values())
    total_requested = sum(_requested_time_counts.values()) or 1
    logger.warning(
        "select_time summary: %d missing timestamp(s) across %d source(s) "
        "(%.4f%% of %d requested).",
        total_missing,
        len(_missing_time_records),
        100.0 * total_missing / total_requested,
        total_requested,
    )

    # Per-source breakdown with up to 50 example timestamps per source
    # to keep logs bounded while preserving traceability.
    max_examples = 50
    for label, stamps in sorted(_missing_time_records.items()):
        unique_sorted = sorted(set(stamps))
        requested = _requested_time_counts.get(label, 0)
        frac = 100.0 * len(unique_sorted) / requested if requested else float("nan")
        logger.warning(
            "  source=%s missing=%d/%d (%.4f%%) first=%s last=%s",
            label,
            len(unique_sorted),
            requested,
            frac,
            unique_sorted[0],
            unique_sorted[-1],
        )
        shown = unique_sorted[:max_examples]
        logger.warning(
            "    timestamps[%d]%s: %s",
            len(shown),
            "" if len(shown) == len(unique_sorted) else f" (first {max_examples} of {len(unique_sorted)})",
            ", ".join(t.isoformat() for t in shown),
        )


# Emit the summary at process exit so it appears in SLURM .err/.out logs even
# if the build later fails for unrelated reasons.
atexit.register(log_missing_time_summary)


def select_variables(ds, params):
    """Subset an xarray Dataset to the requested variables.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset.
    params : list[str] or None
        Variable names to keep. If None, keep all data variables.

    Returns
    -------
    xr.Dataset
        Dataset with only the requested variables.
    """
    if params is None:
        return ds

    available = set(ds.data_vars)
    requested = set(params)
    missing = requested - available
    if missing:
        raise ValueError(
            f"Variables not found in dataset: {sorted(missing)}. "
            f"Available: {sorted(available)}"
        )

    return ds[list(params)]


def select_levels(ds, levels):
    """Select pressure levels from a multi-level dataset.

    Auto-detects the level dimension name and handles unit conversion
    (Pa vs hPa).

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset with a level dimension.
    levels : list[int|float] or None
        Pressure levels to select (in hPa). If None, keep all levels.

    Returns
    -------
    xr.Dataset
        Dataset with only the requested levels.
    """
    if levels is None:
        return ds

    level_dim = _find_level_dim(ds)
    if level_dim is None:
        raise ValueError(
            f"No level dimension found. Dimensions: {list(ds.dims)}. "
            f"Expected one of: {_LEVEL_DIM_NAMES}"
        )

    level_coord = ds[level_dim]

    # Auto-detect units: if max value > 2000, assume Pa → convert request to Pa
    requested = [float(lev) for lev in levels]
    if float(level_coord.max()) > 2000:
        logger.info("Level coordinate appears to be in Pa, converting request")
        requested = [lev * 100.0 for lev in requested]

    ds = ds.sel({level_dim: requested})
    logger.info("Selected %d levels on dimension '%s'", len(levels), level_dim)
    return ds


def select_time(ds, dates, *, missing=None, source_label=None):
    """Select timesteps matching the requested dates.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset.
    dates : list[datetime.datetime] or pd.DatetimeIndex
        Dates to select.
    missing : {"error", "fill", "skip"} or None
        Policy when some requested timestamps are absent from the source:

        - "error" (default): raise KeyError, preserving previous behaviour.
        - "fill":  reindex to the requested dates; absent steps become NaN
          (later combined with ``ds.fillna(0.0)`` in the source pipeline).
        - "skip":  drop absent dates from the requested index. The output
          time dimension may then be shorter than requested.

        If ``None``, the default is read from the environment variable
        ``ANEMOI_EERIECLOUD_ON_MISSING_TIME`` (default ``"error"``).
    source_label : str, optional
        Identifier recorded with any missing timestamps. Typically
        ``f"{collection}/{item}"`` so the end-of-run summary is grouped
        by upstream source.

    Returns
    -------
    xr.Dataset
        Dataset with only the requested time steps.
    """
    import numpy as np
    import pandas as pd

    time_dim = _find_time_dim(ds)
    if time_dim is None:
        logger.warning("No time dimension found, returning dataset as-is")
        return ds

    if missing is None:
        missing = _resolve_default_missing_policy()
    if missing not in _MISSING_TIME_POLICIES:
        raise ValueError(
            f"Unknown missing-timestamp policy {missing!r}; "
            f"expected one of {_MISSING_TIME_POLICIES}"
        )

    requested = pd.DatetimeIndex(dates)
    available = pd.DatetimeIndex(np.asarray(ds[time_dim].values))
    missing_idx = requested.difference(available)

    label = source_label or "<unknown>"
    record_missing_times(label, len(requested), missing_idx)

    if len(missing_idx):
        logger.warning(
            "select_time: %d/%d requested timestep(s) missing from source %s "
            "on dim '%s' (first=%s, last=%s)",
            len(missing_idx),
            len(requested),
            label,
            time_dim,
            missing_idx[0],
            missing_idx[-1],
        )

    if missing == "fill":
        return ds.reindex({time_dim: requested})

    if missing == "skip":
        present = requested.intersection(available)
        return ds.sel({time_dim: present})

    # "error": preserve historical behaviour — sel raises KeyError on gaps.
    return ds.sel({time_dim: requested})


def _find_level_dim(ds):
    """Find the level/pressure dimension in a dataset."""
    for name in _LEVEL_DIM_NAMES:
        if name in ds.dims:
            return name
    return None


def _find_time_dim(ds):
    """Find the time dimension in a dataset."""
    for name in _TIME_DIM_NAMES:
        if name in ds.dims:
            return name
    return None
