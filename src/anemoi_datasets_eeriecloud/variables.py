"""Variable and pressure level selection from EERIE xarray datasets."""

import logging

import xarray as xr

logger = logging.getLogger(__name__)

# Known dimension names for pressure levels across EERIE datasets
_LEVEL_DIM_NAMES = ("plev", "lev", "level", "pressure", "depth")

# Known dimension names for time
_TIME_DIM_NAMES = ("time", "valid_time", "forecast_time")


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


def select_time(ds, dates):
    """Select timesteps matching the requested dates.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset.
    dates : list[datetime.datetime]
        Dates to select.

    Returns
    -------
    xr.Dataset
        Dataset with only the requested time steps.
    """
    time_dim = _find_time_dim(ds)
    if time_dim is None:
        logger.warning("No time dimension found, returning dataset as-is")
        return ds

    # Convert dates to match the dataset's time coordinate type.
    # EERIE climate model data often uses cftime calendars, while anemoi
    # passes numpy datetime64 / pd.DatetimeIndex. We need to align types.
    import pandas as pd

    time_coord = ds[time_dim]
    uses_cftime = _is_cftime_index(time_coord)

    if uses_cftime:
        import cftime

        # Determine which cftime class the dataset uses
        sample = time_coord.values[0]
        cftime_cls = type(sample)
        logger.info("Dataset uses cftime type: %s, converting requested dates", cftime_cls.__name__)

        converted = []
        for d in dates:
            if isinstance(d, cftime.datetime):
                converted.append(d)
            else:
                ts = pd.Timestamp(d)
                converted.append(cftime_cls(ts.year, ts.month, ts.day, ts.hour, ts.minute, ts.second))
        dates = converted
    else:
        # Ensure dates are pd.DatetimeIndex for numpy-based time coords
        if not isinstance(dates, pd.DatetimeIndex):
            dates = pd.DatetimeIndex(dates)

    # Check for missing dates and give a helpful error
    time_set = set(time_coord.values.tolist()) if uses_cftime else set(pd.DatetimeIndex(time_coord.values))
    if uses_cftime:
        missing = [d for d in dates if d not in time_set]
    else:
        missing = dates.difference(pd.DatetimeIndex(time_coord.values))

    if len(missing) > 0:
        n_missing = len(missing) if hasattr(missing, '__len__') else missing.size
        sample_missing = list(missing[:5])
        sample_available = sorted(time_coord.values.tolist())[:3]
        logger.warning(
            "%d of %d requested dates not found in dataset. "
            "First missing: %s. First available: %s",
            n_missing, len(dates) if hasattr(dates, '__len__') else dates.size,
            sample_missing, sample_available,
        )
        raise KeyError(
            f"{n_missing} requested dates not found in dataset time index. "
            f"First missing: {sample_missing}. "
            f"First available in dataset: {sample_available}. "
            f"Check that the recipe date range and frequency match the EERIE data."
        )

    return ds.sel({time_dim: dates})


def _is_cftime_index(coord):
    """Check if an xarray coordinate uses cftime datetimes."""
    try:
        import cftime
        if len(coord) > 0:
            return isinstance(coord.values[0], cftime.datetime)
    except ImportError:
        pass
    return False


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
