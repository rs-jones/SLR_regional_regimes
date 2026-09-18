"""
Utilities for IPCC AR6 regional sea-level projection files.

The AR6 regional confidence files are NetCDF4 files whose principal variables
are indexed by quantile, year and location. These helpers use named dimensions
and location identifiers, preserve source missing values as NaN, and calculate
the q17-q83 likely-range width and absolute median contribution used throughout
the analysis.
"""



from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


__version__ = "1.0.0"


FILENAME_RE = re.compile(
    r"(?P<component>AIS|GIS|glaciers|landwaterstorage|oceandynamics|"
    r"verticallandmotion|total|Total)_"
    r"(?P<scenario>ssp\d+|tlim\d+(?:\.\d+)?win\d+(?:\.\d+)?)_"
    r"(?P<confidence>medium_confidence|low_confidence)_"
    r"(?P<data_type>values|rates)\.nc$",
    re.IGNORECASE,
)

COMPONENT_LABELS = {
    "AIS": "Antarctic ice sheet",
    "GIS": "Greenland ice sheet",
    "glaciers": "Glaciers",
    "landwaterstorage": "Land water storage",
    "oceandynamics": "Ocean dynamics",
    "verticallandmotion": "Vertical land motion",
    "total": "Total",
}

DATA_VARIABLES = {
    "values": "sea_level_change",
    "rates": "sea_level_change_rate",
}


def parse_projection_filename(path: str | Path) -> dict[str, str]:
    """Parse an AR6 regional projection filename into metadata fields."""
    path = Path(path)
    match = FILENAME_RE.search(path.name)
    if not match:
        raise ValueError(f"Could not parse AR6 projection filename: {path.name}")

    meta = match.groupdict()
    component = meta["component"]

    # Keep AIS/GIS uppercase; normalise total casing.
    if component.lower() == "total":
        component = "total"
    elif component.upper() in {"AIS", "GIS"}:
        component = component.upper()
    else:
        component = component.lower()

    meta["component"] = component
    meta["path"] = str(path)
    return meta


def _normalise_components(components: Sequence[str]) -> list[str]:
    """Normalise user component names to the filename convention used here."""
    norm = []
    for component in components:
        component = str(component)
        if component.upper() in {"AIS", "GIS"}:
            norm.append(component.upper())
        elif component.lower() == "total":
            norm.append("total")
        else:
            norm.append(component.lower())
    return norm


def list_projection_files(
    raw_dir: str | Path,
    confidence: str | None = None,
    data_type: str | None = None,
    scenarios: Sequence[str] | None = None,
    components: Sequence[str] | None = None,
    exclude_path_parts: Sequence[str] | None = None,
) -> pd.DataFrame:
    """List projection NetCDF files and parse metadata from filenames.

    Parameters
    ----------
    raw_dir:
        Directory to search recursively.
    confidence, data_type, scenarios, components:
        Optional filters applied after parsing filenames.
    exclude_path_parts:
        Optional folder-name fragments to ignore during recursive search. This is
        useful for low-confidence data where auxiliary folders such as
        ``rsl_low_confidence_glaciers`` should not be processed with the main
        confidence-output files.
    """
    raw_dir = Path(raw_dir)
    exclude_fragments = [
        str(part).lower()
        for part in (exclude_path_parts or [])
        if str(part).strip()
    ]

    rows = []
    for path in raw_dir.rglob("*.nc"):
        # Ignore macOS resource-fork artefacts if a zip was expanded.
        if path.name.startswith("._"):
            continue

        if exclude_fragments:
            parts_lower = [str(part).lower() for part in path.parts]
            if any(fragment in part for fragment in exclude_fragments for part in parts_lower):
                continue

        try:
            rows.append(parse_projection_filename(path))
        except ValueError:
            # Ignore other NetCDF products, e.g. milestone files.
            continue

    files = pd.DataFrame(rows)
    if files.empty:
        return files

    if confidence is not None:
        files = files.loc[files["confidence"].eq(confidence)]
    if data_type is not None:
        files = files.loc[files["data_type"].eq(data_type)]
    if scenarios is not None:
        files = files.loc[files["scenario"].isin(scenarios)]
    if components is not None:
        files = files.loc[files["component"].isin(_normalise_components(components))]

    return files.sort_values(["confidence", "scenario", "component", "data_type"]).reset_index(drop=True)


def read_location_list(path: str | Path) -> pd.DataFrame:
    """
    Read location_list.lst.

    Columns:
      1. location name (tab-delimited; do not parse on arbitrary whitespace)
      2. location ID
      3. latitude
      4. longitude

    Tide gauges are selected with location_id < 1e9. The grid contains one
    point with ID exactly 1e9, so avoid using only `id > 1e9` to identify grid
    points.
    """
    path = Path(path)
    loc = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["location_name", "location_id", "lat", "lon"],
        dtype={
            "location_name": "string",
            "location_id": "int64",
            "lat": "float64",
            "lon": "float64",
        },
    )

    loc["is_grid"] = (
        loc["location_id"].ge(1_000_000_000)
        | loc["location_name"].str.startswith("grid_", na=False)
    )
    loc["is_tide_gauge"] = ~loc["is_grid"]
    return loc


def _select_location_frame(locations: pd.DataFrame, location_kind: str) -> pd.DataFrame:
    """Return the requested location subset from a location-list table."""
    if location_kind == "tide_gauge":
        loc_keep = locations.loc[locations["is_tide_gauge"]].copy()
    elif location_kind == "grid":
        loc_keep = locations.loc[locations["is_grid"]].copy()
    elif location_kind == "all":
        loc_keep = locations.copy()
    else:
        raise ValueError("location_kind must be one of: 'tide_gauge', 'grid', 'all'")

    return loc_keep


def open_ar6_dataset(
    path: str | Path,
    chunks: dict | None = None,
    engine: str | None = None,
    mask_and_scale: bool = True,
):
    """
    Open a projection NetCDF with xarray.

    Requires `netcdf4` or `h5netcdf` installed. With `mask_and_scale=True`,
    xarray applies scale factors and converts NetCDF fill values, including
    -32768 in these AR6 files, to NaN. This is the desired behaviour for
    analysis tables.
    """
    import xarray as xr

    path = Path(path)

    if engine is not None:
        ds = xr.open_dataset(
            path,
            engine=engine,
            mask_and_scale=mask_and_scale,
            chunks=chunks,
        )
    else:
        # Try the usual engines explicitly so the error message is clearer.
        last_error = None
        for candidate in ("netcdf4", "h5netcdf", None):
            try:
                kwargs = {"mask_and_scale": mask_and_scale, "chunks": chunks}
                if candidate is not None:
                    kwargs["engine"] = candidate
                ds = xr.open_dataset(path, **kwargs)
                break
            except Exception as exc:  # pragma: no cover - environment dependent
                last_error = exc
        else:  # pragma: no cover
            raise RuntimeError(
                "Could not open NetCDF. Install netcdf4 or h5netcdf in the conda environment."
            ) from last_error

    # Ensure dimension coordinates are present.
    for coord in ("quantiles", "years", "locations"):
        if coord not in ds.coords and coord in ds:
            ds = ds.assign_coords({coord: ds[coord]})

    return ds


def _match_quantiles(available: np.ndarray, requested: Iterable[float], atol: float = 1e-8) -> list[float]:
    """Return exact available quantile values matching requested quantiles."""
    matched = []
    missing = []
    available = np.asarray(available, dtype=float)
    for q in requested:
        hits = available[np.isclose(available, float(q), atol=atol, rtol=0)]
        if len(hits) == 0:
            missing.append(q)
        else:
            matched.append(float(hits[0]))
    if missing:
        raise ValueError(f"Requested quantiles are not available: {missing}")
    return matched


def _select_dataarray_subset(
    ds,
    nc_path: str | Path,
    locations: pd.DataFrame,
    quantiles: Sequence[float],
    location_kind: str,
    years: Sequence[int] | None,
):
    """Select variable, quantiles, years and locations from an open dataset."""
    nc_path = Path(nc_path)
    meta = parse_projection_filename(nc_path)
    var_name = DATA_VARIABLES[meta["data_type"]]

    if var_name not in ds:
        raise KeyError(f"{var_name!r} not found in {nc_path.name}")

    da = ds[var_name]

    expected = {"quantiles", "years", "locations"}
    if not expected.issubset(set(da.dims)):
        raise ValueError(
            f"{nc_path.name} has unexpected dimensions {da.dims}; "
            "expected named dimensions including quantiles, years, locations."
        )

    q_sel = _match_quantiles(ds["quantiles"].values, quantiles)

    loc_keep = _select_location_frame(locations, location_kind)
    nc_location_ids = pd.Index(ds["locations"].values.astype("int64"))
    loc_keep = loc_keep.loc[loc_keep["location_id"].isin(nc_location_ids)].copy()

    da = da.sel(quantiles=q_sel, locations=loc_keep["location_id"].to_numpy())
    if years is not None:
        da = da.sel(years=list(years))

    return da, loc_keep, meta, var_name


def extract_selected_quantiles(
    nc_path: str | Path,
    locations: pd.DataFrame,
    quantiles: Sequence[float] = (0.05, 0.17, 0.5, 0.83, 0.95),
    location_kind: str = "tide_gauge",
    years: Sequence[int] | None = None,
    chunks: dict | None = None,
    engine: str | None = None,
) -> pd.DataFrame:
    """
    Extract a compact long-format table for selected quantiles.

    Parameters
    ----------
    nc_path:
        AR6 regional projection NetCDF.
    locations:
        Output of read_location_list().
    quantiles:
        Quantiles to extract. Common choices: (0.17, 0.5, 0.83) or
        (0.05, 0.17, 0.5, 0.83, 0.95).
    location_kind:
        "tide_gauge", "grid", or "all".
    years:
        Optional subset of years.

    Notes
    -----
    Missing source values are returned as NaN because open_ar6_dataset uses
    mask_and_scale=True by default. The AR6 readme identifies -32768 as the
    NetCDF missing-data fill value.
    """
    nc_path = Path(nc_path)

    with open_ar6_dataset(nc_path, chunks=chunks, engine=engine, mask_and_scale=True) as ds:
        da, loc_keep, meta, _ = _select_dataarray_subset(
            ds=ds,
            nc_path=nc_path,
            locations=locations,
            quantiles=quantiles,
            location_kind=location_kind,
            years=years,
        )

        # The selected table is deliberately small enough for pandas.
        df = da.to_dataframe(name="sea_level").reset_index()

    df = df.rename(
        columns={
            "locations": "location_id",
            "years": "year",
            "quantiles": "quantile",
        }
    )

    df["location_id"] = df["location_id"].astype("int64")
    df = df.merge(
        loc_keep[["location_id", "location_name", "lat", "lon", "is_grid", "is_tide_gauge"]],
        on="location_id",
        how="left",
        validate="many_to_one",
    )

    for key, value in meta.items():
        if key != "path":
            df[key] = value

    ordered = [
        "component",
        "scenario",
        "confidence",
        "data_type",
        "location_id",
        "location_name",
        "lat",
        "lon",
        "is_grid",
        "is_tide_gauge",
        "year",
        "quantile",
        "sea_level",
    ]

    return df[ordered].sort_values(
        ["component", "scenario", "data_type", "location_id", "year", "quantile"]
    ).reset_index(drop=True)


def raw_fill_value_check(
    nc_path: str | Path,
    locations: pd.DataFrame,
    quantiles: Sequence[float] = (0.05, 0.17, 0.5, 0.83, 0.95),
    location_kind: str = "tide_gauge",
    years: Sequence[int] | None = None,
    chunks: dict | None = None,
    engine: str | None = None,
) -> pd.Series:
    """
    Count raw NetCDF fill values in the selected subset before mask/scale.

    Use this only for diagnostics. If raw_fill_count equals missing_sea_level
    from qc_summary/extract_selected_quantiles, the missing analysis values are
    directly inherited from the source NetCDF fill values rather than introduced
    by reshaping or metric calculation.
    """
    nc_path = Path(nc_path)

    with open_ar6_dataset(nc_path, chunks=chunks, engine=engine, mask_and_scale=False) as ds:
        da, loc_keep, meta, var_name = _select_dataarray_subset(
            ds=ds,
            nc_path=nc_path,
            locations=locations,
            quantiles=quantiles,
            location_kind=location_kind,
            years=years,
        )

        attrs = dict(ds[var_name].attrs)
        fill_value = attrs.get("_FillValue", None)
        scale_factor = attrs.get("scale_factor", None)
        units = attrs.get("units", None)

        values = np.asarray(da.values)
        raw_nan_count = int(np.isnan(values).sum()) if np.issubdtype(values.dtype, np.floating) else 0

        if fill_value is None:
            raw_fill_count = 0
        else:
            fill_arr = np.asarray(fill_value).astype(values.dtype, copy=False)
            raw_fill_count = int((values == fill_arr).sum())

    out = {
        "component": meta["component"],
        "scenario": meta["scenario"],
        "confidence": meta["confidence"],
        "data_type": meta["data_type"],
        "data_variable": var_name,
        "n_locations": int(loc_keep["location_id"].nunique()),
        "n_years": int(len(np.unique(da["years"].values))),
        "n_quantiles": int(len(np.unique(da["quantiles"].values))),
        "raw_dtype": str(values.dtype),
        "raw_fill_value": None if fill_value is None else str(np.asarray(fill_value).item()),
        "raw_fill_count": raw_fill_count,
        "raw_nan_count": raw_nan_count,
        "scale_factor": None if scale_factor is None else float(np.asarray(scale_factor).item()),
        "units": units,
    }
    return pd.Series(out)


def quantile_label(q: float) -> str:
    """Make a stable column label for a quantile, e.g. 0.17 -> q17, 0.995 -> q99p5."""
    pct = float(q) * 100.0
    if np.isclose(pct, round(pct)):
        return f"q{int(round(pct)):02d}"
    label = f"{pct:g}".replace(".", "p")
    return f"q{label}"


def make_wide_metrics(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Convert long selected-quantile data into wide form and calculate metrics.

    Important: use pivot(), not pivot_table(). pandas pivot_table drops groups
    whose selected quantiles are all NaN, which can silently remove tide gauges
    where the source NetCDF contains fill values. pivot() preserves those rows
    and fails loudly if duplicate rows are present.
    """
    index_cols = [
        "component",
        "scenario",
        "confidence",
        "data_type",
        "location_id",
        "location_name",
        "lat",
        "lon",
        "is_grid",
        "is_tide_gauge",
        "year",
    ]

    dup = df_long.duplicated(index_cols + ["quantile"], keep=False)
    if dup.any():
        examples = df_long.loc[dup, index_cols + ["quantile"]].head(10)
        raise ValueError(
            "Duplicate component/scenario/location/year/quantile rows found. "
            f"Examples:\n{examples}"
        )

    wide = (
        df_long
        .pivot(index=index_cols, columns="quantile", values="sea_level")
        .reset_index()
    )

    rename = {q: quantile_label(q) for q in wide.columns if isinstance(q, float)}
    wide = wide.rename(columns=rename)
    wide.columns.name = None

    q_cols = [c for c in ["q05", "q17", "q50", "q83", "q95"] if c in wide.columns]
    if q_cols:
        wide["n_missing_selected_quantiles"] = wide[q_cols].isna().sum(axis=1)

    if {"q17", "q50", "q83"}.issubset(wide.columns):
        wide["likely_range"] = wide["q83"] - wide["q17"]
        wide["lower_uncertainty"] = wide["q50"] - wide["q17"]
        wide["upper_uncertainty"] = wide["q83"] - wide["q50"]
        wide["abs_median"] = wide["q50"].abs()

    if {"q05", "q95"}.issubset(wide.columns):
        wide["very_likely_range"] = wide["q95"] - wide["q05"]

    return wide


def _format_numeric_list(values: Iterable, fmt: str = "g") -> str:
    """Return sorted unique numeric values as a semicolon-separated string."""
    arr = pd.Series(list(values)).dropna()
    if arr.empty:
        return ""
    nums = sorted(float(v) for v in arr.unique())
    return ";".join(format(v, fmt) for v in nums)


def _format_int_list(values: Iterable) -> str:
    """Return sorted unique integer-like values as a semicolon-separated string."""
    arr = pd.Series(list(values)).dropna()
    if arr.empty:
        return ""
    nums = sorted(int(v) for v in arr.unique())
    return ";".join(str(v) for v in nums)


def missing_value_detail(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Return every missing selected quantile/year/location row.

    This is the detailed audit table. It is usually small for tide-gauge
    extraction, because only selected quantiles are retained.
    """
    detail_cols = [
        "component",
        "scenario",
        "confidence",
        "data_type",
        "location_id",
        "location_name",
        "lat",
        "lon",
        "is_grid",
        "is_tide_gauge",
        "year",
        "quantile",
    ]

    missing = df_long.loc[df_long["sea_level"].isna(), detail_cols].copy()
    if missing.empty:
        return missing

    missing["quantile_label"] = missing["quantile"].map(quantile_label)
    return missing.sort_values(
        ["component", "scenario", "data_type", "location_id", "year", "quantile"]
    ).reset_index(drop=True)


def missing_value_report(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise missing source values by component/scenario/type/location.

    A location with missing values for all selected quantiles and all available
    years in a file is almost certainly a source-data availability gap. Partial
    gaps, such as only one year or one quantile, should be treated as higher
    priority validation failures.
    """
    context_cols = ["component", "scenario", "confidence", "data_type"]
    loc_cols = ["location_id", "location_name", "lat", "lon"]

    empty_cols = (
        context_cols
        + loc_cols
        + [
            "n_missing_rows",
            "n_missing_years",
            "n_missing_quantiles",
            "first_year",
            "last_year",
            "years_missing",
            "quantiles_missing",
            "n_total_years",
            "n_total_quantiles",
            "all_years_missing",
            "all_selected_quantiles_missing",
            "all_selected_values_missing",
        ]
    )

    missing = df_long.loc[df_long["sea_level"].isna()].copy()
    if missing.empty:
        return pd.DataFrame(columns=empty_cols)

    totals = (
        df_long
        .groupby(context_cols, dropna=False)
        .agg(
            n_total_years=("year", "nunique"),
            n_total_quantiles=("quantile", "nunique"),
        )
        .reset_index()
    )

    report = (
        missing
        .groupby(context_cols + loc_cols, dropna=False)
        .agg(
            n_missing_rows=("sea_level", "size"),
            n_missing_years=("year", "nunique"),
            n_missing_quantiles=("quantile", "nunique"),
            first_year=("year", "min"),
            last_year=("year", "max"),
            years_missing=("year", _format_int_list),
            quantiles_missing=("quantile", _format_numeric_list),
        )
        .reset_index()
        .merge(totals, on=context_cols, how="left", validate="many_to_one")
    )

    report["all_years_missing"] = report["n_missing_years"].eq(report["n_total_years"])
    report["all_selected_quantiles_missing"] = report["n_missing_quantiles"].eq(report["n_total_quantiles"])
    report["all_selected_values_missing"] = report["n_missing_rows"].eq(
        report["n_total_years"] * report["n_total_quantiles"]
    )

    return report[empty_cols].sort_values(
        ["component", "scenario", "data_type", "location_id"]
    ).reset_index(drop=True)


def summarise_missing_report(missing_report: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise a missing-value report by file/component/scenario/data type.

    If the input has a `file` column, the summary keeps it. This is useful in
    the preprocessing workflow after file names have been inserted into each per-file report.
    """
    if missing_report.empty:
        return pd.DataFrame(
            columns=[
                "file",
                "component",
                "scenario",
                "confidence",
                "data_type",
                "n_locations_missing",
                "total_missing_rows",
                "n_full_missing_locations",
                "n_partial_missing_locations",
                "first_year",
                "last_year",
                "all_gaps_are_full_location_time_quantile_gaps",
            ]
        )

    group_cols = [c for c in ["file", "component", "scenario", "confidence", "data_type"] if c in missing_report.columns]

    summary = (
        missing_report
        .groupby(group_cols, dropna=False)
        .agg(
            n_locations_missing=("location_id", "nunique"),
            total_missing_rows=("n_missing_rows", "sum"),
            n_full_missing_locations=("all_selected_values_missing", "sum"),
            first_year=("first_year", "min"),
            last_year=("last_year", "max"),
        )
        .reset_index()
    )

    summary["n_partial_missing_locations"] = (
        summary["n_locations_missing"] - summary["n_full_missing_locations"]
    )
    summary["all_gaps_are_full_location_time_quantile_gaps"] = summary[
        "n_partial_missing_locations"
    ].eq(0)

    return summary.sort_values(group_cols).reset_index(drop=True)


def qc_summary(df_long: pd.DataFrame, df_wide: pd.DataFrame | None = None) -> pd.Series:
    """Generate a compact QC summary for an extracted table."""
    out = {
        "rows_long": int(len(df_long)),
        "n_components": int(df_long["component"].nunique()),
        "n_scenarios": int(df_long["scenario"].nunique()),
        "n_data_types": int(df_long["data_type"].nunique()),
        "n_locations": int(df_long["location_id"].nunique()),
        "n_years": int(df_long["year"].nunique()),
        "n_quantiles": int(df_long["quantile"].nunique()),
        "missing_sea_level": int(df_long["sea_level"].isna().sum()),
        "min_sea_level": float(df_long["sea_level"].min(skipna=True)),
        "max_sea_level": float(df_long["sea_level"].max(skipna=True)),
    }

    if df_wide is not None:
        out["rows_wide"] = int(len(df_wide))

        q_cols = [c for c in ["q05", "q17", "q50", "q83", "q95"] if c in df_wide.columns]
        if q_cols:
            out["missing_selected_quantile_cells"] = int(df_wide[q_cols].isna().sum().sum())
            out["rows_with_any_missing_selected_quantile"] = int(df_wide[q_cols].isna().any(axis=1).sum())
            out["rows_with_all_missing_selected_quantiles"] = int(df_wide[q_cols].isna().all(axis=1).sum())

        if "likely_range" in df_wide:
            out["negative_likely_ranges"] = int((df_wide["likely_range"] < 0).sum())
            out["missing_likely_ranges"] = int(df_wide["likely_range"].isna().sum())

    return pd.Series(out)


def component_order() -> list[str]:
    """Default plotting/order convention for AR6 regional components."""
    return ["AIS", "GIS", "glaciers", "landwaterstorage", "oceandynamics", "verticallandmotion", "total"]
