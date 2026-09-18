"""
Shared plotting and analysis helpers for the IPCC AR6 regional sea-level
component analysis.

The functions provide consistent component colours, map projection utilities,
dominance classification, temporal change classification, global grid plotting,
and site-level polar composition charts used by the publication figures.
"""


from __future__ import annotations

HELPER_VERSION = "1.0.0"

from pathlib import Path
import os
import re
import math
import warnings
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# Matplotlib imports are deliberately centralised here so notebooks stay concise.
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge, Circle
from matplotlib.collections import PatchCollection


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

COMPONENTS_DEFAULT = ["AIS", "GIS", "glaciers", "landwaterstorage", "oceandynamics"]

COMPONENT_LABELS = {
    "AIS": "Antarctic ice sheet",
    "GIS": "Greenland ice sheet",
    "glaciers": "Glaciers",
    "landwaterstorage": "Land water storage",
    "oceandynamics": "Ocean dynamics",
    "verticallandmotion": "Vertical land motion",
    "total": "Total",
}

COMPONENT_COLOURS = {
    "AIS": "#4C78A8",
    "GIS": "#72B7B2",
    "glaciers": "#54A24B",
    "landwaterstorage": "#ECA82C",
    "oceandynamics": "#B279A2",
    "verticallandmotion": "#9D755D",
}

CHANGE_CLASS_LABELS = {
    "stable_all_horizons": "Unchanged to 2150",
    "changed_2020_to_2050_only": "Changed 2020–2050",
    "changed_2020_to_2100": "Changed 2050–2100",
    "changed_2020_to_2150": "Changed 2100–2150",
    "changed_multiple_times": "Changed multiple times",
    "missing_primary": "Missing primary component",
}

CHANGE_CLASS_ORDER = [
    "stable_all_horizons",
    "changed_2020_to_2050_only",
    "changed_2020_to_2100",
    "changed_2020_to_2150",
    "changed_multiple_times",
    "missing_primary",
]

CHANGE_CLASS_COLOURS = {
    "stable_all_horizons": "#073b4c",
    "changed_2020_to_2050_only": "#ffd166",
    "changed_2020_to_2100": "#06d6a0",
    "changed_2020_to_2150": "#118ab2",
    "changed_multiple_times": "#ef476f",
    "missing_primary": "#FFFFFF",
}

METRIC_LABELS = {
    "magnitude": "Magnitude (median)",
    "uncertainty": "Uncertainty (likely range)",
}

CONFIDENCE_LABELS = {
    "medium_confidence": "Medium confidence",
    "low_confidence": "Low confidence",
}

WORLD_LON_RANGE = (-180.0, 180.0)
WORLD_LAT_RANGE = (-90.0, 90.0)


# ---------------------------------------------------------------------
# Basic utility functions
# ---------------------------------------------------------------------

def project_root_from_notebook_cwd() -> Path:
    """Return the project root assuming notebooks are in PROJECT_ROOT/notebooks."""
    cwd = Path.cwd().resolve()
    if cwd.name == "notebooks":
        return cwd.parent
    return cwd


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_filename(text) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(text)).strip("_")


def component_label(component: str) -> str:
    return COMPONENT_LABELS.get(str(component), str(component))


def confidence_label(confidence: str) -> str:
    return CONFIDENCE_LABELS.get(str(confidence), str(confidence))


def metric_label(metric: str) -> str:
    return METRIC_LABELS.get(str(metric), str(metric))


def figure_output_paths(path: str | Path,
                        figure_formats: Sequence[str] = ("png",),
                        export_vector: bool = False,
                        vector_formats: Sequence[str] = ("svg", "pdf")) -> list[Path]:
    path = Path(path)
    requested = [path.with_suffix("." + str(fmt).lstrip(".")) for fmt in figure_formats]
    if export_vector:
        requested.extend(path.with_suffix("." + str(fmt).lstrip(".")) for fmt in vector_formats)
    out, seen = [], set()
    for p in requested:
        if str(p) not in seen:
            out.append(p)
            seen.add(str(p))
    return out


def save_figure(fig,
                path: str | Path,
                *,
                figure_formats: Sequence[str] = ("png",),
                export_vector: bool = False,
                vector_formats: Sequence[str] = ("svg", "pdf"),
                dpi: int = 300,
                vector_raster_dpi: int | None = None,
                bbox_inches: str | None = "tight",
                extra_artists: Sequence | None = None,
                transparent: bool = False,
                fallback_dpi: int = 150):
    """Save a figure in raster and optional vector formats.

    Heavy map layers should generally be marked ``rasterized=True`` before this
    function is called. For SVG/PDF outputs, Matplotlib uses the save DPI for
    those embedded raster layers; ``vector_raster_dpi`` can therefore keep
    Illustrator-ready files compact while preserving labels, borders and
    graticules as vectors.

    If a backend/zlib stream error occurs while saving a very complex map, the
    function retries with a lower DPI and without tight-bounding. This avoids a
    common failure mode where an outlying hidden artist or complex rasterized
    layer creates an enormous compressed stream.
    """
    path = Path(path)
    ensure_dir(path.parent)
    extra = list(extra_artists or [])

    for out_path in figure_output_paths(path, figure_formats, export_vector, vector_formats):
        suffix = out_path.suffix.lower()
        is_vector = suffix in {".svg", ".pdf", ".eps"}
        kwargs = dict(transparent=transparent)

        if bbox_inches is not None:
            kwargs["bbox_inches"] = bbox_inches
        if extra:
            kwargs["bbox_extra_artists"] = tuple(extra)

        # DPI controls ordinary raster output and the embedded raster layers in
        # vector output. Use a lower vector raster DPI by default when requested.
        if is_vector:
            kwargs["dpi"] = int(vector_raster_dpi if vector_raster_dpi is not None else dpi)
        else:
            kwargs["dpi"] = int(dpi)

        try:
            fig.savefig(out_path, **kwargs)
        except Exception as exc:
            message = str(exc)
            recoverable = (
                "flushing" in message
                or "stream state" in message
                or "zlib" in message.lower()
                or "Image size" in message
                or "exceeds limit" in message
            )
            if not recoverable:
                raise

            warnings.warn(
                f"Saving {out_path.name} failed with '{message}'. "
                "Retrying with bbox_inches=None and reduced DPI. "
                "If this fallback is used for publication output, inspect the "
                "resulting margins before submission."
            )

            fallback_kwargs = dict(kwargs)
            fallback_kwargs.pop("bbox_extra_artists", None)
            fallback_kwargs["bbox_inches"] = None
            fallback_kwargs["dpi"] = int(min(fallback_kwargs.get("dpi", dpi), fallback_dpi))
            fig.savefig(out_path, **fallback_kwargs)

        print("Saved:", out_path)

def component_order_for_plot(components: Iterable[str]) -> list[str]:
    components = [str(c) for c in components if pd.notna(c)]
    ordered = [c for c in COMPONENTS_DEFAULT + ["verticallandmotion", "total"] if c in components]
    ordered.extend(sorted(c for c in components if c not in ordered))
    return ordered


def component_legend_handles(components: Iterable[str], *, marker="s", markersize=8) -> list[Line2D]:
    handles = []
    for component in component_order_for_plot(components):
        handles.append(
            Line2D(
                [0], [0],
                marker=marker,
                linestyle="",
                markerfacecolor=COMPONENT_COLOURS.get(component, "#999999"),
                markeredgecolor="0.25",
                markeredgewidth=0.4,
                markersize=markersize,
                label=component_label(component),
            )
        )
    return handles


def categorical_legend_handles(labels: dict[str, str], colours: dict[str, str], order: Sequence[str], *, marker="o", markersize=7):
    handles = []
    for key in order:
        if key not in labels:
            continue
        handles.append(
            Line2D(
                [0], [0],
                marker=marker,
                linestyle="",
                markerfacecolor=colours.get(key, "0.7"),
                markeredgecolor="0.25",
                markeredgewidth=0.4,
                markersize=markersize,
                label=labels[key],
            )
        )
    return handles


def lighten_colour(colour, amount: float = 0.48):
    """Blend colour towards white. amount=0 returns original; amount=1 returns white."""
    import matplotlib.colors as mcolors
    rgb = np.array(mcolors.to_rgb(colour))
    return tuple(rgb + (1.0 - rgb) * float(amount))


def component_colour(component: str,
                     *,
                     confidence: str | None = None,
                     low_confidence_paler: bool = True,
                     low_confidence_lighten_amount: float = 0.48):
    colour = COMPONENT_COLOURS.get(str(component), "#999999")
    if low_confidence_paler and confidence == "low_confidence":
        return lighten_colour(colour, low_confidence_lighten_amount)
    return colour


# ---------------------------------------------------------------------
# PROJ / geospatial helper functions
# ---------------------------------------------------------------------

def _candidate_proj_data_dirs() -> list[Path]:
    import sys
    candidates = []
    for root in [Path(sys.prefix), Path(os.environ.get("CONDA_PREFIX", ""))]:
        if str(root):
            candidates.append(root / "share" / "proj")
    return [p for p in candidates if p.exists() and (p / "proj.db").exists()]


def configure_proj_data_before_imports(verbose: bool = True) -> Path | None:
    """Point pyproj/PROJ at the active conda environment's proj.db when possible."""
    candidates = _candidate_proj_data_dirs()
    if not candidates:
        if verbose:
            warnings.warn("No active-environment PROJ data directory found. Geospatial CRS lookup may fail.")
        return None
    chosen = candidates[0]
    os.environ["PROJ_DATA"] = str(chosen)
    os.environ["PROJ_LIB"] = str(chosen)  # retained for older packages
    try:
        from pyproj import datadir
        datadir.set_data_dir(str(chosen))
    except Exception as exc:
        if verbose:
            warnings.warn(f"Could not set pyproj data directory explicitly: {exc}")
    if verbose:
        print("Using PROJ data directory:", chosen)
    return chosen


def get_lonlat_crs():
    from pyproj import CRS
    # Explicit WGS84 lon/lat string avoids fragile EPSG lookups in mixed PROJ installs.
    return CRS.from_proj4("+proj=longlat +datum=WGS84 +no_defs +type=crs")


def get_map_crs(projection: str = "winkel_tripel",
                central_longitude: float = 0.0,
                winkel_standard_parallel: float = 50.467):
    from pyproj import CRS
    projection = str(projection).lower()
    if projection in {"lonlat", "latlon", "platecarree", "geographic"}:
        return get_lonlat_crs()
    if projection in {"winkel_tripel", "wintri", "winkel"}:
        return CRS.from_proj4(
            f"+proj=wintri +lon_0={float(central_longitude)} +lat_1={float(winkel_standard_parallel)} "
            "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs +type=crs"
        )
    raise ValueError(f"Unsupported projection: {projection}")


def make_lonlat_transformer(projection: str = "winkel_tripel",
                            central_longitude: float = 0.0,
                            winkel_standard_parallel: float = 50.467):
    from pyproj import Transformer
    return Transformer.from_crs(
        get_lonlat_crs(),
        get_map_crs(projection, central_longitude, winkel_standard_parallel),
        always_xy=True,
    )


def project_lonlat(lon, lat,
                   projection: str = "winkel_tripel",
                   central_longitude: float = 0.0,
                   winkel_standard_parallel: float = 50.467):
    lon_arr = np.asarray(lon, dtype=float)
    lat_arr = np.asarray(lat, dtype=float)
    if str(projection).lower() in {"lonlat", "latlon", "platecarree", "geographic"}:
        return lon_arr, lat_arr
    transformer = make_lonlat_transformer(projection, central_longitude, winkel_standard_parallel)
    x, y = transformer.transform(lon_arr, lat_arr)
    return np.asarray(x), np.asarray(y)


def projected_world_boundary(projection="winkel_tripel", central_longitude=0.0, winkel_standard_parallel=50.467, n=361):
    top_lons = np.linspace(-180, 180, n)
    right_lats = np.linspace(90, -90, n)
    bottom_lons = np.linspace(180, -180, n)
    left_lats = np.linspace(-90, 90, n)
    lon = np.concatenate([top_lons, np.full(n, 180.0), bottom_lons, np.full(n, -180.0)])
    lat = np.concatenate([np.full(n, 90.0), right_lats, np.full(n, -90.0), left_lats])
    return project_lonlat(lon, lat, projection, central_longitude, winkel_standard_parallel)


def set_projected_world_extent(ax,
                               projection="winkel_tripel",
                               central_longitude=0.0,
                               winkel_standard_parallel=50.467,
                               pad_fraction: float = 0.02):
    x, y = projected_world_boundary(projection, central_longitude, winkel_standard_parallel)
    finite = np.isfinite(x) & np.isfinite(y)
    xmin, xmax = np.nanmin(x[finite]), np.nanmax(x[finite])
    ymin, ymax = np.nanmin(y[finite]), np.nanmax(y[finite])
    dx, dy = xmax - xmin, ymax - ymin
    ax.set_xlim(xmin - pad_fraction * dx, xmax + pad_fraction * dx)
    ax.set_ylim(ymin - pad_fraction * dy, ymax + pad_fraction * dy)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()


def plot_projected_lonlat_line(ax, lon, lat, *,
                               projection="winkel_tripel",
                               central_longitude=0.0,
                               winkel_standard_parallel=50.467,
                               **kwargs):
    x, y = project_lonlat(lon, lat, projection, central_longitude, winkel_standard_parallel)
    ax.plot(x, y, **kwargs)


def add_graticules(ax, *,
                   projection="winkel_tripel",
                   central_longitude=0.0,
                   winkel_standard_parallel=50.467,
                   interval: int = 60,
                   colour="0.72",
                   linewidth=0.35,
                   alpha=0.75,
                   zorder=1):
    for lon in range(-180, 181, interval):
        lat = np.linspace(-89.9, 89.9, 361)
        plot_projected_lonlat_line(
            ax, np.full_like(lat, float(lon)), lat,
            projection=projection,
            central_longitude=central_longitude,
            winkel_standard_parallel=winkel_standard_parallel,
            color=colour, linewidth=linewidth, alpha=alpha, zorder=zorder,
        )
    for lat_val in range(-60, 61, interval):
        lon = np.linspace(-180, 180, 721)
        plot_projected_lonlat_line(
            ax, lon, np.full_like(lon, float(lat_val)),
            projection=projection,
            central_longitude=central_longitude,
            winkel_standard_parallel=winkel_standard_parallel,
            color=colour, linewidth=linewidth, alpha=alpha, zorder=zorder,
        )


def add_latitude_line(ax, latitude, *,
                      projection="winkel_tripel",
                      central_longitude=0.0,
                      winkel_standard_parallel=50.467,
                      colour="0.35",
                      linewidth=0.5,
                      linestyle="-",
                      alpha=0.8,
                      zorder=2):
    lon = np.linspace(-180, 180, 721)
    plot_projected_lonlat_line(
        ax, lon, np.full_like(lon, float(latitude)),
        projection=projection,
        central_longitude=central_longitude,
        winkel_standard_parallel=winkel_standard_parallel,
        color=colour, linewidth=linewidth, linestyle=linestyle, alpha=alpha, zorder=zorder,
    )


def add_map_border(ax, *,
                   projection="winkel_tripel",
                   central_longitude=0.0,
                   winkel_standard_parallel=50.467,
                   colour="0.2",
                   linewidth=0.6,
                   zorder=8):
    x, y = projected_world_boundary(projection, central_longitude, winkel_standard_parallel)
    ax.plot(x, y, color=colour, linewidth=linewidth, zorder=zorder)


def setup_projected_map(ax,
                        *,
                        projection="winkel_tripel",
                        central_longitude=0.0,
                        winkel_standard_parallel=50.467,
                        show_graticules=True,
                        graticule_interval=60,
                        show_border=True,
                        show_equator=True,
                        show_tropics=False,
                        graticule_zorder=1):
    set_projected_world_extent(ax, projection, central_longitude, winkel_standard_parallel)
    if show_graticules:
        add_graticules(
            ax,
            projection=projection,
            central_longitude=central_longitude,
            winkel_standard_parallel=winkel_standard_parallel,
            interval=graticule_interval,
            zorder=graticule_zorder,
        )
    if show_equator:
        add_latitude_line(
            ax, 0,
            projection=projection,
            central_longitude=central_longitude,
            winkel_standard_parallel=winkel_standard_parallel,
            colour="0.30",
            linewidth=0.5,
            zorder=graticule_zorder + 0.5,
        )
    if show_tropics:
        for lat in (-23.4367, 23.4367):
            add_latitude_line(
                ax, lat,
                projection=projection,
                central_longitude=central_longitude,
                winkel_standard_parallel=winkel_standard_parallel,
                colour="0.42",
                linewidth=0.45,
                linestyle="--",
                zorder=graticule_zorder + 0.5,
            )
    if show_border:
        add_map_border(
            ax,
            projection=projection,
            central_longitude=central_longitude,
            winkel_standard_parallel=winkel_standard_parallel,
            zorder=10,
        )


def list_vector_layers(path: str | Path):
    try:
        import pyogrio
        return pyogrio.list_layers(path)
    except Exception:
        return None


def _score_gadm_candidate(path: Path) -> int:
    name = path.name.lower()
    score = 0
    if "adm0" in name or "adm_0" in name or "gadm_410-levels" in name or "gadm41" in name:
        score += 10
    if path.suffix.lower() in {".gpkg", ".shp", ".geojson", ".json", ".fgb"}:
        score += 3
    if "gadm" in name:
        score += 2
    return score


def find_gadm_adm0_source(gadm_dir: str | Path, explicit_file: str | Path | None = None):
    if explicit_file:
        return Path(explicit_file)
    gadm_dir = Path(gadm_dir)
    if not gadm_dir.exists():
        raise FileNotFoundError(f"GADM directory does not exist: {gadm_dir}")
    candidates = []
    for suffix in ("*.gpkg", "*.shp", "*.geojson", "*.json", "*.fgb"):
        candidates.extend(gadm_dir.rglob(suffix))
    candidates = [p for p in candidates if not p.name.startswith("._")]
    if not candidates:
        raise FileNotFoundError(f"No vector files found under GADM directory: {gadm_dir}")
    candidates = sorted(candidates, key=lambda p: (_score_gadm_candidate(p), -len(str(p))), reverse=True)
    return candidates[0]


def choose_adm0_layer(path: str | Path, explicit_layer=None):
    if explicit_layer is not None:
        return explicit_layer
    layers = list_vector_layers(path)
    if layers is None:
        return None
    # pyogrio returns ndarray-like rows: name, geometry_type
    layer_names = [row[0] for row in layers]
    for key in ("ADM_0", "ADM0", "adm0", "level0"):
        for layer in layer_names:
            if key.lower() in str(layer).lower():
                return layer
    return layer_names[0] if layer_names else None


def read_gadm_adm0(gadm_dir: str | Path,
                   *,
                   gadm_file: str | Path | None = None,
                   gadm_layer=None):
    """Read GADM ADM0 polygons. CRS is assumed WGS84 if no CRS is usable."""
    import geopandas as gpd
    source = find_gadm_adm0_source(gadm_dir, gadm_file)
    layer = choose_adm0_layer(source, gadm_layer)

    kwargs = {}
    if layer is not None and source.suffix.lower() == ".gpkg":
        kwargs["layer"] = layer
    try:
        gdf = gpd.read_file(source, **kwargs)
    except Exception as exc:
        # Try pyogrio engine if available.
        try:
            gdf = gpd.read_file(source, engine="pyogrio", **kwargs)
        except Exception as exc2:
            raise RuntimeError(f"Could not load GADM polygons from {source}: {exc2}") from exc

    gdf = gdf.loc[~gdf.geometry.isna()].copy()
    gdf["geometry"] = gdf.geometry.make_valid() if hasattr(gdf.geometry, "make_valid") else gdf.geometry
    gdf = gdf[["geometry"]].copy()

    # Avoid fragile EPSG lookup by setting an explicit WGS84 lon/lat CRS if needed.
    try:
        if gdf.crs is None:
            gdf = gdf.set_crs(get_lonlat_crs(), allow_override=True)
    except Exception:
        pass

    return gdf


def _iter_polygon_exteriors(geom):
    """Yield exterior coordinate arrays from Polygon/MultiPolygon-like geometries."""
    if geom is None or geom.is_empty:
        return
    gtype = geom.geom_type
    if gtype == "Polygon":
        yield np.asarray(geom.exterior.coords)
    elif gtype == "MultiPolygon":
        for part in geom.geoms:
            if not part.is_empty:
                yield np.asarray(part.exterior.coords)
    elif gtype == "GeometryCollection":
        for part in geom.geoms:
            yield from _iter_polygon_exteriors(part)


def project_geometries_from_lonlat(gdf,
                                   *,
                                   projection="winkel_tripel",
                                   central_longitude=0.0,
                                   winkel_standard_parallel=50.467):
    import geopandas as gpd
    from shapely.ops import transform

    transformer = make_lonlat_transformer(projection, central_longitude, winkel_standard_parallel)
    def _xy(x, y, z=None):
        return transformer.transform(x, y)
    out = gdf.copy()
    out["geometry"] = out.geometry.apply(lambda geom: transform(_xy, geom) if geom is not None else None)
    # Manually set projected CRS if possible; not essential for plotting.
    try:
        out = out.set_crs(get_map_crs(projection, central_longitude, winkel_standard_parallel), allow_override=True)
    except Exception:
        pass
    return out



def plot_projected_land(ax,
                        land_gdf,
                        *,
                        projection="winkel_tripel",
                        central_longitude=0.0,
                        winkel_standard_parallel=50.467,
                        facecolor="0.92",
                        edgecolor="0.50",
                        linewidth=0.25,
                        zorder=7,
                        max_polygons: int | None = None,
                        rasterized: bool = True):
    """Plot land polygons as Matplotlib patches to avoid GeoPandas aspect errors.

    ``rasterized=True`` is important for publication SVG/PDF export: the map
    data and GADM polygons are kept as compact raster layers, while labels,
    graticules and map borders remain editable vector elements.
    """
    if land_gdf is None or len(land_gdf) == 0:
        return None
    try:
        land_proj = project_geometries_from_lonlat(
            land_gdf,
            projection=projection,
            central_longitude=central_longitude,
            winkel_standard_parallel=winkel_standard_parallel,
        )
        patches = []
        n = 0
        for geom in land_proj.geometry:
            for coords in _iter_polygon_exteriors(geom):
                if coords.shape[0] < 3:
                    continue
                patches.append(plt.Polygon(coords[:, :2], closed=True))
                n += 1
                if max_polygons is not None and n >= max_polygons:
                    break
            if max_polygons is not None and n >= max_polygons:
                break
        if not patches:
            return None
        coll = PatchCollection(
            patches,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            zorder=zorder,
        )
        coll.set_rasterized(bool(rasterized))
        ax.add_collection(coll)
        return coll
    except Exception as exc:
        warnings.warn(f"Could not plot projected land polygons: {exc}")
        return None


def prepare_projected_land_coords(land_gdf,
                                  *,
                                  projection="winkel_tripel",
                                  central_longitude=0.0,
                                  winkel_standard_parallel=50.467,
                                  max_polygons: int | None = None):
    """Pre-project GADM land polygon exterior coordinates once for repeated maps."""
    if land_gdf is None or len(land_gdf) == 0:
        return []
    land_proj = project_geometries_from_lonlat(
        land_gdf,
        projection=projection,
        central_longitude=central_longitude,
        winkel_standard_parallel=winkel_standard_parallel,
    )
    coords_list = []
    n = 0
    for geom in land_proj.geometry:
        for coords in _iter_polygon_exteriors(geom):
            if coords.shape[0] < 3:
                continue
            coords_list.append(np.asarray(coords[:, :2], dtype=float))
            n += 1
            if max_polygons is not None and n >= max_polygons:
                return coords_list
    return coords_list


def plot_projected_land_coords(ax,
                               coords_list,
                               *,
                               facecolor="0.92",
                               edgecolor="0.50",
                               linewidth=0.25,
                               zorder=7,
                               rasterized: bool = True):
    """Plot pre-projected land polygon coordinates on an axis."""
    if not coords_list:
        return None
    patches = [plt.Polygon(coords, closed=True) for coords in coords_list if len(coords) >= 3]
    if not patches:
        return None
    coll = PatchCollection(
        patches,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    coll.set_rasterized(bool(rasterized))
    ax.add_collection(coll)
    return coll


# ---------------------------------------------------------------------
# Data I/O helpers
# ---------------------------------------------------------------------

def expected_metric_file_name(component: str, scenario: str, confidence: str, data_type: str, location_kind: str) -> str:
    return f"{component}_{scenario}_{confidence}_{data_type}_{location_kind}_metrics.parquet"


def resolve_metric_file_path(processed_base_dir: str | Path,
                             component: str,
                             scenario: str,
                             confidence: str,
                             data_type: str = "values",
                             location_kind: str = "tide_gauge",
                             use_legacy_flat: bool = True) -> Path:
    processed_base_dir = Path(processed_base_dir)
    filename = expected_metric_file_name(component, scenario, confidence, data_type, location_kind)
    candidates = [
        processed_base_dir / confidence / filename,
        processed_base_dir / filename,
    ]
    if use_legacy_flat:
        candidates.extend(processed_base_dir.glob(f"**/{filename}"))
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find processed metric file: {filename} under {processed_base_dir}")


def read_metric_file(processed_base_dir: str | Path,
                     component: str,
                     scenario: str,
                     confidence: str,
                     data_type: str = "values",
                     location_kind: str = "tide_gauge",
                     years: Sequence[int] | None = None,
                     columns: Sequence[str] | None = None) -> pd.DataFrame:
    path = resolve_metric_file_path(processed_base_dir, component, scenario, confidence, data_type, location_kind)
    df = pd.read_parquet(path, columns=columns)
    if years is not None and "year" in df.columns:
        df = df.loc[df["year"].isin(list(years))].copy()
    # Make metadata explicit in case old files missed columns.
    for col, val in {"component": component, "scenario": scenario, "confidence": confidence, "data_type": data_type}.items():
        if col not in df.columns:
            df[col] = val
    return df


def load_tide_gauge_metrics(processed_base_dir: str | Path,
                            *,
                            components: Sequence[str],
                            scenarios: Sequence[str],
                            confidence_levels: Sequence[str],
                            years: Sequence[int],
                            data_type: str = "values") -> pd.DataFrame:
    cols = [
        "component", "scenario", "confidence", "data_type",
        "location_id", "location_name", "lat", "lon",
        "year", "q17", "q50", "q83", "likely_range", "abs_median",
    ]
    frames = []
    missing = []
    for confidence in confidence_levels:
        for scenario in scenarios:
            for component in components:
                try:
                    df = read_metric_file(
                        processed_base_dir,
                        component=component,
                        scenario=scenario,
                        confidence=confidence,
                        data_type=data_type,
                        location_kind="tide_gauge",
                        years=years,
                    )
                    keep = [c for c in cols if c in df.columns]
                    frames.append(df[keep].copy())
                except FileNotFoundError as exc:
                    missing.append(str(exc))
    if missing:
        raise FileNotFoundError("Missing tide-gauge metric files:\n" + "\n".join(missing[:20]))
    out = pd.concat(frames, ignore_index=True)
    if "abs_median" not in out.columns and "q50" in out.columns:
        out["abs_median"] = out["q50"].abs()
    if "likely_range" not in out.columns and {"q17", "q83"}.issubset(out.columns):
        out["likely_range"] = out["q83"] - out["q17"]
    return out


def grid_metrics_output_path(output_dir: str | Path, confidence: str, component: str, scenario: str, data_type: str = "values") -> Path:
    return ensure_dir(Path(output_dir) / confidence) / f"{component}_{scenario}_{confidence}_{data_type}_grid_metrics.parquet"


def wrap_longitudes_to_180(lon):
    lon = np.asarray(lon, dtype=float)
    return ((lon + 180.0) % 360.0) - 180.0


def prepare_grid_metric_frame(df: pd.DataFrame, coord_round_decimals: int = 6) -> pd.DataFrame:
    df = df.copy()
    if "abs_median" not in df.columns and "q50" in df.columns:
        df["abs_median"] = df["q50"].abs()
    if "likely_range" not in df.columns and {"q17", "q83"}.issubset(df.columns):
        df["likely_range"] = df["q83"] - df["q17"]
    df["lon_wrapped"] = wrap_longitudes_to_180(df["lon"].to_numpy())
    df["lat_grid"] = df["lat"].round(coord_round_decimals)
    df["lon_grid"] = df["lon_wrapped"].round(coord_round_decimals)
    return df


def load_grid_metrics(grid_metrics_dir: str | Path,
                      *,
                      components: Sequence[str],
                      scenarios: Sequence[str],
                      confidence_levels: Sequence[str],
                      years: Sequence[int],
                      data_type: str = "values") -> pd.DataFrame:
    frames = []
    missing = []
    grid_metrics_dir = Path(grid_metrics_dir)
    for confidence in confidence_levels:
        for scenario in scenarios:
            for component in components:
                path = grid_metrics_output_path(grid_metrics_dir, confidence, component, scenario, data_type)
                if not path.exists():
                    missing.append(str(path))
                    continue
                df = pd.read_parquet(path)
                df = df.loc[df["year"].isin(list(years))].copy()
                frames.append(prepare_grid_metric_frame(df))
    if missing:
        raise FileNotFoundError("Missing grid metric files:\n" + "\n".join(missing[:30]))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------
# Dominance and change logic
# ---------------------------------------------------------------------

def classify_primary_components(metrics_df: pd.DataFrame,
                                *,
                                components: Sequence[str] | None = None,
                                require_complete_component_set: bool = False) -> pd.DataFrame:
    """Classify primary component for magnitude and uncertainty at each location/year."""
    df = metrics_df.copy()
    if components is not None:
        df = df.loc[df["component"].isin(list(components))].copy()
    required = set(components or sorted(df["component"].dropna().unique()))

    index_cols = ["confidence", "scenario", "data_type", "location_id", "location_name", "lat", "lon", "year"]
    if "lon_grid" in df.columns:
        index_cols.extend(["lat_grid", "lon_grid"])

    rows = []
    for metric, value_col in [("magnitude", "abs_median"), ("uncertainty", "likely_range")]:
        work = df[index_cols + ["component", value_col]].copy()
        work = work.rename(columns={value_col: "metric_value"})
        for key, group in work.groupby(index_cols, dropna=False):
            if not isinstance(key, tuple):
                key = (key,)
            row = dict(zip(index_cols, key))
            g = group.dropna(subset=["metric_value"]).copy()
            available = set(g["component"].astype(str))
            missing_components = sorted(required - available)
            row["metric"] = metric
            row["n_components_available"] = len(available)
            row["n_components_missing"] = len(missing_components)
            row["missing_components"] = ";".join(missing_components)
            row["component_set_complete"] = len(missing_components) == 0
            if require_complete_component_set and missing_components:
                row["primary_component"] = np.nan
                row["primary_value"] = np.nan
                row["second_component"] = np.nan
                row["second_value"] = np.nan
            elif g.empty:
                row["primary_component"] = np.nan
                row["primary_value"] = np.nan
                row["second_component"] = np.nan
                row["second_value"] = np.nan
            else:
                g = g.sort_values(["metric_value", "component"], ascending=[False, True])
                row["primary_component"] = g.iloc[0]["component"]
                row["primary_value"] = float(g.iloc[0]["metric_value"])
                if len(g) > 1:
                    row["second_component"] = g.iloc[1]["component"]
                    row["second_value"] = float(g.iloc[1]["metric_value"])
                else:
                    row["second_component"] = np.nan
                    row["second_value"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def classify_sequence_change(components_by_year: Sequence, years: Sequence[int] = (2020, 2050, 2100, 2150)) -> str:
    seq = [None if pd.isna(x) else str(x) for x in components_by_year]
    if len(seq) != len(years) or any(x is None for x in seq):
        return "missing_primary"

    transitions = [seq[i] != seq[i - 1] for i in range(1, len(seq))]
    n_transitions = int(sum(transitions))
    if n_transitions == 0:
        return "stable_all_horizons"
    if n_transitions > 1:
        return "changed_multiple_times"

    # Exactly one consecutive transition. Label relative to 2020 baseline.
    change_index = transitions.index(True) + 1
    if years[change_index] == 2050:
        return "changed_2020_to_2050_only"
    if years[change_index] == 2100:
        return "changed_2020_to_2100"
    if years[change_index] == 2150:
        return "changed_2020_to_2150"
    return f"changed_2020_to_{years[change_index]}"


def make_change_sequences(dominance_df: pd.DataFrame,
                          years: Sequence[int] = (2020, 2050, 2100, 2150)) -> pd.DataFrame:
    """Convert long dominance records into one row per location/metric sequence.

    Important implementation note:
    this deliberately uses ``DataFrame.pivot`` rather than
    ``pivot_table(..., dropna=False)``. In recent pandas versions, pivot_table
    with many index columns and ``dropna=False`` can materialise a cartesian
    product of the index levels, which can exhaust memory and crash the kernel
    even for small tide-gauge datasets.
    """
    df = dominance_df.copy()

    index_cols = ["confidence", "scenario", "data_type", "metric", "location_id", "location_name", "lat", "lon"]
    if "lat_grid" in df.columns:
        index_cols.extend(["lat_grid", "lon_grid"])

    missing_cols = [c for c in [*index_cols, "year", "primary_component"] if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Cannot build change sequences; missing columns: {missing_cols}")

    work = df.loc[df["year"].isin(list(years)), index_cols + ["year", "primary_component"]].copy()

    dup = work.duplicated(index_cols + ["year"], keep=False)
    if dup.any():
        examples = work.loc[dup, index_cols + ["year"]].head(20)
        raise ValueError(
            "Duplicate dominance records found for at least one "
            "confidence/scenario/location/metric/year combination. "
            f"Examples:\n{examples}"
        )

    # Pivot only observed rows. This prevents a very large cartesian product.
    wide = (
        work
        .pivot(index=index_cols, columns="year", values="primary_component")
        .reset_index()
    )

    # Ensure requested year columns exist and are ordered.
    for year in years:
        if year not in wide.columns:
            wide[year] = np.nan

    wide["change_class"] = wide.apply(
        lambda r: classify_sequence_change([r[year] for year in years], years=years),
        axis=1,
    )

    for year in years:
        wide[f"component_{year}"] = wide[year]
    wide = wide.drop(columns=[year for year in years if year in wide.columns])

    return wide


# ---------------------------------------------------------------------
# Raster/grid utilities
# ---------------------------------------------------------------------

def coord_edges_from_centres(centres: np.ndarray) -> np.ndarray:
    centres = np.asarray(centres, dtype=float)
    centres = np.sort(np.unique(centres))
    if len(centres) == 1:
        step = 1.0
        return np.array([centres[0] - step / 2.0, centres[0] + step / 2.0])
    mids = (centres[:-1] + centres[1:]) / 2.0
    first = centres[0] - (mids[0] - centres[0])
    last = centres[-1] + (centres[-1] - mids[-1])
    return np.concatenate([[first], mids, [last]])


def flat_grid_to_array(df: pd.DataFrame, value_col: str):
    """Convert flat grid table into lat × lon array and edge coordinates."""
    work = df.copy()
    if "lon_grid" not in work.columns:
        work = prepare_grid_metric_frame(work)
    lats = np.sort(work["lat_grid"].dropna().unique())
    lons = np.sort(work["lon_grid"].dropna().unique())
    pivot = work.pivot_table(index="lat_grid", columns="lon_grid", values=value_col, aggfunc="first")
    pivot = pivot.reindex(index=lats, columns=lons)
    arr = pivot.to_numpy()
    lon_edges = coord_edges_from_centres(lons)
    lat_edges = coord_edges_from_centres(lats)
    return arr, lon_edges, lat_edges, lons, lats


def component_code_maps(components: Sequence[str]):
    codes = {component: i + 1 for i, component in enumerate(components)}
    rev = {v: k for k, v in codes.items()}
    colours = ["#FFFFFF"] + [COMPONENT_COLOURS.get(c, "#999999") for c in components]
    cmap = ListedColormap(colours)
    norm = BoundaryNorm(np.arange(-0.5, len(components) + 1.5, 1.0), cmap.N)
    return codes, rev, cmap, norm


def add_component_code_column(df: pd.DataFrame, components: Sequence[str]) -> pd.DataFrame:
    codes, _, _, _ = component_code_maps(components)
    out = df.copy()
    out["component_code"] = out["primary_component"].map(codes).astype("float")
    return out


def sanitise_lonlat_edges_for_projection(lon_edges, lat_edges, *, eps: float = 1e-7):
    """Clip grid-edge coordinates to the valid lon/lat domain before projection.

    The AR6 1° grid can contain centre coordinates whose inferred edges extend
    slightly beyond ±180° longitude or ±90° latitude. Some PROJ projections return
    non-finite values for those outside-domain edges; Matplotlib pcolormesh then
    fails because X/Y edge arrays must be finite.
    """
    lon_edges = np.asarray(lon_edges, dtype=float)
    lat_edges = np.asarray(lat_edges, dtype=float)

    if not np.isfinite(lon_edges).all() or not np.isfinite(lat_edges).all():
        raise ValueError("Grid edge coordinates contain non-finite lon/lat values before projection.")

    # Keep longitudes within the standard geographic domain. Clipping instead of
    # wrapping preserves edge ordering for the global grid.
    lon_edges = np.clip(lon_edges, -180.0, 180.0)

    # Avoid exact poles for projections/PROJ builds that return non-finite values
    # at ±90 degrees. The offset is far below the plotting resolution.
    lat_edges = np.clip(lat_edges, -90.0 + eps, 90.0 - eps)
    return lon_edges, lat_edges


def _assert_finite_projected_edges(x, y, *, context: str = "projected grid edges"):
    x_arr = np.asarray(np.ma.filled(x, np.nan), dtype=float)
    y_arr = np.asarray(np.ma.filled(y, np.nan), dtype=float)
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not finite.all():
        n_bad = int((~finite).sum())
        n_total = int(finite.size)
        raise ValueError(
            f"{context} contain {n_bad:,} non-finite points out of {n_total:,}. "
            "This usually indicates grid edges outside the valid lon/lat domain "
            "or a projection/PROJ issue."
        )
    return x_arr, y_arr


def project_grid_edges(lon_edges, lat_edges, *,
                       projection="winkel_tripel",
                       central_longitude=0.0,
                       winkel_standard_parallel=50.467,
                       clip_to_valid_geographic: bool = True):
    if clip_to_valid_geographic and str(projection).lower() not in {"lonlat", "latlon", "platecarree", "geographic"}:
        lon_edges, lat_edges = sanitise_lonlat_edges_for_projection(lon_edges, lat_edges)

    lon2, lat2 = np.meshgrid(lon_edges, lat_edges)
    x, y = project_lonlat(lon2, lat2, projection, central_longitude, winkel_standard_parallel)
    return _assert_finite_projected_edges(x, y)


def plot_categorical_grid_panel(ax,
                                df: pd.DataFrame,
                                *,
                                value_col="component_code",
                                components: Sequence[str] = COMPONENTS_DEFAULT,
                                projection="winkel_tripel",
                                central_longitude=0.0,
                                winkel_standard_parallel=50.467,
                                rasterized=True,
                                zorder=3,
                                fallback_to_scatter: bool = True,
                                scatter_marker_size: float = 1.0):
    arr, lon_edges, lat_edges, lons, lats = flat_grid_to_array(df, value_col)
    _, _, cmap, norm = component_code_maps(components)
    try:
        xedges, yedges = project_grid_edges(
            lon_edges, lat_edges,
            projection=projection,
            central_longitude=central_longitude,
            winkel_standard_parallel=winkel_standard_parallel,
        )
        return ax.pcolormesh(
            xedges, yedges, np.asarray(arr, dtype=float),
            cmap=cmap, norm=norm, shading="auto",
            rasterized=rasterized, zorder=zorder,
        )
    except ValueError as exc:
        if not fallback_to_scatter:
            raise
        warnings.warn(
            "pcolormesh grid plotting failed; falling back to projected grid-cell "
            f"centre scatter. Underlying error: {exc}",
            stacklevel=2,
        )
        lon2, lat2 = np.meshgrid(lons, lats)
        x, y = project_lonlat(lon2, lat2, projection, central_longitude, winkel_standard_parallel)
        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(arr)
        return ax.scatter(
            np.asarray(x)[finite], np.asarray(y)[finite],
            c=np.asarray(arr, dtype=float)[finite],
            cmap=cmap, norm=norm,
            s=scatter_marker_size, marker="s", linewidths=0,
            rasterized=rasterized, zorder=zorder,
        )



def plot_continuous_grid_panel(ax,
                               df: pd.DataFrame,
                               *,
                               value_col: str,
                               cmap="viridis",
                               vmin=None,
                               vmax=None,
                               norm=None,
                               projection="winkel_tripel",
                               central_longitude=0.0,
                               winkel_standard_parallel=50.467,
                               rasterized=True,
                               zorder=3,
                               fallback_to_scatter: bool = True,
                               scatter_marker_size: float = 1.0):
    arr, lon_edges, lat_edges, lons, lats = flat_grid_to_array(df, value_col)
    mappable_kwargs = dict(cmap=cmap)
    if norm is not None:
        mappable_kwargs["norm"] = norm
    else:
        mappable_kwargs["vmin"] = vmin
        mappable_kwargs["vmax"] = vmax
    try:
        xedges, yedges = project_grid_edges(
            lon_edges, lat_edges,
            projection=projection,
            central_longitude=central_longitude,
            winkel_standard_parallel=winkel_standard_parallel,
        )
        return ax.pcolormesh(
            xedges, yedges, np.asarray(arr, dtype=float),
            shading="auto", rasterized=rasterized, zorder=zorder,
            **mappable_kwargs,
        )
    except ValueError as exc:
        if not fallback_to_scatter:
            raise
        warnings.warn(
            "pcolormesh grid plotting failed; falling back to projected grid-cell "
            f"centre scatter. Underlying error: {exc}",
            stacklevel=2,
        )
        lon2, lat2 = np.meshgrid(lons, lats)
        x, y = project_lonlat(lon2, lat2, projection, central_longitude, winkel_standard_parallel)
        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(arr)
        return ax.scatter(
            np.asarray(x)[finite], np.asarray(y)[finite],
            c=np.asarray(arr, dtype=float)[finite],
            s=scatter_marker_size, marker="s", linewidths=0,
            rasterized=rasterized, zorder=zorder,
            **mappable_kwargs,
        )

def plot_scenario_agreement_stipple(ax,
                                    agreement_df: pd.DataFrame,
                                    *,
                                    confidence: str,
                                    year: int,
                                    metric: str,
                                    projection="winkel_tripel",
                                    central_longitude=0.0,
                                    winkel_standard_parallel=50.467,
                                    stride: int = 2,
                                    max_points: int = 12000,
                                    marker: str = ".",
                                    marker_size: float = 0.55,
                                    colour: str = "black",
                                    alpha: float = 0.42,
                                    random_seed: int = 42,
                                    rasterized: bool = True,
                                    zorder: float = 6,
                                    thinning: str = "regular_grid"):
    """Plot stippling where two scenarios share the same dominant component.

    The previous implementation used row-order thinning, which can create
    visually uneven dot patterns when the underlying table is not sorted
    spatially.  The default ``regular_grid`` method thins by lon/lat grid index
    instead, giving a more even geographic stipple pattern.
    """
    if agreement_df is None or agreement_df.empty:
        return None
    sub = agreement_df.loc[
        agreement_df["confidence"].eq(confidence)
        & agreement_df["year"].eq(year)
        & agreement_df["metric"].eq(metric)
        & agreement_df["same_dominant_component"].fillna(False)
    ].copy()
    if sub.empty:
        return None

    lon_col = "lon_grid" if "lon_grid" in sub.columns else "lon"
    lat_col = "lat_grid" if "lat_grid" in sub.columns else "lat"
    sub = sub.loc[sub[lon_col].notna() & sub[lat_col].notna()].copy()
    if sub.empty:
        return None

    stride = max(1, int(stride))
    if thinning == "regular_grid":
        lon_vals = np.sort(sub[lon_col].dropna().unique())
        lat_vals = np.sort(sub[lat_col].dropna().unique())
        keep_lons = set(lon_vals[::stride])
        keep_lats = set(lat_vals[::stride])
        sub = sub.loc[sub[lon_col].isin(keep_lons) & sub[lat_col].isin(keep_lats)].copy()
    elif thinning == "row_stride":
        sub = sub.sort_values([lat_col, lon_col]).iloc[::stride].copy()
    elif thinning == "none":
        pass
    else:
        raise ValueError("thinning must be 'regular_grid', 'row_stride', or 'none'")

    if len(sub) > max_points:
        # Stratified deterministic thinning over the projected map extent. This
        # avoids the visibly clumpy pattern produced by a purely random sample.
        rng = np.random.default_rng(int(random_seed))
        lon_bins = max(8, int(np.sqrt(max_points * 2)))
        lat_bins = max(4, int(lon_bins / 2))
        work = sub.copy()
        work["_lon_bin"] = pd.cut(work[lon_col], bins=lon_bins, labels=False, include_lowest=True)
        work["_lat_bin"] = pd.cut(work[lat_col], bins=lat_bins, labels=False, include_lowest=True)
        groups = []
        per_bin = max(1, int(np.ceil(max_points / max(1, work.groupby(["_lon_bin", "_lat_bin"], dropna=True).ngroups))))
        for _, g in work.groupby(["_lon_bin", "_lat_bin"], dropna=True):
            if len(g) <= per_bin:
                groups.append(g)
            else:
                groups.append(g.sample(n=per_bin, random_state=int(rng.integers(0, 2**31 - 1))))
        sub = pd.concat(groups, ignore_index=True)
        if len(sub) > max_points:
            sub = sub.sample(n=int(max_points), random_state=int(random_seed))

    x, y = project_lonlat(
        sub[lon_col].to_numpy(),
        sub[lat_col].to_numpy(),
        projection=projection,
        central_longitude=central_longitude,
        winkel_standard_parallel=winkel_standard_parallel,
    )
    finite = np.isfinite(x) & np.isfinite(y)
    return ax.scatter(
        np.asarray(x)[finite], np.asarray(y)[finite],
        s=marker_size,
        c=colour,
        marker=marker,
        alpha=alpha,
        linewidths=0,
        rasterized=rasterized,
        zorder=zorder,
    )


# ---------------------------------------------------------------------
# Stress-test data products
# ---------------------------------------------------------------------

def build_component_high_composites(metrics_df: pd.DataFrame,
                                    *,
                                    components: Sequence[str],
                                    target_quantile_high: str = "q83",
                                    other_quantile_low: str = "q17") -> pd.DataFrame:
    """Build target-component q83 + all-other-components q17 synthetic totals."""
    idx = ["confidence", "scenario", "data_type", "location_id", "location_name", "lat", "lon", "year"]
    if "lat_grid" in metrics_df.columns:
        idx.extend(["lat_grid", "lon_grid"])
    cols = idx + ["component", target_quantile_high, other_quantile_low]
    df = metrics_df.loc[metrics_df["component"].isin(components), cols].copy()

    wide_high = df.pivot_table(index=idx, columns="component", values=target_quantile_high, aggfunc="first")
    wide_low = df.pivot_table(index=idx, columns="component", values=other_quantile_low, aggfunc="first")

    records = []
    for target in components:
        if target not in wide_high.columns or target not in wide_low.columns:
            continue
        total = pd.Series(0.0, index=wide_high.index)
        complete = pd.Series(True, index=wide_high.index)
        for component in components:
            values = wide_high[component] if component == target else wide_low[component]
            complete &= values.notna()
            total = total + values.fillna(0.0)
        tmp = total.reset_index(name="synthetic_total")
        tmp["target_component"] = target
        tmp["complete_component_set"] = complete.to_numpy()
        records.append(tmp)
    if not records:
        return pd.DataFrame()
    return pd.concat(records, ignore_index=True)


def build_component_high_minmax_range(component_high_df: pd.DataFrame) -> pd.DataFrame:
    idx = ["confidence", "scenario", "data_type", "location_id", "location_name", "lat", "lon", "year"]
    if "lat_grid" in component_high_df.columns:
        idx.extend(["lat_grid", "lon_grid"])
    out = (
        component_high_df
        .groupby(idx, dropna=False)
        .agg(
            min_synthetic_total=("synthetic_total", "min"),
            max_synthetic_total=("synthetic_total", "max"),
            minmax_range=("synthetic_total", lambda s: float(s.max() - s.min())),
            n_target_components=("target_component", "nunique"),
            all_target_totals_complete=("complete_component_set", "all"),
        )
        .reset_index()
    )
    return out


# ---------------------------------------------------------------------
# Polar composition chart helpers
# ---------------------------------------------------------------------

def build_metric_long_for_site_charts(metrics_df: pd.DataFrame,
                                      *,
                                      components: Sequence[str]) -> pd.DataFrame:
    df = metrics_df.loc[metrics_df["component"].isin(components)].copy()
    if "abs_median" not in df.columns:
        df["abs_median"] = df["q50"].abs()
    if "likely_range" not in df.columns:
        df["likely_range"] = df["q83"] - df["q17"]
    mag = df.copy()
    mag["metric"] = "magnitude"
    mag["metric_value"] = mag["abs_median"]
    unc = df.copy()
    unc["metric"] = "uncertainty"
    unc["metric_value"] = unc["likely_range"]
    out = pd.concat([mag, unc], ignore_index=True)
    return out


def select_sites(metrics_df: pd.DataFrame,
                 *,
                 site_location_ids: Sequence[int] | None = None,
                 site_name_contains: Sequence[str] | None = None,
                 site_selection_csv: str | Path | None = None,
                 site_selection_csv_id_column: str = "location_id",
                 max_auto_selected_sites: int = 4) -> pd.DataFrame:
    locs = (
        metrics_df[["location_id", "location_name", "lat", "lon"]]
        .drop_duplicates("location_id")
        .sort_values(["location_name", "location_id"])
        .reset_index(drop=True)
    )
    selected_ids = set()
    if site_location_ids:
        selected_ids.update(int(x) for x in site_location_ids)
    if site_name_contains:
        patterns = [str(p).lower() for p in site_name_contains]
        mask = locs["location_name"].astype(str).str.lower().apply(lambda s: any(p in s for p in patterns))
        selected_ids.update(locs.loc[mask, "location_id"].astype(int).tolist())
    if site_selection_csv:
        s = pd.read_csv(site_selection_csv)
        selected_ids.update(s[site_selection_csv_id_column].dropna().astype(int).tolist())

    if selected_ids:
        selected = locs.loc[locs["location_id"].isin(selected_ids)].copy()
    else:
        # Default: choose sites with the largest variation in proportions.
        work = metrics_df.copy()
        if "abs_median" not in work.columns:
            work["abs_median"] = work["q50"].abs()
        score = (
            work
            .groupby("location_id")
            .agg(score=("abs_median", lambda s: float(np.nanmax(s) - np.nanmin(s))))
            .reset_index()
            .sort_values("score", ascending=False)
        )
        selected = locs.loc[locs["location_id"].isin(score.head(max_auto_selected_sites)["location_id"])].copy()

    if selected.empty:
        raise ValueError("No sites matched the requested site selection.")
    return selected.reset_index(drop=True)



def polar_sector_layout(years=(2050, 2100, 2150)):
    """Return sector definitions for magnitude-left / uncertainty-right chart.

    Within each quadrant, years are ordered visually from top to bottom:
    2050, 2100, 2150 by default. This means right-side uncertainty sectors run
    in the specified angular direction.
    """
    years = list(years)
    sectors = []

    def add_quadrant(metric, confidence, start_deg, end_deg):
        bounds = np.linspace(start_deg, end_deg, len(years) + 1)
        for i, year in enumerate(years):
            a, b = float(bounds[i]), float(bounds[i + 1])
            sectors.append({
                "metric": metric,
                "confidence": confidence,
                "year": int(year),
                "theta1": min(a, b),
                "theta2": max(a, b),
                "theta_start_raw": a,
                "theta_end_raw": b,
            })

    # Left side: magnitude. Top half medium, bottom half low.
    add_quadrant("magnitude", "medium_confidence", 90, 180)
    add_quadrant("magnitude", "low_confidence", 180, 270)

    # Right side: uncertainty. Reverse angular direction so top-to-bottom year
    # order matches the magnitude side.
    add_quadrant("uncertainty", "medium_confidence", 90, 0)
    add_quadrant("uncertainty", "low_confidence", 360, 270)
    return sectors

def prepare_sector_components(metric_long: pd.DataFrame,
                              *,
                              location_id: int,
                              scenario: str,
                              components: Sequence[str],
                              years: Sequence[int],
                              confidence_levels=("medium_confidence", "low_confidence")) -> pd.DataFrame:
    sub = metric_long.loc[
        metric_long["location_id"].eq(location_id)
        & metric_long["scenario"].eq(scenario)
        & metric_long["year"].isin(list(years))
        & metric_long["confidence"].isin(list(confidence_levels))
        & metric_long["component"].isin(list(components))
    ].copy()
    keys = ["metric", "confidence", "year"]
    totals = sub.groupby(keys, dropna=False).agg(total_value=("metric_value", "sum")).reset_index()
    sub = sub.merge(totals, on=keys, how="left", validate="many_to_one")
    sub["proportion"] = np.where(sub["total_value"] > 0, sub["metric_value"] / sub["total_value"], np.nan)
    return sub



def draw_polar_composition_chart(ax,
                                 sector_df: pd.DataFrame,
                                 *,
                                 scenario: str,
                                 years=(2050, 2100, 2150),
                                 components=COMPONENTS_DEFAULT,
                                 value_order_mode="largest_outer",
                                 low_confidence_paler=True,
                                 low_confidence_lighten_amount=0.48,
                                 show_total_marker_arcs=False,
                                 total_marker_colour="black",
                                 total_marker_linewidth=1.0,
                                 total_marker_outer_radius=1.035,
                                 inner_radius=0.14,
                                 outer_radius=1.0,
                                 sector_gap_degrees=0.9,
                                 draw_year_labels=True,
                                 year_label_radius=None,
                                 year_label_size=7.5,
                                 year_label_rotation="sector",
                                 year_label_position="inside",
                                 year_label_outside_offset=0.105,
                                 border_linewidth=0.7,
                                 border_colour="black",
                                 divider_linewidth=0.65,
                                 confidence_divider_linewidth=None,
                                 divider_colour="black",
                                 title: str | None = None):
    """Draw a composition-normalised polar chart with optional total marker arcs."""
    ax.set_aspect("equal")
    ax.set_xlim(-1.22, 1.22)
    ax.set_ylim(-1.22, 1.22)
    ax.axis("off")

    if confidence_divider_linewidth is None:
        confidence_divider_linewidth = divider_linewidth * 0.85

    # Border and metric/confidence dividers.
    ax.add_patch(Circle((0, 0), outer_radius, fill=False, edgecolor=border_colour, linewidth=border_linewidth, zorder=20))
    ax.plot([0, 0], [-outer_radius, outer_radius], color=divider_colour, linewidth=divider_linewidth, zorder=21)
    ax.plot([-outer_radius, outer_radius], [0, 0], color=divider_colour, linewidth=confidence_divider_linewidth, zorder=21)

    max_total = float(sector_df["total_value"].max()) if "total_value" in sector_df else np.nan
    if not np.isfinite(max_total) or max_total <= 0:
        max_total = 1.0

    if year_label_radius is None:
        if str(year_label_position).lower() == "outside":
            year_label_radius = outer_radius + float(year_label_outside_offset)
        else:
            year_label_radius = inner_radius + 0.53 * (outer_radius - inner_radius)

    for sector in polar_sector_layout(years):
        theta1, theta2 = sector["theta1"], sector["theta2"]
        # Apply narrow angular gap.
        pad = sector_gap_degrees / 2.0
        theta1p, theta2p = theta1 + pad, theta2 - pad

        sub = sector_df.loc[
            sector_df["metric"].eq(sector["metric"])
            & sector_df["confidence"].eq(sector["confidence"])
            & sector_df["year"].eq(sector["year"])
        ].copy()

        if sub.empty or sub["proportion"].isna().all():
            # Empty sector track.
            ax.add_patch(Wedge((0, 0), outer_radius, theta1p, theta2p, width=outer_radius - inner_radius,
                               facecolor="white", edgecolor="0.86", linewidth=0.25, zorder=2))
        else:
            # Sort components for value-ordered sectors.
            sub = sub.loc[sub["component"].isin(list(components))].copy()
            if value_order_mode == "largest_outer":
                sub = sub.sort_values(["proportion", "component"], ascending=[True, True])
            elif value_order_mode == "largest_inner":
                sub = sub.sort_values(["proportion", "component"], ascending=[False, True])
            else:
                # Fixed component order.
                order_map = {c: i for i, c in enumerate(components)}
                sub["_order"] = sub["component"].map(order_map)
                sub = sub.sort_values("_order")

            r0 = inner_radius
            usable = outer_radius - inner_radius
            for _, row in sub.iterrows():
                prop = 0.0 if pd.isna(row["proportion"]) else float(row["proportion"])
                r1 = r0 + max(0.0, prop) * usable
                colour = component_colour(
                    row["component"],
                    confidence=row["confidence"],
                    low_confidence_paler=low_confidence_paler,
                    low_confidence_lighten_amount=low_confidence_lighten_amount,
                )
                if r1 > r0:
                    ax.add_patch(Wedge((0, 0), r1, theta1p, theta2p, width=r1 - r0,
                                       facecolor=colour, edgecolor="white", linewidth=0.35, zorder=5))
                r0 = r1

            # Add a faint track if roundoff did not reach outer radius.
            if r0 < outer_radius:
                ax.add_patch(Wedge((0, 0), outer_radius, theta1p, theta2p, width=outer_radius-r0,
                                   facecolor="white", edgecolor="white", linewidth=0, zorder=3))

        if show_total_marker_arcs:
            total = sub["total_value"].iloc[0] if not sub.empty and "total_value" in sub else np.nan
            if np.isfinite(total) and total > 0:
                frac = min(1.0, float(total) / max_total)
                # Draw an outer arc whose angular length is scaled by total fraction.
                arc_end = theta1p + (theta2p - theta1p) * frac
                ax.add_patch(Wedge((0, 0), total_marker_outer_radius, theta1p, arc_end,
                                   width=0.012, facecolor=total_marker_colour,
                                   edgecolor=total_marker_colour, linewidth=0, zorder=22))

        if draw_year_labels:
            theta_mid_deg = (theta1 + theta2) / 2.0
            mid = math.radians(theta_mid_deg)

            # Publication Figure 2B generally uses outside labels for data charts
            # and inside labels for the blank template.  Outside labels are
            # oriented radially towards the chart centre; inside labels follow
            # the sector orientation but are kept roughly upright.
            if str(year_label_position).lower() == "outside":
                rot = theta_mid_deg + 180.0
                # Keep labels readable while preserving inward-facing placement.
                rot_norm = rot % 360.0
                if 90.0 < rot_norm < 270.0:
                    rot += 180.0
            elif year_label_rotation == "sector":
                rot = theta_mid_deg
                if 90 < (rot % 360.0) < 270:
                    rot += 180
            elif year_label_rotation is None:
                rot = 0
            else:
                rot = float(year_label_rotation)

            ax.text(
                year_label_radius * math.cos(mid),
                year_label_radius * math.sin(mid),
                str(sector["year"]),
                ha="center", va="center",
                fontsize=year_label_size,
                rotation=rot,
                rotation_mode="anchor",
                zorder=25,
            )

    if title:
        ax.set_title(title, fontsize=10.5, pad=8)

    return ax


def draw_blank_polar_template(ax,
                              *,
                              years=(2050, 2100, 2150),
                              inner_radius=0.14,
                              outer_radius=1.0,
                              sector_gap_degrees=0.9,
                              annotate=True,
                              draw_year_labels=True,
                              year_label_radius=None,
                              year_label_size=8,
                              year_label_rotation="sector",
                              border_linewidth=0.8,
                              border_colour="black",
                              divider_linewidth=0.75,
                              confidence_divider_linewidth=0.65,
                              divider_colour="black",
                              medium_label_colour="black",
                              low_label_colour="0.45"):
    """Draw a blank polar template with border, sectors and quadrant annotations."""
    ax.set_aspect("equal")
    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.32, 1.32)
    ax.axis("off")

    if year_label_radius is None:
        year_label_radius = inner_radius + 0.53 * (outer_radius - inner_radius)

    ax.add_patch(Circle((0, 0), outer_radius, fill=False, edgecolor=border_colour, linewidth=border_linewidth, zorder=20))
    ax.plot([0, 0], [-outer_radius, outer_radius], color=divider_colour, linewidth=divider_linewidth, zorder=21)
    ax.plot([-outer_radius, outer_radius], [0, 0], color=divider_colour, linewidth=confidence_divider_linewidth, zorder=21)

    # Sector boundaries and optional in-sector year labels.
    for sector in polar_sector_layout(years):
        theta = math.radians(sector["theta1"])
        ax.plot([inner_radius * math.cos(theta), outer_radius * math.cos(theta)],
                [inner_radius * math.sin(theta), outer_radius * math.sin(theta)],
                color="0.35", linewidth=0.35, zorder=20)
        if draw_year_labels:
            theta_mid_deg = (sector["theta1"] + sector["theta2"]) / 2.0
            theta_mid = math.radians(theta_mid_deg)
            if year_label_rotation == "sector":
                rot = theta_mid_deg
                if 90 < rot < 270:
                    rot += 180
            elif year_label_rotation is None:
                rot = 0
            else:
                rot = float(year_label_rotation)
            ax.text(year_label_radius * math.cos(theta_mid),
                    year_label_radius * math.sin(theta_mid),
                    str(sector["year"]),
                    ha="center", va="center", fontsize=year_label_size,
                    rotation=rot, rotation_mode="anchor")

    # Quadrant endpoints.
    for theta_deg in [0, 90, 180, 270]:
        theta = math.radians(theta_deg)
        ax.plot([inner_radius * math.cos(theta), outer_radius * math.cos(theta)],
                [inner_radius * math.sin(theta), outer_radius * math.sin(theta)],
                color=divider_colour, linewidth=max(0.35, divider_linewidth * 0.65), zorder=21)

    if annotate:
        ax.text(0.0, outer_radius + 0.20, "Medium confidence",
                ha="center", va="center", fontsize=9.5, color=medium_label_colour)
        ax.text(0.0, -outer_radius - 0.20, "Low confidence",
                ha="center", va="center", fontsize=9.5, color=low_label_colour)
        ax.text(-outer_radius - 0.22, 0.0, "Magnitude",
                ha="center", va="center", fontsize=10, rotation=90,
                rotation_mode="anchor")
        ax.text(outer_radius + 0.22, 0.0, "Uncertainty",
                ha="center", va="center", fontsize=10, rotation=-90,
                rotation_mode="anchor")
    return ax


# ---------------------------------------------------------------------
# Misc plotting
# ---------------------------------------------------------------------

def robust_limits(values, lower_q=0.02, upper_q=0.98, symmetric=False):
    arr = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
    if arr.size == 0:
        return None, None
    vmin = float(np.nanquantile(arr, lower_q))
    vmax = float(np.nanquantile(arr, upper_q))
    if symmetric:
        lim = max(abs(vmin), abs(vmax))
        return -lim, lim
    if np.isclose(vmin, vmax):
        pad = abs(vmin) * 0.05 if vmin != 0 else 1.0
        return vmin - pad, vmax + pad
    return vmin, vmax
