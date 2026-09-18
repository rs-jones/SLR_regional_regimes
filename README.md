# IPCC AR6 regional sea-level component analysis

This workflow analyses the component structure of IPCC AR6 regional sea-level
projections and generates publication Figures 2–4 and Supplementary Figures
S1–S4.

## Scientific definitions

Five climate-related drivers are ranked:

- Antarctic Ice Sheet (AIS)
- Greenland Ice Sheet (GIS)
- glaciers
- land-water storage
- ocean dynamics

Vertical land motion is excluded from the main climate-component rankings and
is evaluated separately in Supplementary Figure S3.

For each location and time horizon:

- **magnitude** is the absolute median contribution, `abs(q50)`;
- **uncertainty** is the width of the AR6 likely range, `q83 - q17`;
- the **leading driver** is the component with the largest value for the
  corresponding metric.

**Scenario robustness** in Figure 2 and Supplementary Figure S1 identifies grid
cells where the leading driver is the same under SSP2-4.5 and SSP5-8.5.

Temporal-change classes in Figure 3 and Supplementary Figure S4 refer to
adjacent intervals: 2020–2050, 2050–2100 and 2100–2150.

Supplementary Figure S2 applies a practical dominance-separation criterion. The
leading driver is considered clearly separated only when it exceeds the
second-ranked driver by at least 10% of the leading-driver value. This is a
practical separation criterion, not a formal statistical significance test.

Figure 4 uses diagnostic component-high/others-low sensitivity tests. For each
synthetic total, one component is set to q83 while the other climate-related
components are set to q17. These synthetic totals are not formal probabilistic
total sea-level projections.

## Repository structure

```text
notebooks/
    00_prepare_analysis_inputs.ipynb
    export_tide_gauge_component_values_workbook.ipynb
    02_publication_figure_2_component_dominance_and_sites.ipynb
    03_publication_figure_3_dominance_change_maps.ipynb
    04_publication_figure_4_component_uncertainty_synthetic_maps.ipynb
    supp01_dominant_component_maps_confidence_horizon.ipynb
    supp02_practical_separation_maps.ipynb
    supp03_vertical_land_motion_maps.ipynb
    supp04_dominance_change_maps_by_scenario.ipynb

src/
    ar6_regional.py
    pubfig_helpers.py

data/
    location_list.lst
    projections/
    GADM/
    analysis_inputs/
```

Generated outputs are written to `figures/` and `tables/`.

## Environment

Create and activate the conda environment:

```bash
conda env create -f environment.yml
conda activate ar6-sea-level-components
jupyter lab
```

## Required input data

### IPCC AR6 regional sea-level projections

The workflow uses the regional confidence-output products from the IPCC AR6
sea-level projection dataset:

Garner et al., *IPCC AR6 Sea Level Projections*, Zenodo  
https://doi.org/10.5281/zenodo.6382554

Download `ar6-regional-confidence.zip` and extract it below
`data/projections/`, or allow Notebook 00 to download it automatically. The
bundled `data/location_list.lst` is the corresponding AR6 location list and is
checksum-validated during preprocessing.

Consult the Zenodo record for the required dataset citation and
acknowledgements.

### GADM

Global ADM0 polygons are used to mask and display land. GADM source data are
not included in this archive. Place the required shapefile at:

`data/GADM/gadm_adm0.shp`

See `data/GADM/README.md`.

## Run order

1. `00_prepare_analysis_inputs.ipynb`
2. `export_tide_gauge_component_values_workbook.ipynb` if the all-tide-gauge
   component workbook is required
3. `02_publication_figure_2_component_dominance_and_sites.ipynb`
4. `03_publication_figure_3_dominance_change_maps.ipynb`
5. `04_publication_figure_4_component_uncertainty_synthetic_maps.ipynb`
6. `supp01_dominant_component_maps_confidence_horizon.ipynb`
7. `supp02_practical_separation_maps.ipynb`
8. `supp03_vertical_land_motion_maps.ipynb`
9. `supp04_dominance_change_maps_by_scenario.ipynb`

## Figure specifications

### Figure 2 — Spatial and local structure of leading components of sea-level rise

Global maps show the leading driver in 2050 under SSP2-4.5 (medium confidence).
Magnitude is ranked by absolute median contribution and uncertainty by
likely-range width. Vertical land motion is excluded. Stippling indicates
scenario robustness. Value-ordered circular charts show relative component
contributions for selected tide gauges in 2050, 2100 and 2150 under medium and
low confidence for SSP2-4.5.

### Figure 3 — Changes in the leading driver over time

Tide-gauge locations are classified by whether the leading driver changes in
2020–2050, 2050–2100, 2100–2150, remains unchanged to 2150, or changes multiple
times under SSP3-7.0 (medium confidence).

### Figure 4 — Sensitivity to driver uncertainty

Component-high/others-low diagnostic synthetic totals are mapped for 2050,
2100 and 2150 under SSP2-4.5 (medium confidence), together with the point-wise
min–max range across those synthetic totals.

### Supplementary Figure S1

Leading-driver maps are shown for low confidence in 2050 and medium confidence
in 2100 under SSP2-4.5, with scenario-robustness stippling.

### Supplementary Figure S2

Maps identify locations where the leading driver fails the 10% practical
separation criterion under SSP2-4.5 and/or SSP5-8.5 in 2050 (medium confidence).

### Supplementary Figure S3

Maps identify locations where vertical land motion exceeds all climate-related
drivers under SSP2-4.5 (medium confidence) in 2050 and 2100.

### Supplementary Figure S4

Maps show temporal changes in the leading driver under SSP2-4.5 and SSP5-8.5
(medium confidence).

## Reproducibility and validation

- NetCDF variables are accessed using named dimensions and AR6 location IDs.
- Source missing values remain `NaN`.
- q17, q50 and q83 are extracted directly from the AR6 files.
- Quantile ordering and non-negative likely-range widths are validated during
  preprocessing.
- Tide gauges are identified by `location_id < 1,000,000,000`; regular grid
  points have IDs at or above this threshold.
- Dense map layers are rasterised inside PDF exports while text, annotations
  and map linework remain vector elements.
- Prepared per-file caches are reused only when they contain all years required
  by this fixed publication workflow.
