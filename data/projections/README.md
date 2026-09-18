# IPCC AR6 regional projection data

The projection NetCDF files are not distributed with this code release.

Download `ar6-regional-confidence.zip` from the IPCC AR6 sea-level projection
dataset on Zenodo:

https://doi.org/10.5281/zenodo.6382554

Direct archive URL:

https://zenodo.org/records/6382554/files/ar6-regional-confidence.zip?download=1

Published archive MD5:

`fec362a2385079fac32fa736d4a39944`

Extract the archive anywhere below this `data/projections/` directory. The
preprocessing notebook searches recursively for
`regional/confidence_output_files`.

Alternatively, set `DOWNLOAD_PROJECTIONS_IF_MISSING = True` in
`notebooks/00_prepare_analysis_inputs.ipynb` to download and extract the archive
automatically. Automatic download is disabled by default because the archive is
large.

The workflow uses the regional `confidence_output_files` products and ignores
the auxiliary `rsl_low_confidence_glaciers` directory.
