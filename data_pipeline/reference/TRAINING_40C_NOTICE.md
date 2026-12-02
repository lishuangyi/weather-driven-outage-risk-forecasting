# training-40c: 40-county training inputs 2022-2024

Built with `data_pipeline/assemble_inputs.py --training` for each year Y in 2022-2024; used by `make refit`
(docs/REPRODUCTION.md). One directory per year, `training_Y/`:

| File | Content | Source and licence |
|---|---|---|
| `eaglei/eaglei_outages.parquet` | customers without power per county and 15-minute time, 40 counties, 1 January Y-1 to 31 December Y; `source_record_time = timestamp` (replay assumption) | EAGLE-I county outage records v4, Oak Ridge National Laboratory, DOI 10.6084/m9.figshare.24237376, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). © Oak Ridge National Laboratory. Changes: aggregated to county × 15-minute counts, deduplicated, restricted to 40 counties and the years above, converted to Parquet; values otherwise unchanged |
| `radar/mrms_county_series.parquet` | derived statistics of MRMS composite reflectivity per county and 10-minute frame (coverage above 35 and 50 dBZ, maximum, ring coverage), 40 counties | NOAA MRMS on AWS Open Data (s3://noaa-mrms-pds), public domain. Derived statistics, not the original grids |
| `mcc/MCC.parquet` | customers served per county, 40 counties | the 40 denominators of `configs/inference.json` (`denominators`) of this repository; the 5 scored-county values equal those in the released input directories, the 35 neighbour values are recorded constants of the original project whose derivation was not recovered |

The repository code is MIT-licensed; see `DATA_LICENSES.csv` in the repository for all data sources.
