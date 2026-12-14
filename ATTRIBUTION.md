# Attribution

For the 10 m data product and the model weights. Draft; the author confirms the final wording.
The product and the weights are licensed CC BY 4.0.

| Source | What is used | Licence | Notice / credit | Link |
|---|---|---|---|---|
| Landsat 8/9 Collection 2 Level-2 (USGS) | surface temperature, the 100 m training target and the 1 km prior | Public domain | Landsat Collection 2 Level-2 image courtesy of the U.S. Geological Survey (courtesy credit) | https://doi.org/10.5066/P9OGBGM6 |
| Sentinel-2 L2A (ESA, Copernicus) | spectral bands and indices | Free, full and open | Contains modified Copernicus Sentinel data [years]: the notice takes the years of the data used. Weights: 2017-2024 (train and validation years). 2026 product: 2026 (2025-2026 if the 2025 products are published too) | https://sentinels.copernicus.eu |
| ERA5-Land (ECMWF, C3S) | air temperature, solar radiation, wind, precipitation | CC BY 4.0 | Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. | https://doi.org/10.24381/cds.e2161bac |
| Berlin geodata: LoD2 buildings (current stock from the geoportal; the 2017, 2021 and 2022 stocks supplied on request by the Senate Department for Urban Development, Building and Housing), DGM1, vegetation height 2020, imperviousness, Stadtstruktur | building morphology, terrain, vegetation, imperviousness, sky view factor and shadows | Datenlizenz Deutschland Zero 2.0 (no attribution duty) | Courtesy line: Geoportal Berlin / FIS-Broker, Senatsverwaltung Berlin | https://fbinter.stadt-berlin.de |

ERA5-Land wording: clauses 5.1.2 and 5.1.3 of the Copernicus "Licence to use Copernicus Products"
(linked from the dataset page https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land).
The dataset page itself shows only "CC-BY licence" and the DOI. Recommended reference:
Munoz Sabater, J. (2019): ERA5-Land hourly data from 1950 to present. Copernicus Climate Change
Service (C3S) Climate Data Store (CDS). DOI 10.24381/cds.e2161bac. (Author spelling and access
date come from the ECMWF attribution guide; check against the page when citing.)

Short block for a README or a Zenodo description (2026 product; the model card uses 2017-2024):

> Landsat Collection 2 Level-2 image courtesy of the U.S. Geological Survey.
> Contains modified Copernicus Sentinel data 2026.
> Contains modified Copernicus Climate Change Service information 2026.
> Berlin geodata: Geoportal Berlin / FIS-Broker (Datenlizenz Deutschland Zero 2.0).
