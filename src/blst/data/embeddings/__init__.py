"""TESSERA embedding arm — cloud-native annual embeddings for Berlin.

This package is the TESSERA ablation arm only (Feng et al. 2025,
dataset v1.1-dclimate, CC0). Inputs are Sentinel-1/Sentinel-2 only, so
there is no Landsat/thermal target leakage. Hand-built features stay the
main model; ``features/v6`` never depends on this package.

The product root is ``$BLST_DATA_ROOT/embeddings/tessera/v1.1-dclimate``
(``tessera_product_prefix()``).
"""

from blst.data.embeddings.cells import (
    aggregate_tessera_valid_to_100m,
    common_cell_set,
    intersect_eligibility,
    main_arm_cell_set,
    select_common_cell_ids,
    tessera_arm_cell_set,
)
from blst.data.embeddings.guards import (
    assert_tessera_eval_year,
    assert_tessera_not_2026,
)

# NOTE: `loader` is intentionally NOT re-exported here. It pulls in
# `blst.model.tessera_adapter` (torch) for the training-side collate path; the
# acquisition side (`tessera`, `reproject`, `product`) imports without torch.
# Import the submodule directly: `from blst.data.embeddings.loader import ...`.
from blst.data.embeddings.product import (
    product_cog_uri,
    product_completion_uri,
    product_provenance_uri,
    tessera_product_prefix,
)
from blst.data.embeddings.reproject import (
    reproject_to_canonical,
)
from blst.data.embeddings.tessera import (
    TESSERA_BBOX,
    TESSERA_DATASET_VERSION,
    TESSERA_N_CHANNELS,
    TESSERA_STORE_URI,
    TESSERA_SUPPORTED_YEARS,
    TESSERA_ZONE,
    TESSERA_ZONE_CRS,
    TesseraProvenance,
    dequantize_tessera,
    tessera_invalid_mask,
    validate_tessera_year,
)

__all__ = [
    "TESSERA_BBOX",
    "TESSERA_DATASET_VERSION",
    "TESSERA_N_CHANNELS",
    "TESSERA_STORE_URI",
    "TESSERA_SUPPORTED_YEARS",
    "TESSERA_ZONE",
    "TESSERA_ZONE_CRS",
    "TesseraProvenance",
    "aggregate_tessera_valid_to_100m",
    "assert_tessera_eval_year",
    "assert_tessera_not_2026",
    "common_cell_set",
    "main_arm_cell_set",
    "dequantize_tessera",
    "intersect_eligibility",
    "product_completion_uri",
    "product_cog_uri",
    "product_provenance_uri",
    "tessera_product_prefix",
    "reproject_to_canonical",
    "select_common_cell_ids",
    "tessera_arm_cell_set",
    "tessera_invalid_mask",
    "validate_tessera_year",
]
