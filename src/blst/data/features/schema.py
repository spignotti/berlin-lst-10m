"""Feature-schema fingerprinting — config hash for scene feature stacks.

The config hash ties every published stack to the exact set of inputs and
processing semantics: manifest identity, geometry mapping, ledger
fingerprints, the AOI mask, the channel schema, and the vegetation
carry-forward policy. Any change invalidates the published stacks via the
``config_changed`` reconcile path.
"""

from __future__ import annotations

import json
from hashlib import sha256

from blst.data.features.contracts import (
    ALBEDO_WEIGHTS,
    FEATURE_SCHEMA_VERSION_V6,
    FeatureSchema,
    feature_schema,
)


def config_hash_for_features(
    *,
    manifest_hash: str,
    geometry_mapping_hash: str,
    ard_ledger_hash: str,
    static_sources_ledger_hash: str,
    static_derived_ledger_hash: str,
    dynamic_ledger_hash: str,
    aoi_fingerprint: str,
    vegetation_carry_forward_geometry_id: str,
    lod_coverage_fingerprints: dict[str, str],
    lod_cog_fingerprints: dict[str, str],
    schema: FeatureSchema | None = None,
    era5_representation: str | None = None,
) -> str:
    """Return a stable SHA-256 fingerprint of the feature-stack config.

    Covers everything that changes the stack output: upstream ledger
    identities, the exact AOI mask, the vegetation carry-forward target,
    the LoD source-coverage evidence (raw archive manifests / provenance),
    and the full channel schema (names, formulas, weights, and ranges —
    so a formula or range edit reprocesses every scene even without a
    manual schema-version bump). The vegetation policy is encoded by its
    geometry id so changing the carry-forward vintage reprocesses every
    scene.
    """
    resolved = schema or feature_schema(FEATURE_SCHEMA_VERSION_V6)
    channels = resolved.channels
    channel_order = list(resolved.names)
    schema_version = resolved.version
    channel_schema = [
        {
            "name": ch.name,
            "description": ch.description,
            "valid_range": list(ch.valid_range) if ch.valid_range else None,
        }
        for ch in channels
    ]
    body = {
        "channel_order": channel_order,
        "schema_version": schema_version,
        "albedo_weights": list(ALBEDO_WEIGHTS),
        "channel_schema": channel_schema,
        "manifest_hash": manifest_hash,
        "geometry_mapping_hash": geometry_mapping_hash,
        "ard_ledger_hash": ard_ledger_hash,
        "static_sources_ledger_hash": static_sources_ledger_hash,
        "static_derived_ledger_hash": static_derived_ledger_hash,
        "dynamic_ledger_hash": dynamic_ledger_hash,
        "aoi_fingerprint": aoi_fingerprint,
        "vegetation_carry_forward_geometry_id": vegetation_carry_forward_geometry_id,
        "lod_coverage_fingerprints": lod_coverage_fingerprints,
        "lod_cog_fingerprints": lod_cog_fingerprints,
    }
    body["s2_boa_offset_policy"] = "per_scene_metadata_before_clip_ard_v9"
    body["lod2_coverage_policy"] = "area_exact_building_part_v2"
    body["era5_representation"] = era5_representation
    body["canopy_cover_threshold_m"] = resolved.canopy_cover_threshold_m
    payload = json.dumps(
        body,
        sort_keys=True,
    )
    return sha256(payload.encode()).hexdigest()[:16]


__all__ = ["config_hash_for_features"]
