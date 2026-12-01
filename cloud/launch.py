#!/usr/bin/env python
"""Build (and, only with ``--submit``, submit) the Vertex AI CustomJob specs of the v6 runs.

Port of the archived ``launch_vertex_modeling.py``, cut to what the archived runs need:

  matrix   v6 ablation: 9 arms x seeds 0-2 from configs/ablation/v6_matrix.yaml, label
           ``v6m-<sha7>-<arm>-seed<N>-ep40-cos``, config ``v6_<arm>_locked``
  holdout  spatial holdout v1, same arms and seeds, label ``v6sh-<sha7>-...-notest``,
           config ``v6_<arm>_spatial_holdout``
  cv       5-fold spatial cross-validation of L1 and L4, seed 0, label
           ``v6cv-<sha7>-<arm>-cv5-fold<K>-seed0-ep40-cos-notest``
  tessera  TESSERA seed arm (config ``tessera_arm``), seeds 0-2, label
           ``v6cv-<sha7>-tessera-temporal-seed<N>-ep40-cos-notest``
  tessera-spatial-holdout
           the same arm under spatial holdout v1 (config ``tessera_arm_spatial_holdout``),
           label ``v6cv-<sha7>-tessera-seed<N>-ep40-cos-notest``; both read the published
           prebuilt patch cache and upload the per-patch validation export
  rescore  validation-only re-scoring of the matrix checkpoints (``blst-evaluate rescore``)

The default is a dry run: the specs are printed as JSON and nothing else happens. ``--submit``
imports google-cloud-aiplatform (``uv sync --group cloud``) and creates the jobs. The test-2025
pass is off (``evaluate_test=false``); only ``matrix --evaluate-test`` turns it on, and every
other mode refuses it. Project, region, bucket, image and service account are parameters or
environment variables; the defaults are placeholders that ``--submit`` refuses.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from omegaconf import OmegaConf

from blst.config import launcher_overrides
from blst.util import data_root

REPO = Path(__file__).resolve().parents[1]
MATRIX_FILE = REPO / "configs" / "ablation" / "v6_matrix.yaml"

# Same worker as the archived jobs: one T4, on-demand, 100 GB pd-ssd boot disk.
MACHINE = {
    "machine_type": "n1-standard-4",
    "accelerator_type": "NVIDIA_TESLA_T4",
    "accelerator_count": 1,
}
DISK = {"boot_disk_type": "pd-ssd", "boot_disk_size_gb": 100}
TIMEOUT_SECONDS = {
    "matrix": 172800,
    "holdout": 10800,
    "cv": 10800,
    "rescore": 18000,
    "tessera": 20400,
    "tessera-spatial-holdout": 20400,
}
LABEL_PREFIX = {"matrix": "v6m", "holdout": "v6sh", "cv": "v6cv"}
CV_ARMS, CV_SEED, CV_FOLDS = ("L1", "L4"), 0, 5
# TESSERA modes: (config, label part, output directory under data/runs). The labels keep the
# archived ``v6cv`` prefix; the temporal arm is the plain ``tessera`` mode.
TESSERA_MODES = {
    "tessera": ("tessera_arm", "tessera-temporal", "tessera"),
    "tessera-spatial-holdout": (
        "tessera_arm_spatial_holdout",
        "tessera",
        "tessera-spatial-holdout",
    ),
}
TESSERA_SEEDS = (0, 1, 2)

# arm -> config stem (configs/modeling/<stem>_locked.yaml / _spatial_holdout.yaml)
CONFIG_STEM = {
    "L1": "v6_l1",
    "L2": "v6_l2",
    "L3": "v6_l3",
    "L4": "v6_l4",
    "L5": "v6_l5",
    "LOO-M": "v6_loo_morph",
    "LOO-S": "v6_loo_shadow",
    "NO-NDVI-NDWI": "v6_no_ndvi_ndwi",
    "NO-RED-NIR-IDX": "v6_no_red_nir_index",
}


def load_matrix(path: Path = MATRIX_FILE) -> dict:
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def _env_pair(name: str, value: str) -> dict:
    return {"name": name, "value": value}


def run_spec(
    mode: str,
    arm: str,
    seed: int,
    *,
    source_sha: str,
    matrix: dict,
    fold: int | None = None,
    evaluate_test: bool = False,
    image_uri: str,
    service_account: str,
    evidence_prefix: str,
) -> dict:
    """Return the CustomJob (REST/JSON form) of one training run."""
    if evaluate_test and mode != "matrix":
        raise ValueError(f"{mode} runs never score the test split")
    epochs, lr = int(matrix["max_epochs"]), str(matrix["lr_schedule"])
    stem = CONFIG_STEM[arm]
    config = f"{stem}_locked" if mode == "matrix" else f"{stem}_spatial_holdout"
    mode_dir = stem.replace("_", "-") + ("" if mode == "matrix" else "-spatial-holdout")

    label = f"{LABEL_PREFIX[mode]}-{source_sha[:7]}-{arm.lower()}"
    if mode == "cv":
        label += f"-cv5-fold{fold}"
    label += f"-seed{seed}-ep{epochs}" + ("-cos" if lr == "cosine" else "")
    if mode != "matrix":
        label += "-notest"  # as archived: every holdout/cv label carries it, matrix labels do not
    output_root = f"data/runs/{mode_dir}/{label}/seed-{seed}"
    overrides = launcher_overrides(
        seed=seed,
        max_epochs=epochs,
        output_root=output_root,
        lr_schedule=lr,
        skip_test=not evaluate_test,
        assignment=f"cv5-fold{fold}" if mode == "cv" else None,
        prebuilt_patch_cache=matrix["patch_cache"] == "prebuilt" and mode == "matrix",
    )
    if evaluate_test:  # the config default is false; the 27 archived matrix runs passed true
        overrides.append("evaluate_test=true")
    run_prefix = f"{evidence_prefix.rstrip('/')}/{label}"
    env = {
        "BLST_RUN_LABEL": label,
        "BLST_SOURCE_SHA": source_sha,
        "BLST_IMAGE_DIGEST": image_uri.split("@", 1)[1],
        "BLST_DATA_ROOT": data_root(),
        "BLST_OUTPUT_ROOT": output_root,
        "BLST_EVIDENCE_URI": f"{run_prefix}/evidence.json",
        "BLST_EPOCH_METRICS_URI": f"{run_prefix}/epoch_metrics.json",
    }
    if mode != "matrix":
        env["BLST_VALIDATION_EXPORT_URI"] = f"{run_prefix}/eval_validation_patches.parquet"
    return job_spec(label, mode, image_uri, ["train", config, *overrides], env, service_account)


def tessera_spec(
    mode: str,
    seed: int,
    *,
    source_sha: str,
    matrix: dict,
    image_uri: str,
    service_account: str,
    evidence_prefix: str,
) -> dict:
    """Return the CustomJob of one TESSERA run: validation only, prebuilt patch cache."""
    config, label_part, mode_dir = TESSERA_MODES[mode]
    epochs, lr = int(matrix["max_epochs"]), str(matrix["lr_schedule"])
    label = f"v6cv-{source_sha[:7]}-{label_part}-seed{seed}-ep{epochs}"
    label += "-cos-notest" if lr == "cosine" else "-notest"
    output_root = f"data/runs/{mode_dir}/{label}/seed-{seed}"
    overrides = launcher_overrides(
        seed=seed,
        max_epochs=epochs,
        output_root=output_root,
        lr_schedule=lr,
        skip_test=True,
        prebuilt_patch_cache=True,
    )
    run_prefix = f"{evidence_prefix.rstrip('/')}/{label}"
    env = {
        "BLST_RUN_LABEL": label,
        "BLST_SOURCE_SHA": source_sha,
        "BLST_IMAGE_DIGEST": image_uri.split("@", 1)[1],
        "BLST_DATA_ROOT": data_root(),
        "BLST_OUTPUT_ROOT": output_root,
        "BLST_EVIDENCE_URI": f"{run_prefix}/evidence.json",
        "BLST_EPOCH_METRICS_URI": f"{run_prefix}/epoch_metrics.json",
        "BLST_VALIDATION_EXPORT_URI": f"{run_prefix}/eval_validation_patches.parquet",
    }
    return job_spec(label, mode, image_uri, ["train", config, *overrides], env, service_account)


def rescore_spec(
    *, source_sha: str, image_uri: str, service_account: str, evidence_prefix: str
) -> dict:
    """Validation-only re-score of the matrix checkpoints under ``evidence_prefix``."""
    prefix = evidence_prefix.rstrip("/")
    label = f"v6rs-{source_sha[:7]}-val-rescore"
    args = [
        "rescore",
        "--output-root",
        f"data/runs/val-rescore/{label}",
        "--checkpoint-root",
        prefix,
        "--export-root",
        f"{prefix}/{label}",
        "--source-sha",
        source_sha,
        "--image-digest",
        image_uri.split("@", 1)[1],
        "--device",
        "cuda",
    ]
    return job_spec(
        label, "rescore", image_uri, args, {"BLST_DATA_ROOT": data_root()}, service_account
    )


def job_spec(label, mode, image_uri, args, env, service_account) -> dict:
    return {
        "display_name": label,
        "labels": {"purpose": "rescore" if mode == "rescore" else "full"},
        "job_spec": {
            "worker_pool_specs": [
                {
                    "replica_count": 1,
                    "machine_spec": dict(MACHINE),
                    "disk_spec": dict(DISK),
                    "container_spec": {
                        "image_uri": image_uri,
                        "args": args,
                        "env": [_env_pair(k, v) for k, v in env.items()],
                    },
                }
            ],
            "service_account": service_account,
            "scheduling": {"timeout": f"{TIMEOUT_SECONDS[mode]}s", "disable_retries": True},
        },
    }


def plan(args: argparse.Namespace, matrix: dict) -> list[dict]:
    common = dict(
        source_sha=args.source_sha,
        image_uri=args.image_uri,
        service_account=args.service_account,
        evidence_prefix=args.evidence_prefix or f"{data_root()}/vertex-runs",
    )
    if args.mode == "rescore":
        return [rescore_spec(**common)]
    if args.mode in TESSERA_MODES:
        seeds = [s for s in TESSERA_SEEDS if args.seed is None or s == args.seed]
        if args.arm or args.fold is not None or not seeds:
            raise SystemExit("ERROR: the selection matches no run (--arm and --fold do not apply)")
        return [tessera_spec(args.mode, seed, matrix=matrix, **common) for seed in seeds]
    specs = []
    for arm, entry in matrix["arms"].items():
        if args.arm and arm != args.arm:
            continue
        if args.mode == "cv":
            if arm not in CV_ARMS:
                continue
            seeds, folds = [CV_SEED], range(CV_FOLDS) if args.fold is None else [args.fold]
        else:
            seeds, folds = entry["seeds"], [None]
        for seed in seeds:
            if args.seed is not None and seed != args.seed:
                continue
            for fold in folds:
                specs.append(
                    run_spec(
                        args.mode,
                        arm,
                        seed,
                        matrix=matrix,
                        fold=fold,
                        evaluate_test=args.evaluate_test,
                        **common,
                    )
                )
    if not specs:
        raise SystemExit("ERROR: the selection matches no run")
    return specs


def submit(specs: list[dict], project: str, region: str) -> None:
    """Create the jobs (lazy import: google-cloud-aiplatform, group ``cloud``)."""
    from google.cloud import aiplatform_v1, storage

    client = aiplatform_v1.JobServiceClient(
        client_options={"api_endpoint": f"{region}-aiplatform.googleapis.com"}
    )
    for spec in specs:
        env = {
            e["name"]: e["value"]
            for e in spec["job_spec"]["worker_pool_specs"][0]["container_spec"]["env"]
        }
        uri = env.get("BLST_EVIDENCE_URI")
        if uri:  # a label is never reused: the create-only upload would fail after the run
            bucket, _, name = uri.removeprefix("gs://").partition("/")
            if storage.Client().bucket(bucket).blob(name).exists():
                raise SystemExit(f"ERROR: evidence already exists at {uri}")
        job = aiplatform_v1.CustomJob.from_json(json.dumps(spec))
        created = client.create_custom_job(
            parent=f"projects/{project}/locations/{region}", custom_job=job, retry=None, timeout=60
        )
        print(f"submitted {spec['display_name']}: {created.name}")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("mode", choices=("matrix", "holdout", "cv", "rescore", *TESSERA_MODES))
    p.add_argument("--source-sha", required=True, help="40-hex commit the image was built from")
    p.add_argument("--arm", help="one arm, e.g. L4 (default: all)")
    p.add_argument("--seed", type=int, help="one seed (default: all of the matrix)")
    p.add_argument("--fold", type=int, choices=range(CV_FOLDS), help="cv: one fold (default: all)")
    p.add_argument(
        "--evaluate-test",
        action="store_true",
        help="matrix only: also score the sealed test split (off by default)",
    )
    p.add_argument(
        "--image-uri",
        default=os.environ.get(
            "BLST_IMAGE_URI",
            "YOUR-REGION-docker.pkg.dev/YOUR-PROJECT/YOUR-REPO/blst@sha256:" + "0" * 64,
        ),
    )
    p.add_argument(
        "--service-account",
        default=os.environ.get(
            "BLST_SERVICE_ACCOUNT", "YOUR-SA@YOUR-PROJECT.iam.gserviceaccount.com"
        ),
    )
    p.add_argument("--project", default=os.environ.get("BLST_GCP_PROJECT", "YOUR-PROJECT"))
    p.add_argument("--region", default=os.environ.get("BLST_GCP_REGION", "YOUR-REGION"))
    p.add_argument(
        "--evidence-prefix",
        default=os.environ.get("BLST_EVIDENCE_PREFIX"),
        help="gs:// prefix for run outputs (default: $BLST_DATA_ROOT/vertex-runs)",
    )
    p.add_argument(
        "--submit", action="store_true", help="really create the jobs (default: dry run)"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_sha):
        raise SystemExit("ERROR: --source-sha must be the full 40-hex commit")
    if not re.search(r"@sha256:[0-9a-f]{64}$", args.image_uri):
        raise SystemExit("ERROR: --image-uri must be pinned by digest (...@sha256:<64 hex>)")
    if args.evaluate_test and args.mode != "matrix":
        raise SystemExit(f"ERROR: {args.mode} runs never score the test split")
    specs = plan(args, load_matrix())
    if not args.submit:
        print(json.dumps(specs, indent=2))
        return 0
    if "YOUR-" in json.dumps(specs) + args.project + args.region:
        raise SystemExit("ERROR: placeholders left; set project, region, image, account, bucket")
    submit(specs, args.project, args.region)
    return 0


if __name__ == "__main__":
    sys.exit(main())
