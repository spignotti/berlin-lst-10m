# Checklist: publication

The one list for the release. Commands come from the Hugging Face, Zenodo and GitHub docs read for
the first draft. Run the sections in order. Nothing here has been sent, pushed or uploaded.

## 0. Decisions before anything (author)

Each with the working recommendation.

1. Supervisor: may code, weights and data be public before grading, and how are digital products
   referenced in the thesis (repo link, Zenodo DOI)? The question is already in the thesis
   formalities list. Recommendation: ask together with the rough draft on 2026-12-04; nothing
   goes public before the answer.
2. Licences: code MIT; weights and data CC BY 4.0 (set in `LICENSE`, README, cards and
   `.zenodo.json`). All inputs allow it; the Hub `license` field is `cc-by-4.0`.
3. Repository name: `berlin-lst-10m` (private on GitHub until release). Package stays `blst`.
4. What goes into the repo besides the final process:
   - Random Forest baseline: in. Ported with the naive baseline as
     `blst-baseline` (`src/blst/model/random_forest.py`, `baseline.py`, `src/blst/baselines.py`);
     test 2025 only with `evaluate_test=true`, as for `blst-train`. Run facts in
     `provenance/baselines.json`.
   - Thesis analyses: in. Urban-structure layer and class review as `blst-stadtstruktur`
     (`src/blst/data/stadtstruktur/`); per-cell validation export and spatial error analysis
     as `blst-evaluate cells` and `blst-evaluate spatial-error`; emissivity diagnostic as
     `blst-emissivity` (`src/blst/data/emissivity/`). None computes a metric on the 2025
     test year.
   - TESSERA arm: in, as a comparison arm, not a product candidate (`src/blst/data/embeddings/`,
     `src/blst/model/tessera_adapter.py`, configs `tessera_arm` and `tessera_arm_spatial_holdout`,
     launcher modes `tessera` and `tessera-spatial-holdout`). Validation 2024 only; the guard
     refuses `evaluate_test=true`. The acquisition script is ported as `src/blst/data/embeddings/tessera.py`. Runs are in
     `provenance/runs.csv`.
   - EDA: in. Ported as `blst-eda` (`src/blst/data/eda/`). The 2025 test split is closed by
     default and opens only with `--evaluate-test`; the archived EDA v3 tables include the test
     year, so reproducing them in full needs the opt-in. Run facts in
     `provenance/data_steps.csv` row 9.
5. Analysis scripts that read test 2025 (all frozen copies under `provenance/vertex-runs/scripts/`):
   kept and marked with one header line ("reads the 2025 test year; reported once, never used
   for a decision"). The guarded code in `src/` and `cloud/` stays as it is.
   - Marked: `analysis/anomalies/check_anomalies.py`, `level_ci.py`;
     `analysis/product/agreement_2025.py`, `agreement_on_test_patches.py`, `few_cells_2025.py`;
     `analysis/kontext-stadtstruktur/scripts/` `analyze.py`, `common.py`, `forward_matrix.py`,
     `render.py`; `analysis/produkt-stadtstruktur/part_b_main.py`, `part_b3.py`,
     `write_docs.py`; `inference/run-final.sh`.
   - `analysis/val2024/eval-val2024.sh` reads only validation exports from a folder named
     `test2025/`; its header line says that.
   - Not marked: `agreement_2026.py` and `forward_holdout.py` define the test-cache path but
     read only 2026 or validation data.
   - `provenance/resolved_configs.json`: the README notes that the 27 matrix runs ran with
     `evaluate_test=true` and that those values stayed sealed. `SHA256SUMS` keeps the
     hashes of the originals.
6. Which product files go on Zenodo. Recommendation: L4 2026 only (scenes and overpasses, about
   457 MB). Open: L1 2026, the 23 difference maps, and the 2025 products (test year, about 441 MB).

## 1. Gaps in the drafts

`rg -n "to confirm|<[A-Z][A-Z ]+>" CITATION.cff LICENSE publish` lists them. Left open on purpose:

- ORCID (`CITATION.cff`, `.zenodo.json`): exists only after the Zenodo/ORCID step.
- GitHub repository name, Hugging Face user and repo names, Zenodo DOI, release date.
- Which LoD2 building vintage the 2026 products use (carry-forward mapping read in
  `src/blst/data/dynamic/geometry.py`; vintages in `configs/lod_vintages/v6.yaml`; the mapping
  file is in the data root, not in the repo; 2024 is inferred for 2026).
- `scaler.json` size and the archived SSIM data-range file: neither is on the local disk, both
  are in the bucket. The committed `configs/modeling/ssim_data_range/v1.yaml` does not match the
  recorded hash, so the upload takes the archived file.
- The test 2025 numbers in the model card come from the thesis results notes; check them against
  the final thesis text.
- Berlin geodata link in `ATTRIBUTION.md`: FIS-Broker link only; check the current Geoportal URL.
- The model card's load snippet has not been run (see the note in the card).

## 2. Before the bucket is emptied

The thesis results notes say nothing in the bucket is deleted before submission (2026-12-22);
the old GCP credit expires 2026-12-25. So the bucket is emptied between those dates.

1. Everything the release needs is local in the author's data folder (`daten/` in the private
   text repo, git-ignored): `final/checkpoints/v6m-070b33c-l4-seed2-ep40-cos/best.ckpt`,
   `final/ssim_data_range_v1.yaml` and `bucket/training/v3/scaler.json`. Check each against
   `provenance/final_model.json` (`shasum -a 256 <file>`).

## 3. Clean history (proposal, not run)

Commits `ff093be` and `8afe2d1`'s parent name the real bucket and GCP project; `8afe2d1` replaced
them by placeholders. The current tree is clean. Commit author is the GitHub noreply address. The private
history stays on `main`; the public one is a new branch with one commit.

```sh
git status -sb                                  # must be clean
git switch --orphan release                     # keeps the files, no history
git add -A
git commit -m "feat: initial public release"
git log --oneline release                       # exactly one commit
# names to search for: one pattern per line in the untracked, git-ignored file .release-patterns
# (bucket names without gs://, and the GCP project id). Build it once without printing it:
#   { git show 8afe2d1 | rg '^-[^-]' | rg -o 'gs://[^/" ]+'; \
#     git show 8afe2d1 | rg '^-[^-]' | rg -o -r '$1' '(?:--project[= ]|project[_-]?id[=: "]+)([A-Za-z0-9-]{6,})'; \
#   } | sed 's#^gs://##' | sort -u > .release-patterns
git log -p release | rg -c -f .release-patterns   # must print nothing
git log -p release | rg -c 'gs://'                # review each hit: only placeholders allowed
git switch main
```

The first push then sends `release` as the public `main` (section 4).

## 4. GitHub (code)

1. Create an empty repository on github.com (no README, no licence, so the first push is clean).
2. `git remote add origin https://github.com/spignotti/<REPO>.git && git push -u origin release:main`
3. Check that GitHub shows the "Cite this repository" button (needs `CITATION.cff` on the
   default branch).

## 5. Hugging Face (model, optional dataset mirror)

1. Create an account at https://huggingface.co/join.
2. Settings > Access Tokens > Create new token > Fine-grained, with write access to the repos.
   Store it in Infisical, not in a file.
3. `hf auth login` (paste the token; the old name `huggingface-cli login` is the same step).
4. `hf repo create <HF USER>/<MODEL REPO> --type model`
5. Put `best.ckpt` (from `daten/final/checkpoints/v6m-070b33c-l4-seed2-ep40-cos/`),
   `scaler.json` and the SSIM range file into one folder with `publish/huggingface-model/README.md`
   as `README.md`. Verify with `shasum -a 256` against the card.
6. `hf upload <HF USER>/<MODEL REPO> <folder> .`
7. Further models (the task names "all models"): the local copy holds four more checkpoints
   (L1 seed 0, L5 loss-term seeds 0 to 2); the other matrix checkpoints are in the bucket.
   Decide which go up before the bucket is emptied.
8. Dataset mirror (optional): `hf repo create <HF USER>/<DATASET REPO> --type dataset`, then
   `hf upload <HF USER>/<DATASET REPO> <folder> . --repo-type dataset` with
   `publish/huggingface-dataset/README.md` as `README.md`.
9. Open the pages and check that the licence and tags show.

## 6. Zenodo (data product, DOI)

1. Sign up at https://zenodo.org and log in with ORCID (Log in > ORCID) so the ORCID is linked.
2. Upload > New upload. Upload type Dataset. Click "Reserve DOI" and copy the DOI.
3. Put the reserved DOI and the ORCID into the dataset card, the model card, `CITATION.cff`
   (`doi:`) and `.zenodo.json`.
4. Fill the form from `publish/zenodo/.zenodo.json` (title, description, creators, licence
   Creative Commons Attribution 4.0, keywords, related identifiers). The file itself is only
   read by Zenodo's GitHub integration from the repository root; for a manual upload it is
   a copy template.
5. Upload the GeoTIFFs and JSON files (about 457 MB for L4 2026; check Zenodo's current limits).
6. Check the preview, then Publish. A published version cannot be deleted, only superseded.
7. Update the GitHub README and cards with the final DOI and push.
