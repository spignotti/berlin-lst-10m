# Checklist: steps only the author can do

Commands come from the Hugging Face, Zenodo and GitHub docs read for this draft. Run them in order.

## 0. Before anything

1. Ask the supervisor whether publishing before grading is allowed.
2. Choose the final licences (working choice: data and weights CC BY 4.0, code MIT). The Hub
   `license` field takes an identifier such as `cc-by-4.0`.
3. Fill the placeholders: `<AUTHOR NAME>` in `LICENSE`; names, ORCID, affiliation, URLs in
   `CITATION.cff`, `publish/zenodo/.zenodo.json` and both cards. Search with
   `rg -n "<[A-Z ]+>" CITATION.cff LICENSE publish`.
4. Insert the test 2025 results into the model card.
5. Resolve every "to confirm" in the two cards (`rg -n "to confirm" publish`), and the
   Berlin geoportal link in `ATTRIBUTION.md`.
6. Decide which product files go on Zenodo (L4 only, or L1 and difference maps too).
7. README still says "License: Not yet chosen": change it (an existing file, so not done here).

## 1. GitHub (code)

1. Squash history first. An early commit holds bucket names, so do not push the current history:
   `git checkout --orphan clean && git add -A && git commit -m "Initial release" && git branch -M main`
   (check `git log` shows one commit; also run `rg -n "gs://" .` and remove real bucket names).
2. Create an empty repository on github.com, then
   `git remote add origin https://github.com/<USER>/<REPO>.git && git push -u origin main`.
3. Check that GitHub shows the "Cite this repository" button (needs `CITATION.cff` on the default branch).

## 2. Hugging Face (model, optional dataset mirror)

1. Create an account at https://huggingface.co/join.
2. Settings > Access Tokens > Create new token > Fine-grained, with write access to the repos.
   Copy it once.
3. `hf auth login` (paste the token; the old name `huggingface-cli login` is the same step).
4. `hf repo create <USER>/<MODEL REPO> --type model`
5. Put `best.ckpt`, `scaler.json` and the SSIM range file into one folder with
   `publish/huggingface-model/README.md` as `README.md`. Verify with
   `shasum -a 256 best.ckpt scaler.json` against the card.
6. `hf upload <USER>/<MODEL REPO> <folder> .`
7. For the dataset mirror: `hf repo create <USER>/<DATASET REPO> --type dataset`, then
   `hf upload <USER>/<DATASET REPO> <folder> . --repo-type dataset` with
   `publish/huggingface-dataset/README.md` as `README.md`.
8. Open the pages and check that the licence and tags show.

## 3. Zenodo (data product, DOI)

1. Sign up at https://zenodo.org, log in with ORCID (Log in > ORCID) so the ORCID is linked.
2. Upload > New upload. Upload type Dataset. Click "Reserve DOI" and copy the DOI.
3. Put the reserved DOI into the dataset card, the model card and `CITATION.cff` (`doi:`).
4. Fill the form from `publish/zenodo/.zenodo.json` (title, description, creators, licence
   Creative Commons Attribution 4.0, keywords, related identifiers). The file itself is only
   read by Zenodo's GitHub integration from the repository root; for a manual upload it is
   a copy template.
5. Upload the GeoTIFFs and JSON files (size per file and total: check Zenodo's current limits).
6. Check the preview, then Publish. A published version cannot be deleted, only superseded.
7. Update the GitHub README and cards with the final DOI and push.
