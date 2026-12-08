# Changelog

All notable changes to MultiFlow will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project intends to follow [Semantic Versioning](https://semver.org/)
after its first public release.

## [0.3.0]

In the perturbation workflow the autoencoder is trained per fold and the
correction after sampling is the residual correction of the Methods. Folds and
predictions written by 0.2.0 must be rebuilt.

### Changed

- One autoencoder per fold: `train_autoencoder(..., held_out_cell_type=...)`
  leaves the perturbed cells of the held-out cell type out (also
  `multiflow paper train-autoencoder --held-out-cell-type`). Its control cells
  and all cells of the other cell types are used. The autoencoder records the
  cell type it was trained for, and `prepare_perturbation_fold` accepts only
  the autoencoder of its own fold.
- `prepare_perturbation_fold` takes the raw profiles and the autoencoder of the
  fold and encodes the cells itself. As before, the perturbed cells of the
  held-out cell type are removed, its control cells stay, and the context of a
  cell type is the mean latent state of its training cells. The latent scale
  constants come from the fold's cells.
- The correction after sampling is the training-context residual correction of
  the Methods. For every training cell type with at least `min_cells` cells
  under the perturbation, the flow generates as many cells as were observed and
  the difference between the observed and the generated mean latent state is
  taken; the unweighted mean over the training cell types is added to every
  predicted cell of the held-out cell type. It replaces the mean shift
  (held-out control mean plus the training effect). `debias_perturbation`
  needs the run (`run=`, `--run`); `alpha` is gone; `residual_max_cells`
  (`--max-cells`) caps the generated cells per training cell type.
- `exclude_from_bias` (`--exclude-from-bias`) names cell types that stay in
  training but are not used for the correction. The tutorial passes the
  unannotated cells (cell type `nan`), as the reference runner does.
- The perturbation tutorial trains one autoencoder per held-out cell type and
  the flow for 1,600 epochs, as in the Methods.

## [0.2.0]

First release on PyPI. The package is now self-contained: `pip install
multiflow-omics` is all that is needed for both workflows of the paper.

### Added

- `multiflow.autoencoder`: the paired RNA/ATAC autoencoder in plain
  PyTorch, a port of the scDiffusion-X multimodal autoencoder. Parameter names
  are unchanged, so checkpoints written by scDiffusion-X load without
  conversion.
- A Python API with one function per step, exported from the package:
  `split_h5mu`, `train_autoencoder`, `train_rna_vae`, `encode`, `train`,
  `generate`, `decode`, `prepare_perturbation_fold`, `debias_perturbation` and
  `predict_perturbations`. Each function writes files and returns the path.
- `predict_perturbations`: sampling, training-only mean shift and decoding of
  several perturbations of a held-out cell type in one call.
- `generate` accepts a mapping from cell type to number of cells.
- `multiflow.metrics`: the metrics of the paper for cell-state generation
  (`evaluate_generation`) and perturbation prediction
  (`evaluate_perturbation`), without Scanpy or scikit-learn.
- `simulate_h5mu` (a small simulated perturbation dataset) and `read_obs`.
- Two tutorial notebooks in `tutorials/` that reproduce the generation and the
  perturbation benchmark from the raw data.
- `tutorials/run_on_slurm.sh`: sets up an environment, links or downloads the
  data and submits both notebooks as Slurm jobs with one command; `check`
  reports the library versions and the layout of the data files and runs the
  notebooks in quick mode without a GPU.
- Commands `multiflow paper train-autoencoder`, `multiflow paper train-rna-vae`
  and `multiflow data split`.

### Changed

- The Python package is imported as `multiflow` (it was `multiflow_omics`):
  `import multiflow as mf`. The distribution keeps the name `multiflow-omics`,
  because the name `multiflow` on PyPI belongs to an unrelated project.
- scDiffusion-X, scvi-tools, PyTorch Lightning, Hydra, PyYAML and Scanpy are no
  longer needed. The extras `paper` and `analysis` are gone; `notebooks`
  (figures in the tutorials) and `ilisi` (scIB iLISI) are new.
- `multiflow paper encode` and `multiflow paper decode` take `--autoencoder`
  and `--rna-vae`. `--scdiffusion-x-root` and `--encoder-config` were removed;
  `--multimodal-ae-checkpoint` and `--rna-vae-checkpoint` remain as aliases.
- The encoder metadata in H5MU files records `autoencoder_sha256` instead of
  `multimodal_ae_sha256`.
- The canonical source is one full-rank joint Gaussian random variable in the
  concatenated RNA-ATAC latent space. Training and default sampling draw this
  source once and split it into modality coordinate blocks; the old two-call
  draw order remains available as `rng_mode="legacy_interleaved"`.
- Perturbation RNA is decoded as counts drawn from the negative binomial of
  the autoencoder (`MultimodalAutoencoder.sample_rna`), as in the code behind
  the paper, and no longer as expected counts. Predicted cells then carry the
  count noise of observed cells, which the metrics need because both are
  normalised and compared: with expected counts the top-100 PCC-delta, delta
  MSE and MMD of the perturbation tutorial were far from the values of the
  paper. `uns["matrix_scale"]` of perturbation RNA is now `raw_count_sample`.

### Removed

- The scripts in `workflows/`; their steps are functions of the package now.

### Fixed

- `prepare_perturbation_fold` and `split_h5mu` keep the global `uns` of the
  input. With mudata older than 0.3 a cell subset lost it, and
  `predict_perturbations` stopped with "reference H5MU has no
  multiflow_encoder metadata".

## [0.1.0]

Initial public version on GitHub (not released on PyPI).

### Added

- Source-layout Python package for paired latent flow matching.
- Cell-state, perturbation-conditioned, and concatenation-ablation models.
- Feature-wise latent standardization, ODE sampling, checkpoint utilities, and
  a command-line interface.
- Unit tests and release checks for Python 3.10 through 3.12.
- Paired H5MU training and generated-output contracts with string cell-type
  labels retained in portable checkpoints.
- Version-pinned, checksum-verified download command for the scDiffusion-X
  OpenProblem dataset.
- Version-pinned, checksum-verified download command for the processed
  GSE274113 perturbation dataset on Zenodo.
- A concise H5MU-first tutorial and an implementation audit linking the public
  models to the executed research references.
- End-to-end paper workflows for training the generation RNA VAE and
  multimodal AE, encoding raw paired profiles, and decoding generated states.
- Leave-one-cell-type-out perturbation preparation and the executed
  training-only post-sampling latent mean-shift correction.
- Public perturbation tutorial commands using the published GSE274113 H5MU.

### Changed

- The concise user-facing command is now `multiflow`; the historical
  `multiflow-omics` command remains as a compatibility alias.
- `multiflow paper decode` now computes perturbation library-size statistics
  from sparse RNA row sums and avoids densifying the complete reference H5MU.
- The main CLI no longer uses anonymous NPZ files for training or generation.
- Default midpoint-solver steps now match the research protocols: 100 for
  cell-state generation and 50 for perturbation prediction.
