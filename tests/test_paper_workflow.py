from __future__ import annotations

import json

import anndata as ad
import mudata as mu
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import sparse

import multiflow.paper as paper
from multiflow import cli
from multiflow.autoencoder import encode_latents, latent_scale, load_autoencoder
from multiflow.h5mu import prepare_h5mu_for_write
from multiflow.paper import (
    _log_library_stats_by_class,
    _training_residuals,
    prepare_perturbation_fold,
    train_autoencoder_h5mu,
)
from multiflow.paper_encoders import RNAExpressionVAE


def test_cli_routes_perturbation_debias_to_paper_workflow(
    monkeypatch, tmp_path, capsys
) -> None:
    captured: dict[str, object] = {}

    def fake_debias(**kwargs):
        captured.update(kwargs)
        return tmp_path / "corrected.h5mu"

    monkeypatch.setattr(cli, "debias_perturbation_h5mu", fake_debias)
    cli.main(
        [
            "paper",
            "debias-perturbation",
            "--input",
            "generated.h5mu",
            "--run",
            "runs/fold",
            "--training-fold",
            "fold.h5mu",
            "--output",
            "corrected.h5mu",
            "--perturbation",
            "p1",
            "--min-cells",
            "2",
            "--max-cells",
            "50",
            "--exclude-from-bias",
            "nan",
        ]
    )
    assert captured["run"] == "runs/fold"
    assert captured["perturbation"] == "p1"
    assert captured["min_cells"] == 2
    assert captured["max_cells"] == 50
    assert captured["exclude_from_bias"] == ["nan"]
    assert "saved debiased perturbation latents" in capsys.readouterr().out


def test_cli_routes_decode_to_paper_workflow(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, object] = {}

    def fake_decode(**kwargs):
        captured.update(kwargs)
        return tmp_path / "profiles.h5mu"

    monkeypatch.setattr(cli, "decode_paper_h5mu", fake_decode)
    cli.main(
        [
            "paper",
            "decode",
            "--task",
            "generation",
            "--input",
            "generated.h5mu",
            "--reference",
            "encoded.h5mu",
            "--output",
            "profiles.h5mu",
            "--autoencoder",
            "autoencoder.pt",
            "--rna-vae",
            "rna.pt",
        ]
    )
    assert captured["task"] == "generation"
    assert captured["autoencoder_checkpoint"] == "autoencoder.pt"
    assert captured["rna_vae_checkpoint"] == "rna.pt"
    assert captured["generated_path"] == "generated.h5mu"
    assert captured["reference_path"] == "encoded.h5mu"
    assert "saved decoded RNA/ATAC profiles" in capsys.readouterr().out


def test_sparse_library_statistics_use_sample_standard_deviation() -> None:
    obs = pd.DataFrame(
        {"cell_type": ["B", "B", "T", "T"]},
        index=pd.Index(np.asarray(["a", "b", "c", "d"], dtype=object)),
    )
    rna = ad.AnnData(
        sparse.csr_matrix(
            np.asarray(
                [[1, 1, 0], [2, 2, 0], [1, 2, 5], [2, 4, 10]],
                dtype=np.float32,
            )
        ),
        obs=obs,
    )
    mean, sd = _log_library_stats_by_class(
        rna,
        condition_key="cell_type",
        classes=["B", "T"],
    )
    expected = [np.log([2.0, 4.0]), np.log([8.0, 16.0])]
    assert np.allclose(mean, [values.mean() for values in expected])
    assert np.allclose(sd, [values.std(ddof=1) for values in expected])


def test_rna_vae_matches_paper_dimensions_and_unit_latent() -> None:
    model = RNAExpressionVAE(n_genes=7, latent_dim=128).eval()
    x = torch.rand(4, 7)
    with torch.no_grad():
        latent = model(x, return_latent=True)
        decoded = model(latent, return_decoded=True)
    assert latent.shape == (4, 128)
    assert decoded.shape == (4, 7)
    assert torch.allclose(torch.linalg.vector_norm(latent, dim=1), torch.ones(4))
    assert torch.all(decoded >= 0)


def _raw_fold_data(tmp_path):
    """Two cell types with controls and two perturbations; raw counts and binary ATAC."""
    rng = np.random.default_rng(0)
    cell_type = ["A"] * 12 + ["B"] * 12
    perturbation = (["control"] * 4 + ["p1"] * 4 + ["p2"] * 4) * 2
    names = pd.Index(np.asarray([f"cell{i:02d}" for i in range(24)], dtype=object))
    obs = pd.DataFrame({"cell_type": cell_type, "perturbation": perturbation}, index=names)
    rna = ad.AnnData(
        rng.poisson(3.0, size=(24, 6)).astype(np.float32) + 1, obs=obs.copy()
    )
    atac = ad.AnnData(rng.integers(0, 2, size=(24, 5)).astype(np.float32), obs=obs.copy())
    rna.var_names = [f"g{i}" for i in range(6)]
    atac.var_names = [f"p{i}" for i in range(5)]
    path = tmp_path / "raw.h5mu"
    prepare_h5mu_for_write(mu.MuData({"rna": rna, "atac": atac})).write_h5mu(path)
    return path


def test_prepare_perturbation_fold_leaves_out_held_out_perturbed_cells(tmp_path) -> None:
    raw = _raw_fold_data(tmp_path)
    autoencoder = train_autoencoder_h5mu(
        input_path=raw,
        output_dir=tmp_path / "ae",
        epochs=1,
        batch_size=8,
        rna_dims=(8, 4),
        atac_dims=(8, 4),
        held_out_cell_type="A",
        device="cpu",
        verbose=False,
    )
    training = json.loads((tmp_path / "ae" / "autoencoder_training.json").read_text())
    # the perturbed cells of A are not seen by the autoencoder
    assert training["n_cells"] == 16 and training["n_held_out_perturbed_left_out"] == 8

    output = prepare_perturbation_fold(
        input_path=raw,
        output_path=tmp_path / "fold.h5mu",
        held_out_cell_type="A",
        autoencoder_checkpoint=autoencoder,
    )
    fold = mu.read_h5mu(output)
    # the perturbed cells of A are left out; its control cells stay
    kept = np.r_[0:4, 12:24]
    assert list(fold["rna"].obs_names) == [f"cell{i:02d}" for i in kept]
    assert list(map(str, fold.uns["multiflow_context_classes"])) == ["A", "B"]

    # context = mean latent state of the training cells of each cell type
    source = mu.read_h5mu(raw)
    model = load_autoencoder(autoencoder)
    z_rna, z_atac = encode_latents(model, source["rna"].X[kept], source["atac"].X[kept])
    rna_scale, atac_scale = latent_scale(z_rna), latent_scale(z_atac)
    joint = np.concatenate((z_rna / rna_scale, z_atac / atac_scale), axis=1)
    expected = np.stack([joint[:4].mean(0), joint[4:].mean(0)])
    assert np.allclose(fold.uns["multiflow_context_matrix"], expected, atol=1e-5)
    assert np.allclose(fold["rna"].obsm["X_multiflow"], z_rna / rna_scale, atol=1e-5)

    metadata = json.loads(fold.uns["multiflow_fold"])
    assert metadata["n_train"] == 16 and metadata["n_held_out_perturbed"] == 8

    # an autoencoder that has seen the held-out perturbed cells is refused
    shared = train_autoencoder_h5mu(
        input_path=raw,
        output_dir=tmp_path / "shared_ae",
        epochs=1,
        batch_size=8,
        rna_dims=(8, 4),
        atac_dims=(8, 4),
        device="cpu",
        verbose=False,
    )
    with pytest.raises(ValueError, match="trained for held-out cell type None"):
        prepare_perturbation_fold(
            input_path=raw,
            output_path=tmp_path / "bad.h5mu",
            held_out_cell_type="A",
            autoencoder_checkpoint=shared,
        )


def test_training_residuals_average_observed_minus_generated(monkeypatch) -> None:
    names = pd.Index(np.asarray([f"c{i}" for i in range(9)], dtype=object))
    obs = pd.DataFrame(
        {
            "cell_type": ["B"] * 4 + ["C"] * 4 + ["D"],
            "perturbation": ["p1", "p1", "control", "p2", "p1", "p1", "p1", "control", "p1"],
        },
        index=names,
    )
    rna = ad.AnnData(np.zeros((9, 1), dtype=np.float32), obs=obs.copy())
    atac = ad.AnnData(np.zeros((9, 1), dtype=np.float32), obs=obs.copy())
    rna.obsm["X_multiflow"] = np.asarray([[1], [3], [0], [0], [4], [5], [6], [0], [99]], "f4")
    atac.obsm["X_multiflow"] = np.asarray([[2], [2], [0], [0], [1], [1], [1], [0], [99]], "f4")
    fold = mu.MuData({"rna": rna, "atac": atac})
    calls = []

    def fake_sample(flow, n, *, label, perturbation, **kwargs):
        calls.append((label, perturbation, n))
        value = {1: 1.0, 2: 3.0}[label]  # B -> 1, C -> 3
        return torch.full((n, 1), value), torch.full((n, 1), -value)

    monkeypatch.setattr(paper, "sample_paired_latents", fake_sample)
    bias, records = _training_residuals(
        None,
        None,
        fold,
        perturbation="p1",
        held_out_cell_type="A",
        label_classes=["A", "B", "C", "D"],
        perturbation_classes=["control", "p1", "p2"],
        condition_key="cell_type",
        perturbation_key="perturbation",
        min_cells=2,
        max_cells=None,
        steps=2,
        batch_size=8,
        seed=0,
        device="cpu",
    )
    # B: mean(1, 3) - 1 = 1; C: mean(4, 5, 6) - 3 = 2; D has one cell and is skipped.
    assert np.allclose(bias["rna"], [1.5])
    # B: 2 - (-1) = 3; C: 1 - (-3) = 4.
    assert np.allclose(bias["atac"], [3.5])
    assert [record["cell_type"] for record in records] == ["B", "C"]
    assert calls == [(1, 1, 2), (2, 1, 3)]  # as many cells as observed

    calls.clear()
    _training_residuals(
        None,
        None,
        fold,
        perturbation="p1",
        held_out_cell_type="A",
        label_classes=["A", "B", "C", "D"],
        perturbation_classes=["control", "p1", "p2"],
        condition_key="cell_type",
        perturbation_key="perturbation",
        min_cells=2,
        max_cells=2,
        steps=2,
        batch_size=8,
        seed=0,
        device="cpu",
    )
    assert [n for _, _, n in calls] == [2, 2]

    # the held-out cell type never enters the bias
    bias, records = _training_residuals(
        None,
        None,
        fold,
        perturbation="p1",
        held_out_cell_type="B",
        label_classes=["A", "B", "C", "D"],
        perturbation_classes=["control", "p1", "p2"],
        condition_key="cell_type",
        perturbation_key="perturbation",
        min_cells=2,
        max_cells=None,
        steps=2,
        batch_size=8,
        seed=0,
        device="cpu",
    )
    assert [record["cell_type"] for record in records] == ["C"]
    assert np.allclose(bias["rna"], [2.0]) and np.allclose(bias["atac"], [4.0])

    # an excluded cell type (e.g. unannotated cells) does not enter the bias either
    bias, records = _training_residuals(
        None,
        None,
        fold,
        perturbation="p1",
        held_out_cell_type="A",
        label_classes=["A", "B", "C", "D"],
        perturbation_classes=["control", "p1", "p2"],
        condition_key="cell_type",
        perturbation_key="perturbation",
        min_cells=2,
        max_cells=None,
        exclude=["C"],
        steps=2,
        batch_size=8,
        seed=0,
        device="cpu",
    )
    assert [record["cell_type"] for record in records] == ["B"]
    assert np.allclose(bias["rna"], [1.0]) and np.allclose(bias["atac"], [3.0])
    with pytest.raises(ValueError, match="cannot be estimated"):
        _training_residuals(
            None,
            None,
            fold,
            perturbation="p2",
            held_out_cell_type="A",
            label_classes=["A", "B", "C", "D"],
            perturbation_classes=["control", "p1", "p2"],
            condition_key="cell_type",
            perturbation_key="perturbation",
            min_cells=2,
            max_cells=None,
            steps=2,
            batch_size=8,
            seed=0,
            device="cpu",
        )


def test_subset_cells_keeps_global_uns():
    """mudata before 0.3 drops the global uns in views; the training fold needs it."""
    import json

    import anndata as ad
    import mudata as md
    import numpy as np

    from multiflow.paper import _subset_cells

    names = [f"c{i}" for i in range(6)]
    rna = ad.AnnData(np.ones((6, 3), dtype=np.float32))
    atac = ad.AnnData(np.ones((6, 4), dtype=np.float32))
    rna.obs_names = atac.obs_names = names
    atac.var_names = [f"p{i}" for i in range(4)]
    mdata = md.MuData({"rna": rna, "atac": atac})
    mdata.uns["multiflow_encoder"] = json.dumps({"schema_version": 1})
    subset = _subset_cells(mdata, names[:3])
    assert subset.n_obs == 3
    assert json.loads(subset.uns["multiflow_encoder"]) == {"schema_version": 1}
