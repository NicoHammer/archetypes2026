import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell
def _():
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import torch
    import numpy as np

    repo_root = Path(__file__).resolve().parents[1]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    from config import config
    from data_generation.cnn_gen import generate_cnn_dataset
    from evaluation.archetype_eval import evaluate_pair
    from models.cnn import CNN
    from translation.to_cnn import translate_cnn_dataset

    return Path, config, generate_cnn_dataset, mo, translate_cnn_dataset


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    TBD
    """)
    return


@app.cell
def _(Path, config, mo):
    data_dir = Path("data")
    raw_path = data_dir / "spatial_raw.pt"
    translated_path = data_dir / "spatial.pt"

    mo.md(
        f"""
        ## Active Configuration

        - input_dim: **{config.data.input_dim}**
        - batch_size: **{config.data.batch_size}**
        - max_epochs: **{config.training.max_epochs}**
        - gcn.hidden_dims: **{config.gcn.hidden_dims}**
        - gcn.dropout: **{config.gcn.dropout}**

        Dataset files:
        - raw: `{raw_path}`
        - translated: `{translated_path}`
        """
    )
    return raw_path, translated_path


@app.cell
def _(config, generate_cnn_dataset, raw_path):
    dataset = generate_cnn_dataset(
            num_samples=10,
            save_path=raw_path,
            n=config.data.input_dim,
            seed=42,
            # Exagurate the brightness to clearly see the pattern
            brightness = 8,
        )
    return (dataset,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"""
    ## Visualize samples

    Class 0 consists of a horizontal bar of 4 tiles.
    Class 1 consists of a vertical bar.
    The bar can be in any position within the 8x8 grid.

    This tests whether a model is translational equivariant, as the bar is randomly located somewhere in the 8x8 grid. Additionally, it tests whether a model can recognize a spatial pattern (horizont/vertical bar). CNNs should be able to do this effectively.
    """)
    return


@app.cell
def _(dataset, mo):
    import torchshow as ts
    first_0 = next((row for row in dataset if row[1] == 0), None)
    first_1 = next((row for row in dataset if row[1] == 1), None)
    tensors_to_plot = [first_0[0].view(1,8,8), first_1[0].view(1,8,8)]

    # 2. Plot them side-by-side (1 row, 2 columns)
    ts.save(tensors_to_plot, path="output.png", ncols=2)

    # 2. Display the saved file in marimo
    # This will be visible in the App View
    mo.image(src="output.png")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Generate data
    """)
    return


@app.cell
def _(
    config,
    generate_cnn_dataset,
    raw_path,
    translate_cnn_dataset,
    translated_path,
):
    num_samples = 512
    _ = generate_cnn_dataset(
            num_samples=num_samples,
            save_path=raw_path,
            n=config.data.input_dim,
            seed=42,
            # Exagurate the brightness to clearly see the pattern
            brightness = 3,
        )
    translated = translate_cnn_dataset(raw_path, translated_path)
    return num_samples, translated


@app.cell(hide_code=True)
def _(mo, num_samples, raw_path, translated):
    mo.md(f"""
    ## Data Generation Complete

    - generated raw samples: **{num_samples}**
    - translated samples: **{len(translated)}**
    - raw path: `{raw_path}`
    """)
    return


if __name__ == "__main__":
    app.run()
