import marimo

__generated_with = "0.23.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import sys
    import time
    import torch
    from pathlib import Path
    import plotly.graph_objects as go

    repo_root = Path(__file__).resolve().parents[1]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    from config import config
    from data_generation.kan_gen import generate_kan_dataset
    from evaluation.archetype_eval import evaluate_pair
    from translation.to_kan import translate_kan_dataset
    from models.kan import KAN

    return (
        Path,
        config,
        evaluate_pair,
        generate_kan_dataset,
        go,
        mo,
        torch,
        translate_kan_dataset,
    )


@app.cell
def _(Path, config, mo):
    data_dir = Path("data")
    raw_path = data_dir / "kan_raw.pt"
    translated_path = data_dir / "kan.pt"

    mo.md(
        f"""
        ## Active Configuration

        - input_dim: **{config.data.input_dim}**
        - batch_size: **{config.data.batch_size}**
        - max_epochs: **{config.training.max_epochs}**
        - mlp.hidden_dims: **{config.mlp.hidden_dims}**
        - mlp.dropout: **{config.mlp.dropout}**

        Dataset files:
        - raw: `{raw_path}`
        - translated: `{translated_path}`
        """
    )
    return raw_path, translated_path


@app.cell
def _(generate_kan_dataset, raw_path, translate_kan_dataset, translated_path):
    num_samples = 512
    _ = generate_kan_dataset(
        num_samples=num_samples,
        save_path=raw_path,
        x_dim = 1,
        y_dim = 1,
        result_dim = 1
    )
    translated = translate_kan_dataset(raw_path, translated_path)
    return (translated,)


app._unparsable_cell(
    r"""
    ## Data Generation Complete

    - generated raw samples: **{num_samples}**
    - translated samples: **{len(translated)}**
    - raw path: `{raw_path}`
    """,
    name="_"
)


@app.cell
def _(torch, translated):
    xs = torch.stack([x for x, _ in translated])
    ys = torch.tensor([y for _, y in translated], dtype=torch.float32)

    # For KAN: x_dim=1, y_dim=1, result_dim=1, so features[0]=x, [1]=y, [2]=result
    x_vals = xs[:, 0].numpy()
    y_vals = xs[:, 1].numpy()
    result_vals = xs[:, 2].numpy()
    labels = ys.numpy()

    stats = {
        "num_samples": int(xs.shape[0]),
        "input_dim": int(xs.shape[1]),
        "x_min": float(xs.min()),
        "x_max": float(xs.max()),
        "x_mean": float(xs.mean()),
        "x_std": float(xs.std()),
        "positive_rate": float(ys.mean()),
    }
    return labels, result_vals, x_vals, y_vals


@app.cell
def _(go, labels, result_vals, x_vals, y_vals):
    fig = go.Figure(data=[go.Scatter3d(
        x=x_vals,
        y=y_vals,
        z=result_vals,
        mode='markers',
        marker=dict(
            size=5,
            color=labels,
            colorscale='Viridis',
            opacity=0.8
        ),
        text=[f'Label: {int(l)}' for l in labels],
        hovertemplate='x: %{x}<br>y: %{y}<br>result: %{z}<br>label: %{text}'
    )])

    fig.update_layout(
        title='KAN Dataset: x, y, result (color by correctness)',
        scene=dict(
            xaxis_title='x',
            yaxis_title='y',
            zaxis_title='result'
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )

    fig
    return


@app.cell
def _(mo):
    size_min = mo.ui.slider(
        start=128,
        stop=1024,
        step=128,
        value=256,
        label="min dataset size",
    )
    size_max = mo.ui.slider(
        start=256,
        stop=2048,
        step=128,
        value=768,
        label="max dataset size",
    )
    step = mo.ui.dropdown(options=[128, 256, 512], value=512, label="size step")
    epochs = mo.ui.slider(
        start=1,
        stop=100,
        step=1,
        value=50,
        label="epochs",
    )

    mo.vstack([size_min, size_max, step, epochs])
    return epochs, size_max, size_min, step


@app.cell
def _(epochs, evaluate_pair, mo, size_max, size_min, step):
    _start = int(size_min.value)
    _stop_val = int(size_max.value)
    _inc = int(step.value)

    mo.stop(
        _stop_val <= _start,
        mo.md("Set `max dataset size` greater than `min dataset size`.")
    )

    _sizes = list(range(_start, _stop_val + 1, _inc))
    results = []
    for _n in _sizes:
        _r = evaluate_pair(
            model_name="kan",
            archetype="mathematical",
            epochs=int(epochs.value),
            batch_size=32,
            num_samples=_n,
            seed=42,
            force_regenerate=True,
        )
        results.append(
            {
                "num_samples": _n,
                "status": _r.status,
                "test_acc": None if _r.test_acc is None else float(_r.test_acc),
                "test_loss": None if _r.test_loss is None else float(_r.test_loss),
            }
        )

    _table_md = [
        "| num_samples | status | test_acc | test_loss |",
        "|---:|:---:|---:|---:|",
    ]
    for _row in results:
        _acc_str = "-" if _row["test_acc"] is None else f"{_row['test_acc']:.4f}"
        _loss_str = "-" if _row["test_loss"] is None else f"{_row['test_loss']:.4f}"
        _table_md.append(
            f"| {_row['num_samples']} | {_row['status']} | {_acc_str} | {_loss_str} |"
        )

    _table_out = mo.md("## Dataset Size Sweep Results\n" + "\n".join(_table_md))
    _table_out
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
