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

    repo_root = Path(__file__).resolve().parents[1]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    from config import config
    from data_generation.mlp_example_gen import generate_mlp_example_dataset
    from evaluation.archetype_eval import evaluate_pair
    from models.mlp import MLP
    from translation.to_mlp_example import translate_mlp_example_dataset

    return (
        MLP,
        Path,
        config,
        evaluate_pair,
        generate_mlp_example_dataset,
        mo,
        time,
        torch,
        translate_mlp_example_dataset,
    )


@app.cell
def _(mo):
    mo.md("""
    # MLP Example Development Notebook

    This notebook is a fast iteration surface for:
    - generating raw archetype data
    - translating to model-ready samples
    - checking dataset quality
    - visualizing distributions and label balance with plots
    - running lightweight experiment sweeps (for example, varying noise)
    - running a model forward-pass smoke test

    Use it before full evaluator runs to catch data/shape/config regressions quickly.
    """)
    return


@app.cell
def _(Path, config, mo):
    data_dir = Path("data")
    raw_path = data_dir / "mlp_example_raw.pt"
    translated_path = data_dir / "mlp_example.pt"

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
def _(
    config,
    generate_mlp_example_dataset,
    raw_path,
    translate_mlp_example_dataset,
    translated_path,
):
    num_samples = 512
    _ = generate_mlp_example_dataset(
        num_samples=num_samples,
        save_path=raw_path,
        n=config.data.input_dim,
        seed=42,
    )
    translated = translate_mlp_example_dataset(raw_path, translated_path)
    return num_samples, translated


@app.cell
def _(mo, num_samples, raw_path, translated):
    mo.md(f"""
    ## Data Generation Complete

    - generated raw samples: **{num_samples}**
    - translated samples: **{len(translated)}**
    - raw path: `{raw_path}`
    """)
    return


@app.cell
def _(torch, translated):
    xs = torch.stack([x for x, _ in translated])
    ys = torch.tensor([y for _, y in translated], dtype=torch.float32)

    stats = {
        "num_samples": int(xs.shape[0]),
        "input_dim": int(xs.shape[1]),
        "x_min": float(xs.min()),
        "x_max": float(xs.max()),
        "x_mean": float(xs.mean()),
        "x_std": float(xs.std()),
        "positive_rate": float(ys.mean()),
    }
    return stats, xs, ys


@app.cell
def _(mo, stats):
    mo.md(f"""
    ## Dataset Sanity Checks

    - samples: **{stats["num_samples"]}**
    - dimension: **{stats["input_dim"]}**
    - value range: **[{stats["x_min"]:.4f}, {stats["x_max"]:.4f}]**
    - mean/std: **{stats["x_mean"]:.4f} / {stats["x_std"]:.4f}**
    - positive label rate: **{stats["positive_rate"]:.4f}**
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Plotting and Experiment Support

    This notebook supports matplotlib-based visualizations.
    If matplotlib is not installed, plotting cells will show a helpful message.
    """)
    return


@app.cell
def _():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
    return (plt,)


@app.cell
def _(mo, plt, torch, xs, ys):
    mo.stop(
        plt is None,
        mo.md(
            "Install matplotlib to enable plots: `uv add matplotlib` then rerun this notebook."
        ),
    )

    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4))
    _axes[0].hist(xs.flatten().cpu().numpy(), bins=40)
    _axes[0].set_title("Feature Value Distribution")
    _axes[0].set_xlabel("Value")
    _axes[0].set_ylabel("Count")

    _class_counts = torch.bincount(ys.long(), minlength=2).cpu().numpy()
    _axes[1].bar(["class 0", "class 1"], _class_counts)
    _axes[1].set_title("Label Balance")
    _axes[1].set_ylabel("Count")

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(config, generate_mlp_example_dataset, mo, plt, torch):
    _noise_grid = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
    _positive_rates = []
    for _noise in _noise_grid:
        _noise_samples = generate_mlp_example_dataset(
            num_samples=256,
            save_path="data/_tmp_noise_sweep_raw.pt",
            n=config.data.input_dim,
            noise_std=_noise,
            seed=42,
        )
        _noise_y_vals = torch.tensor(
            [y for _, y, _ in _noise_samples], dtype=torch.float32
        )
        _positive_rates.append(float(_noise_y_vals.mean()))

    _noise_summary = ""
    if plt is None:
        _noise_summary = "\n".join(
            [
                f"- noise={n:.2f}: positive_rate={r:.4f}"
                for n, r in zip(_noise_grid, _positive_rates)
            ]
        )

    mo.stop(plt is None, mo.md("## Noise Sweep (Text Summary)\n" + _noise_summary))

    _fig_noise, _ax_noise = plt.subplots(figsize=(7, 4))
    _ax_noise.plot(_noise_grid, _positive_rates, marker="o")
    _ax_noise.set_title("Experiment: Noise vs Positive Label Rate")
    _ax_noise.set_xlabel("noise_std")
    _ax_noise.set_ylabel("positive_rate")
    _ax_noise.grid(True, alpha=0.3)
    _fig_noise.tight_layout()
    _fig_noise
    return


@app.cell
def _(mo):
    mo.md("""
    ## Dataset Size Comparison Demo

    This experiment runs the evaluator at multiple dataset sizes and compares
    resulting test metrics on a plot.

    Notes:
    - keep epochs small for quick iteration
    - this runs actual train/test (it can take time)
    """)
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
    epochs = mo.ui.dropdown(options=[1, 2, 3, 5], value=1, label="epochs per run")

    mo.vstack([size_min, size_max, step, epochs])
    return epochs, size_max, size_min, step


@app.cell
def _(epochs, evaluate_pair, mo, size_max, size_min, step):
    _start = int(size_min.value)
    _stop_val = int(size_max.value)
    _inc = int(step.value)

    mo.stop(
        _stop_val <= _start,
        mo.md("Set `max dataset size` greater than `min dataset size`."),
    )

    _sizes = list(range(_start, _stop_val + 1, _inc))
    results = []
    for _n in _sizes:
        _r = evaluate_pair(
            model_name="mlp",
            archetype="mlp_example",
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
    return (results,)


@app.cell
def _(mo, plt, results):
    mo.stop(not results, None)

    _size_valid = [
        r_
        for r_ in results
        if r_["status"] == "ok"
        and r_["test_acc"] is not None
        and r_["test_loss"] is not None
    ]
    mo.stop(not _size_valid, mo.md("No valid results to plot yet."))

    _size_xs_plot = [r_["num_samples"] for r_ in _size_valid]
    _size_acc = [r_["test_acc"] for r_ in _size_valid]
    _size_loss = [r_["test_loss"] for r_ in _size_valid]

    _size_summary = ""
    if plt is None:
        _size_summary = "\n".join(
            [
                f"- n={n_}: acc={a_:.4f}, loss={l_:.4f}"
                for n_, a_, l_ in zip(_size_xs_plot, _size_acc, _size_loss)
            ]
        )
    mo.stop(plt is None, mo.md("## Size vs Metrics (Text Summary)\n" + _size_summary))

    fig_size, ax1 = plt.subplots(figsize=(8, 4.5))
    ax2 = ax1.twinx()
    ax1.plot(_size_xs_plot, _size_acc, marker="o", color="tab:blue", label="test_acc")
    ax2.plot(_size_xs_plot, _size_loss, marker="s", color="tab:red", label="test_loss")
    ax1.set_xlabel("num_samples")
    ax1.set_ylabel("test_acc", color="tab:blue")
    ax2.set_ylabel("test_loss", color="tab:red")
    ax1.set_title("Dataset Size vs Evaluation Metrics")
    ax1.grid(True, alpha=0.3)
    fig_size.tight_layout()
    fig_size
    return


@app.cell
def _(mo):
    mo.md("""
    ## Interactive What-If Controls

    Use these controls for quick hypothesis testing without leaving the notebook.
    """)
    return


@app.cell
def _(mo):
    noise_slider = mo.ui.slider(
        start=0.0,
        stop=0.5,
        step=0.01,
        value=0.15,
        label="noise_std",
    )
    sample_slider = mo.ui.slider(
        start=64,
        stop=1024,
        step=64,
        value=256,
        label="num_samples",
    )
    controls = mo.vstack([noise_slider, sample_slider])
    controls
    return noise_slider, sample_slider


@app.cell
def _(noise_slider, sample_slider):
    noise_value = float(noise_slider.value)
    sample_value = int(sample_slider.value)
    return noise_value, sample_value


@app.cell
def _(
    config,
    generate_mlp_example_dataset,
    mo,
    noise_value,
    sample_value,
    torch,
):
    _interactive_samples = generate_mlp_example_dataset(
        num_samples=sample_value,
        save_path="data/_tmp_interactive_raw.pt",
        n=config.data.input_dim,
        noise_std=noise_value,
        seed=42,
    )
    _interactive_y_vals = torch.tensor(
        [y for _, y, _ in _interactive_samples], dtype=torch.float32
    )
    mo.md(
        f"""
        ### Interactive Result

        - noise_std: **{noise_value:.2f}**
        - num_samples: **{sample_value}**
        - positive label rate: **{float(_interactive_y_vals.mean()):.4f}**
        """
    )
    return


@app.cell
def _(MLP, config, torch, xs):
    model = MLP(
        input_dim=config.data.input_dim,
        hidden_dims=config.mlp.hidden_dims,
        dropout=config.mlp.dropout,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    with torch.no_grad():
        logits = model(xs[:8])
    return (logits,)


@app.cell
def _(MLP, config, mo, plt, time, torch, xs):
    candidates = [
        ("config default", tuple(config.mlp.hidden_dims)),
        ("wider alt", (128, 64)),
    ]

    rows = []
    batch = xs[:64]
    for name, hidden_dims in candidates:
        candidate_model = MLP(
            input_dim=config.data.input_dim,
            hidden_dims=hidden_dims,
            dropout=config.mlp.dropout,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )

        params_count = sum(
            p.numel() for p in candidate_model.parameters() if p.requires_grad
        )
        with torch.no_grad():
            _ = candidate_model(batch)
            t0 = time.perf_counter()
            for _i in range(50):
                _ = candidate_model(batch)
            t1 = time.perf_counter()

        avg_ms = (t1 - t0) * 1000.0 / 50.0
        rows.append(
            {
                "name": name,
                "hidden_dims": hidden_dims,
                "params": int(params_count),
                "avg_forward_ms": float(avg_ms),
            }
        )

    _ablation_summary = ""
    if plt is None:
        _ablation_summary = "\n".join(
            [
                f"- {r_['name']}: hidden_dims={r_['hidden_dims']}, params={r_['params']}, avg_forward_ms={r_['avg_forward_ms']:.4f}"
                for r_ in rows
            ]
        )
    mo.stop(
        plt is None,
        mo.md("## Side-by-Side Config Comparison (Text Summary)\n" + _ablation_summary),
    )

    names = [r_["name"] for r_ in rows]
    params_arr = [r_["params"] for r_ in rows]
    latencies = [r_["avg_forward_ms"] for r_ in rows]

    fig_cmp, axes_cmp = plt.subplots(1, 2, figsize=(11, 4))
    axes_cmp[0].bar(names, params_arr)
    axes_cmp[0].set_title("Ablation: Parameter Count")
    axes_cmp[0].set_ylabel("trainable params")
    axes_cmp[1].bar(names, latencies)
    axes_cmp[1].set_title("Ablation: Avg Forward Latency")
    axes_cmp[1].set_ylabel("milliseconds (batch=64)")
    fig_cmp.tight_layout()
    fig_cmp
    return


@app.cell
def _(mo):
    threshold_slider = mo.ui.slider(
        start=0.05,
        stop=0.95,
        step=0.05,
        value=0.5,
        label="classification threshold",
    )

    threshold_slider
    return (threshold_slider,)


@app.cell
def _(threshold_slider):
    threshold_value = float(threshold_slider.value)
    return (threshold_value,)


@app.cell
def _(mo, threshold_value, torch, xs, ys):
    probs = torch.sigmoid(xs.mean(dim=1, keepdim=True))
    preds = (probs >= threshold_value).float().view(-1)
    threshold_acc = float((preds == ys).float().mean())
    pred_rate = float(preds.mean())

    mo.md(
        f"""
        ### Threshold Sensitivity Diagnostic (Proxy)

        - threshold: **{threshold_value:.2f}**
        - predicted positive rate: **{pred_rate:.4f}**
        - proxy accuracy: **{threshold_acc:.4f}**

        This gives a fast diagnostic for threshold effects in exploratory analysis.
        """
    )
    return


@app.cell
def _(logits, mo):
    mo.md(f"""
    ## Forward Pass Smoke Test

    - output shape for 8 samples: **{tuple(logits.shape)}**
    - first logits: **{[round(float(v), 4) for v in logits.flatten()[:5]]}**

    If the output shape is `(8, 1)`, tensor dimensions are wired correctly.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Next Steps

    - Use this notebook for rapid checks while editing generators/translators/models.
    - Use plotting and small parameter sweeps for exploratory analysis before full runs.
    - Use interactive controls for what-if analysis and fast diagnostics.
    - Use side-by-side config comparison as an ablation stage before training jobs.
    - Run full evaluation from CLI once notebook checks pass:

    ```bash
    uv run python -m evaluation.archetype_eval --model mlp --archetype mlp_example
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
