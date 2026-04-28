import marimo

__generated_with = "0.23.3"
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
    from evaluation.archetype_eval import evaluate_pair
    from translation.to_kan import translate_kan_dataset
    from models.kan import KAN
    from data_generation.kan_gen import generate_kan_dataset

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
    fig1 = go.Figure(data=[go.Scatter3d(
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

    fig1.update_layout(
        title='KAN Dataset: x, y, result (color by correctness)',
        scene=dict(
            xaxis_title='x',
            yaxis_title='y',
            zaxis_title='result'
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )

    fig1
    return


@app.cell
def _(mo):
    mo.image(src="notebooks\kan_function.png", width=500)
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
        _r_kan = evaluate_pair(
            model_name="kan",
            archetype="mathematical",
            epochs=int(epochs.value),
            batch_size=32,
            num_samples=_n,
            seed=42,
            force_regenerate=True,
        )

        _r_mlp = evaluate_pair(
            model_name="mlp",
            archetype="mathematical",
            epochs=int(epochs.value),
            batch_size=32,
            num_samples=_n,
            seed=42,
            force_regenerate=False,
        )

        results.append(
            {
                "num_samples": _n,
                "kan_status": _r_kan.status,
                "mlp_status": _r_mlp.status,
                "kan_acc": None if _r_kan.test_acc is None else float(_r_kan.test_acc),
                "mlp_acc": None if _r_mlp.test_acc is None else float(_r_mlp.test_acc),
                "kan_loss": None if _r_kan.test_loss is None else float(_r_kan.test_loss),
                "mlp_loss": None if _r_mlp.test_loss is None else float(_r_mlp.test_loss),
                "kan_raw": _r_kan, 
                "mlp_raw": _r_mlp
            }
        )
    return (results,)


@app.cell
def _(mo, results):
    _table_md = [
        "| num_samples | KAN Status | MLP Status | KAN Acc | MLP Acc | KAN Loss | MLP Loss |",
        "|---:|:---:|:---:|---:|---:|---:|---:|",
    ]
    for _row in results:
        _k_acc = "-" if _row["kan_acc"] is None else f"{_row['kan_acc']:.4f}"
        _m_acc = "-" if _row["mlp_acc"] is None else f"{_row['mlp_acc']:.4f}"
        _k_loss = "-" if _row["kan_loss"] is None else f"{_row['kan_loss']:.4f}"
        _m_loss = "-" if _row["mlp_loss"] is None else f"{_row['mlp_loss']:.4f}"

        _table_md.append(
            f"| {_row['num_samples']} | {_row['kan_status']} | {_row['mlp_status']} | **{_k_acc}** | **{_m_acc}** | {_k_loss} | {_m_loss} |"
        )

    mo.md("## KAN vs MLP Comparison\n" + "\n".join(_table_md))
    return


@app.cell
def _(mo, results, torch):
    import matplotlib.pyplot as plt
    import pandas as pd

    # Extract the raw EvalResult objects from the latest run
    kan_result = results[-1]["kan_raw"]  
    mlp_result = results[-1]["mlp_raw"]

    # Change to 1x2 subplots since we are combining the metrics
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Plot 1: Combined Training Graphs ---
    ax_metrics = axes[0]

    def plot_metrics_on_ax(ax, raw_result, prefix, base_color):
        df = raw_result.metrics_df
        if df is not None and not df.empty:
            df_epochs = df.groupby('epoch').mean(numeric_only=True)
            if 'val_loss' in df_epochs.columns:
                # Solid line for validation loss
                ax.plot(df_epochs.index, df_epochs['val_loss'], label=f'{prefix} Val Loss', color=base_color, linestyle='-')
            if 'train_loss' in df_epochs.columns:
                # Dashed line for training loss
                ax.plot(df_epochs.index, df_epochs['train_loss'], label=f'{prefix} Train Loss', color=base_color, linestyle='--')

    # Plot both models on the same axes with different colors
    plot_metrics_on_ax(ax_metrics, kan_result, "KAN", "blue")
    plot_metrics_on_ax(ax_metrics, mlp_result, "MLP", "red")

    ax_metrics.set_title("KAN vs MLP Training Curves")
    ax_metrics.set_xlabel("Epoch")
    ax_metrics.set_ylabel("Loss")
    ax_metrics.legend()
    ax_metrics.grid(True)

    # --- Plot 2: Final Function ---
    ax_func = axes[1]
    if getattr(kan_result, 'model_obj', None) is not None:
        model = kan_result.model_obj
        model.eval() 

        x_range = torch.linspace(-5, 5, 200).unsqueeze(1) 

        input_dim = model.hparams.get('input_dim', 64) 
        if input_dim > 1:
            padding = torch.zeros(200, input_dim - 1)
            x_eval = torch.cat([x_range, padding], dim=1)
        else:
            x_eval = x_range

        with torch.no_grad():
            y_pred = model(x_eval).squeeze().numpy()

        ax_func.plot(x_range.squeeze().numpy(), y_pred, label="Learned Function", color='purple')
        ax_func.set_title("KAN: Final Learned Function (1D Slice)")
        ax_func.set_xlabel("Input (x)")
        ax_func.set_ylabel("Prediction (y)")
        ax_func.legend()
        ax_func.grid(True)
    else:
        ax_func.set_title("No model object found.\n(Check archetype_eval.py!)")

    plt.tight_layout()

    # Render the plot
    mo.mpl.interactive(fig)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
