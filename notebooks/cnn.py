import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell
def _():
    import sys
    from pathlib import Path

    import lightning as L
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    repo_root = Path(__file__).resolve().parents[1]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    from config import config
    from data_generation.cnn_gen import CNNPattern, generate_cnn_dataset
    from models.cnn import CNN
    from models.mlp import MLP
    from models.rnn import RNN
    from translation.to_cnn import translate_cnn_dataset
    from translation.to_mlp_example import translate_mlp_example_dataset
    from translation.to_rnn import translate_rnn_dataset

    return (
        CNN,
        CNNPattern,
        DataLoader,
        L,
        MLP,
        RNN,
        config,
        generate_cnn_dataset,
        mo,
        np,
        plt,
        translate_cnn_dataset,
        translate_mlp_example_dataset,
        translate_rnn_dataset,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # CNN vs MLP: Spatial Pattern Recognition Experiment

    This notebook compares the performance of a Convolutional Neural Network (CNN) and a Multi-Layer Perceptron (MLP) on four variations of spatial pattern recognition tasks.
    """)
    return


@app.cell
def _(config, generate_cnn_dataset, np, plt, ui_noise):
    def plot_pattern_style(name, pattern, n=8, noise_std=0.0):
        samples = generate_cnn_dataset(
            num_samples=5,
            save_path="data/_viz_tmp.pt",
            n=n,
            noise_std=noise_std,
            pattern=pattern,
            brightness=10.0,
            seed=700,
        )
        side = int(np.sqrt(n))
        fig, axs = plt.subplots(1, 2, figsize=(6, 3))
        for ax, (cls_id, cmap) in zip(axs, [(0, "Blues"), (1, "Oranges")]):
            imgs = [s[0].view(side, side).numpy() for s in samples if s[1] == cls_id]
            if imgs:
                ax.imshow(imgs[0], cmap=cmap, interpolation="nearest")
            ax.axis("off")
        fig.suptitle(
            f"Visualising {name} in an 8×8 image. Bright areas are the active lines.",
            y=0.00,
            fontsize=8,
        )
        plt.tight_layout()
        return fig

    def visualize_pattern(name, pattern):
        return plot_pattern_style(
            name, pattern, n=config.data.input_dim, noise_std=ui_noise.value
        )

    return (visualize_pattern,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"""
    ## 2. Pattern Visualization

    ### Horizontal & Vertical lines
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(visualize_pattern("Horizontal & Vertical lines", CNNPattern.HV_LINES))
    return


@app.cell
def _(mo):
    mo.md("""
    #### Missing Blocks
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern("HV lines – missing blocks", CNNPattern.HV_LINES_MISSING)
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    #### Randomized
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "HV lines – positional shifts", CNNPattern.HV_LINES_RANDOMIZED
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    #### Missing & Randomized
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "HV lines – shifts & missing blocks", CNNPattern.HV_LINES_MISSING_RANDOMIZED
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Slanted Lines
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(visualize_pattern("Slanted lines", CNNPattern.SLANTED))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    #### Missing Blocks
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern("Slanted lines – missing blocks", CNNPattern.SLANTED_MISSING)
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    #### Randomized
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Slanted lines – randomized shifts", CNNPattern.SLANTED_RANDOMIZED
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    #### Missing & Randomized
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Slanted lines – shifts & missing blocks",
            CNNPattern.SLANTED_MISSING_RANDOMIZED,
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3. Training & Evaluation
    """)
    return


@app.cell
def _(CNNPattern, mo):
    ui_samples = mo.ui.multiselect(
        options=["128", "256", "512", "1024", "2048"],
        value=["256", "512"],
        label="Dataset Sizes (Sweep)",
    )
    ui_epochs = mo.ui.slider(
        start=1, stop=100, step=1, value=20, label="Training Epochs"
    )
    ui_lr = mo.ui.number(value=0.001, step=0.001, label="Learning Rate")
    ui_noise = mo.ui.slider(
        start=0.0, stop=1.0, step=0.05, value=0.15, label="Feature Noise (Std)"
    )
    ui_patterns = mo.ui.multiselect(
        options=[p.name for p in CNNPattern],
        value=[CNNPattern.HV_LINES.name, CNNPattern.SLANTED.name],
        label="Patterns to Sweep",
    )
    ui_run = mo.ui.run_button(label="Run Experiment")

    mo.vstack(
        [
            mo.md("### Global Experiment Controls"),
            ui_patterns,
            ui_samples,
            ui_noise,
            ui_epochs,
            ui_lr,
            ui_run,
        ]
    )
    return ui_epochs, ui_lr, ui_noise, ui_patterns, ui_run, ui_samples


@app.cell
def _(CNN, DataLoader, L, MLP, RNN, config):
    def build_model(model_type, input_dim, lr):
        if model_type == "cnn":
            return CNN(
                learning_rate=lr, weight_decay=1e-5, in_channels=1, num_classes=1
            )
        if model_type == "rnn":
            return RNN(
                input_dim=input_dim,
                hidden_dim=config.rnn.hidden_dim,
                num_layers=config.rnn.num_layers,
                learning_rate=lr,
                weight_decay=1e-5,
                dropout=config.rnn.dropout,
            )
        return MLP(
            input_dim=input_dim,
            hidden_dims=config.mlp.hidden_dims,
            learning_rate=lr,
            weight_decay=1e-5,
            dropout=config.mlp.dropout,
        )

    def train_and_evaluate(
        train_data, val_data, model_type, input_dim, epochs, lr, seed=42
    ):
        L.seed_everything(seed, workers=True)

        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

        model = build_model(model_type, input_dim, lr)

        # CSVLogger writes loss/metrics to a CSV; no custom callback needed.
        log_dir = f"logs/{model_type}"
        logger = L.pytorch.loggers.CSVLogger(save_dir=log_dir, name=model_type)

        trainer = L.Trainer(
            max_epochs=epochs,
            accelerator="cpu",
            devices=1,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            logger=logger,
        )
        trainer.fit(model, train_loader, val_loader)

        # Read the metrics back from the CSV the logger produced.
        import pandas as pd

        metrics = pd.read_csv(f"{logger.log_dir}/metrics.csv")
        loss = metrics["train_loss"].dropna().tolist()
        val_acc = metrics["val_metric"].dropna().tolist()
        return {"loss": loss, "val_acc": val_acc}

    return (train_and_evaluate,)


@app.cell
def _(
    config,
    generate_cnn_dataset,
    translate_cnn_dataset,
    translate_mlp_example_dataset,
    translate_rnn_dataset,
):
    def prepare_datasets(pattern, num_samples, noise_std, seed, tag):
        """Generate raw data and return (cnn, mlp, rnn) dataset tuples."""
        raw = f"data/cnn_{pattern.name.lower()}_{tag}_raw.pt"
        generate_cnn_dataset(
            num_samples=num_samples,
            save_path=raw,
            n=config.data.input_dim,
            noise_std=noise_std,
            pattern=pattern,
            seed=seed,
        )
        cnn = translate_cnn_dataset(raw, raw.replace("_raw", "_cnn"))
        mlp = translate_mlp_example_dataset(raw, raw.replace("_raw", "_mlp"))
        rnn = translate_rnn_dataset(raw, raw.replace("_raw", "_rnn"))
        return cnn, mlp, rnn

    return (prepare_datasets,)


@app.cell
def _(
    CNNPattern,
    config,
    mo,
    plt,
    prepare_datasets,
    train_and_evaluate,
    ui_epochs,
    ui_lr,
    ui_noise,
    ui_patterns,
    ui_run,
    ui_samples,
):
    mo.stop(not ui_run.value, mo.md("Click 'Run Experiment' to start training."))
    mo.stop(not ui_patterns.value, mo.md("Please select at least one pattern."))
    mo.stop(not ui_samples.value, mo.md("Please select at least one dataset size."))

    MODEL_TYPES = ["cnn", "mlp", "rnn"]
    sweep_sizes = [int(s) for s in ui_samples.value]
    patterns = [CNNPattern[name] for name in ui_patterns.value]
    val_size = 512
    max_size = max(sweep_sizes)

    results = []
    histories = []

    total_runs = len(patterns) * len(sweep_sizes) * len(MODEL_TYPES)

    with mo.status.progress_bar(total=total_runs, title="Running Sweeps") as _bar:
        for _p in patterns:
            val_sets = prepare_datasets(
                _p, val_size, ui_noise.value, seed=999, tag="val"
            )

            for _s in sweep_sizes:
                _bar.update(subtitle=f"Pattern: {_p.name}, Size: {_s}")
                train_sets = prepare_datasets(
                    _p, _s, ui_noise.value, seed=42, tag=str(_s)
                )

                scaled_epochs = max(1, int(ui_epochs.value * (max_size / _s)))

                hists = {}
                for model_type, train_data, val_data in zip(
                    MODEL_TYPES, train_sets, val_sets
                ):
                    hists[model_type] = train_and_evaluate(
                        train_data,
                        val_data,
                        model_type,
                        config.data.input_dim,
                        scaled_epochs,
                        ui_lr.value,
                    )
                    _bar.update(increment=1)

                results.append(
                    {
                        "Pattern": _p.name,
                        "Size": _s,
                        "CNN Acc": f"{hists['cnn']['val_acc'][-1]:.2%}",
                        "MLP Acc": f"{hists['mlp']['val_acc'][-1]:.2%}",
                        "RNN Acc": f"{hists['rnn']['val_acc'][-1]:.2%}",
                        **{f"{m}_raw": hists[m]["val_acc"][-1] for m in MODEL_TYPES},
                    }
                )
                histories.append({"Pattern": _p.name, "Size": _s, **hists})

    # --- Accuracy vs dataset-size plot ---
    fig_size, axs_size = plt.subplots(
        1, len(patterns), figsize=(5 * len(patterns), 4), squeeze=False
    )
    for _idx, _p in enumerate(patterns):
        pr = [r for r in results if r["Pattern"] == _p.name]
        ax = axs_size[0, _idx]
        for _model, _color, marker in [
            ("cnn", "steelblue", "o"),
            ("mlp", "indianred", "s"),
            ("rnn", "goldenrod", "^"),
        ]:
            ax.plot(
                [r["Size"] for r in pr],
                [r[f"{_model}_raw"] for r in pr],
                marker=marker,
                label=_model.upper(),
                color=_color,
            )
        ax.set_title(f"{_p.name}\nAccuracy vs Size")
        ax.set_xlabel("Dataset Size")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.05)
        ax.legend()
    plt.tight_layout()

    table = mo.ui.table(results, selection=None)
    setup = mo.ui.table(
        {
            "learning_rate": ui_lr.value,
            "sweep_sizes": sweep_sizes,
            "patterns": patterns,
            "val_size": val_size,
            "epochs": ui_epochs.value,
            "feature_noise": ui_noise.value,
        },
        selection=None,
    )
    return fig_size, histories, results, setup, table


@app.cell
def _(histories, mo):
    options = [f"{h['Pattern']} (Size {h['Size']})" for h in histories]
    ui_history_select = mo.ui.dropdown(
        options=options,
        value=options[-1] if options else None,
        label="Select History to Display",
    )
    return (ui_history_select,)


@app.cell
def _(histories, plt, ui_history_select):
    _sel = ui_history_select.value
    _pname = _sel.split(" (Size ")[0]
    _psize = int(_sel.split(" (Size ")[1][:-1])
    h_data = next(
        h for h in histories if h["Pattern"] == _pname and h["Size"] == _psize
    )

    fig_history, axs = plt.subplots(1, 2, figsize=(12, 4))
    COLORS = {"cnn": "steelblue", "mlp": "indianred", "rnn": "goldenrod"}

    for model, color in COLORS.items():
        axs[0].plot(h_data[model]["loss"], label=f"{model.upper()} Loss", color=color)
        axs[1].plot(
            h_data[model]["val_acc"],
            label=f"{model.upper()} Val Acc",
            color=color,
            linestyle="--",
        )

    axs[0].set_title(f"{_pname} – Loss (Size {_psize})")
    axs[0].set_xlabel("Epoch")
    axs[0].legend()
    axs[1].set_title(f"{_pname} – Val Accuracy (Size {_psize})")
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylim(0, 1.05)
    axs[1].legend()

    fig_history
    return (fig_history,)


@app.cell
def _(mo, np, plt, results):
    import pandas as pd

    df = pd.DataFrame(results)
    patterns_list = df["Pattern"].unique().tolist()
    sizes_list = sorted(df["Size"].unique().tolist())

    # Build a lookup dict so we avoid nested next() searches
    lookup = {(r["Pattern"], r["Size"]): r for r in results}

    x_pos = np.arange(len(patterns_list))
    n_sizes = len(sizes_list)
    bar_width = 0.8 / n_sizes

    fig_gap, ax_gap = plt.subplots(figsize=(max(10, len(patterns_list) * 1.5), 5))

    for s_idx, s_val in enumerate(sizes_list):
        gaps = [
            (
                lookup.get((_p, s_val), {}).get("cnn_raw", 0)
                - lookup.get((_p, s_val), {}).get("mlp_raw", 0)
            )
            * 100
            for _p in patterns_list
        ]
        offset = (s_idx - n_sizes / 2 + 0.5) * bar_width
        bars = ax_gap.bar(
            x_pos + offset,
            gaps,
            width=bar_width,
            label=f"Size {s_val}",
            color=plt.cm.tab10(s_idx),
            edgecolor="white",
            linewidth=0.5,
        )
        for rect, gap in zip(bars, gaps):
            if gap > 0.5:
                ax_gap.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_height() + 0.3,
                    f"{gap:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="#444",
                )

    ax_gap.set_xticks(x_pos)
    ax_gap.set_xticklabels(patterns_list, rotation=30, ha="right", fontsize=9)
    ax_gap.set_ylabel("CNN − MLP accuracy gap (pp)")
    ax_gap.set_ylim(0, ax_gap.get_ylim()[1] * 1.12)
    ax_gap.set_title("CNN vs MLP accuracy gap by pattern and dataset size")
    ax_gap.legend(title="Dataset size", fontsize=9)
    ax_gap.grid(axis="y", color="lightgray", linewidth=0.5)
    ax_gap.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    mo.center(fig_gap)
    return


@app.cell
def _(fig_history, fig_size, mo, setup, table, ui_history_select):
    mo.vstack(
        [
            mo.md("### Training Histories"),
            ui_history_select,
            fig_history,
            mo.md("### Dataset Size Sweep"),
            fig_size,
            mo.md("### Detailed Results"),
            table,
            mo.md("### Experimental set-up"),
            setup,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
