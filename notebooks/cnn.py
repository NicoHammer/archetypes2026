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
    import pandas as pd
    from torch.utils.data import DataLoader

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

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
        pd,
        plt,
        translate_cnn_dataset,
        translate_mlp_example_dataset,
        translate_rnn_dataset,
    )


@app.cell
def _(config, generate_cnn_dataset, np, plt, ui_noise):
    def visualize_pattern(name, pattern):
        samples = generate_cnn_dataset(
            num_samples=5,
            save_path="data/_viz_tmp.pt",
            n=config.data.input_dim,
            noise_std=ui_noise.value,
            pattern=pattern,
            brightness=10.0,
            seed=700,
        )

        side = int(np.sqrt(config.data.input_dim))
        fig, axs = plt.subplots(1, 2, figsize=(6, 3))
        for ax, (cls_id, cmap) in zip(axs, [(0, "Blues"), (1, "Oranges")]):
            imgs = [s[0].view(side, side).numpy() for s in samples if s[1] == cls_id]
            if imgs:
                ax.imshow(imgs[0], cmap=cmap, interpolation="nearest")
            ax.axis("off")
        fig.suptitle(
            f"{name} in an 8×8 image. Bright areas are the active lines.",
            y=0.00,
            fontsize=8,
        )
        plt.tight_layout()
        return fig

    return (visualize_pattern,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # CNN vs MLP vs RNN: Spatial Pattern Recognition Experiment

    This notebook compares CNN, MLP, and RNN performance across different spatial
    pattern recognition tasks, dataset sizes, and learning rates.

    ## 2. Pattern Visualization

    The figures below visualise the various patterns used as classification tasks.
    Each pattern produces two classes, shown side by side (blue = class 0, orange = class 1).

    ### Horizontal & Vertical lines

    The most basic example that exploits translation invariance. The line can appear
    anywhere within the 8×8 grid, testing whether a model can recognise the same
    feature regardless of its position. CNNs are expected to excel here due to their
    built-in spatial invariance through shared convolutional filters.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(visualize_pattern("Horizontal & Vertical lines", CNNPattern.HV_LINES))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Missing Blocks

    Middle blocks of the line are randomly removed, preventing models from relying
    on a continuous, unbroken streak of pixels. This forces models to recognise
    the overall spatial orientation rather than a simple local pattern.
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
    mo.md(r"""
    #### Randomized

    Each block of the line is randomly shifted by one position (up/down for horizontal,
    left/right for vertical). This randomises the offset between blocks, making it
    harder for sequential models like RNNs to detect a consistent step pattern.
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
    mo.md(r"""
    #### Missing & Randomized

    Combines missing blocks and random positional shifts to maximise irregularity.
    This is the hardest HV variant, designed to isolate whether a model can still
    pick up on the dominant orientation despite significant structural noise.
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
    mo.md(r"""
    ### Slanted Lines

    When the 8×8 image is flattened to a 64-dimensional vector, a horizontal line
    produces consecutive active pixels while a vertical line produces pixels spaced
    ~8 apart. An RNN could potentially exploit these consistent offsets. Slanted lines
    (diagonal up or diagonal down) equalise the inter-pixel spacing between the two
    classes, removing that shortcut and making the task fairer across architectures.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(visualize_pattern("Slanted lines", CNNPattern.SLANTED))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Missing Blocks

    Same rationale as the HV variant: randomly dropping middle blocks scrambles the
    offset regularity, preventing RNNs from detecting consistent step sizes.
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
    mo.md(r"""
    #### Randomized

    Slanted lines with an additional random horizontal shift applied to each block.
    This further decorrelates spatial position from class identity.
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
    mo.md(r"""
    #### Missing & Randomized

    The hardest slanted variant: both blocks are dropped and positions are randomised.
    Intended to stress-test whether any architecture can still extract the diagonal
    orientation signal when the data is maximally irregular.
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
    ui_noise = mo.ui.slider(
        start=0.0, stop=1.0, step=0.05, value=0.15, label="Feature Noise (Std)"
    )
    ui_patterns = mo.ui.multiselect(
        options=[p.name for p in CNNPattern],
        value=[CNNPattern.HV_LINES.name, CNNPattern.SLANTED.name],
        label="Patterns to Sweep",
    )
    ui_lr_values = mo.ui.multiselect(
        options=["0.0001", "0.001", "0.01", "0.1"],
        value=["0.001", "0.01"],
        label="Learning Rates to Sweep",
    )
    ui_runs = mo.ui.slider(
        start=1, stop=10, step=1, value=3, label="Independent Runs per Config"
    )
    ui_run = mo.ui.run_button(label="Run Experiment")

    mo.vstack(
        [
            mo.md("### Global Experiment Controls"),
            ui_patterns,
            ui_samples,
            ui_noise,
            ui_epochs,
            ui_lr_values,
            ui_runs,
            ui_run,
        ]
    )
    return (
        ui_epochs,
        ui_lr_values,
        ui_noise,
        ui_patterns,
        ui_run,
        ui_runs,
        ui_samples,
    )


@app.cell
def _(CNN, MLP, RNN, config):
    def build_model(model_type, input_dim, lr):
        if model_type == "cnn":
            return CNN(
                learning_rate=lr, weight_decay=1e-5, in_channels=1, num_classes=1
            )
        if model_type == "cnn_wang":
            return CNN(
                learning_rate=lr, weight_decay=1e-5, in_channels=2, num_classes=1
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

    return (build_model,)


@app.cell
def _(DataLoader, L, build_model, config, pd):
    def train_and_evaluate(train_data, val_data, model_type, lr, epochs, seed=42):
        L.seed_everything(seed, workers=True)

        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

        model = build_model(model_type, config.data.input_dim, lr)
        logger = L.pytorch.loggers.CSVLogger(
            save_dir="logs", name=f"{model_type}_lr{lr}_seed{seed}"
        )

        early_stop = L.pytorch.callbacks.EarlyStopping(
            monitor="val_metric",
            patience=5,
            mode="max",
            verbose=False,
        )

        trainer = L.Trainer(
            max_epochs=epochs,
            accelerator="cpu",
            devices=1,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            logger=logger,
            callbacks=[early_stop],
        )
        trainer.fit(model, train_loader, val_loader)

        metrics = pd.read_csv(f"{logger.log_dir}/metrics.csv")

        loss_list = metrics["train_loss"].dropna().tolist()
        val_acc_list = metrics["val_metric"].dropna().tolist()

        # explicitely delete model and trainer to free up memory for consequent runs
        del model
        del trainer

        return {
            "loss": loss_list,
            "val_acc": val_acc_list,
        }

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
        raw = f"data/cnn_{pattern.name.lower()}_{tag}_raw.pt"
        generate_cnn_dataset(
            num_samples=num_samples,
            save_path=raw,
            n=config.data.input_dim,
            noise_std=noise_std,
            pattern=pattern,
            seed=seed,
        )
        return {
            "cnn": translate_cnn_dataset(raw, raw.replace("_raw", "_cnn")),
            "mlp": translate_mlp_example_dataset(raw, raw.replace("_raw", "_mlp")),
            "rnn": translate_rnn_dataset(raw, raw.replace("_raw", "_rnn")),
        }

    return (prepare_datasets,)


@app.cell
def _(
    CNNPattern,
    mo,
    np,
    pd,
    prepare_datasets,
    train_and_evaluate,
    ui_epochs,
    ui_lr_values,
    ui_noise,
    ui_patterns,
    ui_run,
    ui_runs,
    ui_samples,
):
    mo.stop(not ui_run.value, mo.md("Click 'Run Experiment' to start training."))
    mo.stop(not ui_patterns.value, mo.md("Please select at least one pattern."))
    mo.stop(not ui_samples.value, mo.md("Please select at least one dataset size."))
    mo.stop(not ui_lr_values.value, mo.md("Please select at least one learning rate."))

    MODEL_TYPES = ["cnn", "mlp", "rnn"]
    MODEL_COLORS = {"cnn": "steelblue", "mlp": "indianred", "rnn": "goldenrod"}

    sweep_sizes = [int(s) for s in ui_samples.value]
    learning_rates = [float(lr) for lr in ui_lr_values.value]
    sweep_patterns = [CNNPattern[name] for name in ui_patterns.value]
    runs_count = ui_runs.value
    val_size = 512
    max_size = max(sweep_sizes)

    results = []  # one row per (pattern, size, lr) containing stats
    histories = []  # save all histories for plotting

    total = (
        len(sweep_patterns)
        * len(sweep_sizes)
        * len(learning_rates)
        * len(MODEL_TYPES)
        * runs_count
    )

    with mo.status.progress_bar(total=total, title="Running Stochastic Sweeps") as _bar:
        for _pattern in sweep_patterns:
            val_sets = prepare_datasets(
                _pattern, val_size, ui_noise.value, seed=999, tag="val"
            )

            for _size in sweep_sizes:
                train_sets = prepare_datasets(
                    _pattern, _size, ui_noise.value, seed=42, tag=str(_size)
                )

                scaled_epochs = max(1, int(ui_epochs.value * (max_size / _size)))

                for _lr in learning_rates:
                    row = {"Pattern": _pattern.name, "Size": _size, "LR": _lr}

                    for _model in MODEL_TYPES:
                        model_run_accs = []

                        # Run multiple times to improve experiment integrity, capture std
                        for _run_idx in range(runs_count):
                            current_seed = 42 + _run_idx
                            _bar.update(
                                increment=1,
                                subtitle=f"{_pattern.name} | size={_size} | {_model} | lr={_lr} | run={_run_idx + 1}/{runs_count}",
                            )
                            hist = train_and_evaluate(
                                train_sets[_model],
                                val_sets[_model],
                                _model,
                                _lr,
                                scaled_epochs,
                                seed=current_seed,
                            )
                            histories.append(
                                {
                                    "Pattern": _pattern.name,
                                    "Size": _size,
                                    "LR": _lr,
                                    "Model": _model,
                                    "Run": _run_idx,
                                    **hist,
                                }
                            )
                            final_acc = hist["val_acc"][-1] if hist["val_acc"] else 0.0
                            model_run_accs.append(final_acc)

                        mean_acc = np.mean(model_run_accs)
                        std_acc = np.std(model_run_accs)

                        row[f"{_model.upper()} Acc"] = f"{mean_acc:.2%} ±{std_acc:.2%}"
                        row[f"{_model}_mean"] = mean_acc
                        row[f"{_model}_std"] = std_acc

                    results.append(row)

    pd.DataFrame(results).to_csv("data/sweep_results.csv", index=False)

    display_results = [
        {
            k: v
            for k, v in r.items()
            if not k.endswith("_mean") and not k.endswith("_std")
        }
        for r in results
    ]
    table = mo.ui.table(display_results, selection=None)

    setup = mo.ui.table(
        {
            "sweep_sizes": sweep_sizes,
            "learning_rates": learning_rates,
            "patterns": [p.name for p in sweep_patterns],
            "runs_per_config": runs_count,
            "val_size": val_size,
            "epochs": ui_epochs.value,
            "feature_noise": ui_noise.value,
        },
        selection=None,
    )
    return MODEL_COLORS, MODEL_TYPES, histories, results, setup, table


@app.cell
def _(histories, mo):
    # For simplicity, only plot the first run
    _options = sorted(
        {f"{h['Pattern']} | size={h['Size']} | lr={h['LR']}" for h in histories}
    )
    ui_history_select = mo.ui.dropdown(
        options=_options,
        value=_options[-1] if _options else None,
        label="Select combination to inspect (only first run is shown)",
    )
    return (ui_history_select,)


@app.cell
def _(MODEL_COLORS, MODEL_TYPES, histories, plt, ui_history_select):
    _parts = ui_history_select.value.split(" | ")
    _pat = _parts[0]
    _size = int(_parts[1].split("=")[1])
    _lr = float(_parts[2].split("=")[1])

    _runs = {
        h["Model"]: h
        for h in histories
        if h["Pattern"] == _pat
        and h["Size"] == _size
        and h["LR"] == _lr
        # Again only for run 0
        and h["Run"] == 0
    }

    fig_history, _axs = plt.subplots(1, 2, figsize=(12, 4))
    _title = f"{_pat} | size={_size} | lr={_lr}"

    for _model in MODEL_TYPES:
        if _model not in _runs:
            continue

        _color = MODEL_COLORS[_model]
        _axs[0].plot(_runs[_model]["loss"], color=_color, label=_model.upper())
        _axs[1].plot(
            _runs[_model]["val_acc"], color=_color, label=_model.upper(), linestyle="--"
        )

    _axs[0].set_title(f"Train Loss — {_title}")
    _axs[0].set_xlabel("Epoch")
    _axs[0].legend()

    _axs[1].set_title(f"Val Accuracy — {_title}")
    _axs[1].set_xlabel("Epoch")
    _axs[1].set_ylim(0, 1.05)
    _axs[1].legend()

    plt.tight_layout()
    return (fig_history,)


@app.cell
def _(MODEL_COLORS, MODEL_TYPES, np, pd, plt, results):
    _df = pd.DataFrame(results)

    _labels = []
    _means = {m: [] for m in MODEL_TYPES}
    _stds = {m: [] for m in MODEL_TYPES}

    _pairs = _df[["Pattern", "Size"]].drop_duplicates()

    for _, _row in _pairs.iterrows():
        _p = _row["Pattern"]
        _s = _row["Size"]
        _labels.append(f"{_p} – {_s}")

        _subset = _df[(_df["Pattern"] == _p) & (_df["Size"] == _s)]

        for _m in MODEL_TYPES:
            # which LR had the best mean for this model?
            _best_idx = _subset[f"{_m}_mean"].idxmax()
            _best_row = _subset.loc[_best_idx]

            _means[_m].append(_best_row[f"{_m}_mean"])
            _stds[_m].append(_best_row[f"{_m}_std"])

    _n = len(_labels)
    _x = np.arange(_n)
    _n_models = len(MODEL_TYPES)
    _width = 0.8 / _n_models  # total bar group width = 0.8, split evenly

    fig_bars, _ax = plt.subplots(figsize=(max(8, _n * 1.4), 5))

    for _i, _model in enumerate(MODEL_TYPES):
        _offset = (_i - _n_models / 2 + 0.5) * _width
        _bars = _ax.bar(
            _x + _offset,
            _means[_model],
            yerr=_stds[_model],
            capsize=3,
            width=_width,
            label=_model.upper(),
            color=MODEL_COLORS[_model],
            edgecolor="white",
            linewidth=0.5,
        )

        for _rect, _acc in zip(_bars, _means[_model]):
            _ax.text(
                _rect.get_x() + _rect.get_width() / 2,
                _rect.get_height() + 0.02,
                f"{_acc:.0%}",
                ha="center",
                va="bottom",
                fontsize=7,
                color="#333",
            )

    _ax.set_xticks(_x)
    _ax.set_xticklabels(_labels, rotation=30, ha="right", fontsize=9)
    _ax.set_ylabel("Best Mean Val Acc. ± Std")
    _ax.set_ylim(0, 1.15)
    _ax.set_title(
        "Best model accuracy per dataset variant & size (with standard deviation)"
    )
    _ax.legend(title="Model")
    _ax.grid(axis="y", color="lightgray", linewidth=0.5)
    _ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return (fig_bars,)


@app.cell
def _(MODEL_TYPES, mo, pd, results):
    _df = pd.DataFrame(results)
    _best_rows = []

    # Per pattern, per model, save the best performing LR based on the mean of accuracy
    for _pat in _df["Pattern"].unique():
        for _model in MODEL_TYPES:
            _best = (
                _df[_df["Pattern"] == _pat]
                .sort_values(f"{_model}_mean", ascending=False)
                .iloc[0]
            )

            _best_rows.append(
                {
                    "Pattern": _pat,
                    "Model": _model.upper(),
                    "Best LR": _best["LR"],
                    "Best Mean ± Std": f"{_best[f'{_model}_mean']:.2%} ±{_best[f'{_model}_std']:.2%}",
                }
            )

    mo.vstack(
        [
            mo.md("### Best Learning Rate results per Model & Pattern"),
            mo.ui.table(_best_rows, selection=None),
        ]
    )
    return


@app.cell
def _(fig_bars, fig_history, mo, setup, table, ui_history_select):
    mo.vstack(
        [
            mo.md("### Training Histories (all models combined)"),
            ui_history_select,
            fig_history,
            mo.md("### Best Accuracy per Dataset Variant & Size"),
            fig_bars,
            mo.md("### Detailed Results"),
            table,
            mo.md("### Experimental Set-up"),
            setup,
            mo.md("_Results saved to `data/sweep_results.csv`_"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"""
    ## Transformation from RNN
    https://pyts.readthedocs.io/en/stable/modules/image.html
    """)
    return


@app.cell
def _(np):
    from pyts.image import GramianAngularField, MarkovTransitionField, RecurrencePlot

    from data_generation.rnn_gen import generate_rnn_dataset

    # Dataset initialization
    dataset = generate_rnn_dataset(num_samples=1, save_path="data/rnn_test_raw.pt")
    threshold = 5.0

    X_raw = np.array([item[0] for item in dataset])

    # Wang 2015
    gaf = GramianAngularField()
    X_gaf = gaf.fit_transform(X_raw)

    mtf = MarkovTransitionField(n_bins=8)
    X_mtf = mtf.fit_transform(X_raw)

    # Hatami 2017
    rp = RecurrencePlot()
    X_rp = rp.fit_transform(X_raw)
    return X_gaf, X_mtf, X_rp, generate_rnn_dataset


@app.cell
def _(X_gaf, X_mtf, X_rp, plt):

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))

    # Plot a Class 0 (below threshold)
    axes[0].imshow(X_gaf[0], cmap="viridis", origin="lower")
    axes[0].set_title("GAF")

    axes[1].imshow(X_mtf[0], cmap="viridis", origin="lower")
    axes[1].set_title("MTF")

    axes[2].imshow(X_rp[0], cmap="viridis", origin="lower")
    axes[2].set_title("RP")

    plt.show()
    return


@app.cell
def _(generate_rnn_dataset):
    generate_rnn_dataset(num_samples=10, save_path="data/rnn_test_raw.pt")
    return


@app.cell
def _(plt, translate_cnn_dataset):
    def showGaf():
        rnn_dataset_translated = translate_cnn_dataset(
            "data/rnn_test_raw.pt", "data/rnn_converted_hatami.pt", seqMode="hatami"
        )
        class_0, class_1 = [], []
        for x, y in rnn_dataset_translated:
            if y == 0:
                class_0.append(x)
            else:
                class_1.append(x)

        _, _axes_gaf = plt.subplots(1, 2, figsize=(12, 12))

        # Plot a Class 0 (below threshold)
        _axes_gaf[0].imshow(class_0[0].squeeze(), cmap="viridis", origin="lower")
        _axes_gaf[0].set_title("GAF of Class 0")

        _axes_gaf[1].imshow(class_1[0].squeeze(), cmap="viridis", origin="lower")
        _axes_gaf[1].set_title("GAF of Class 1")

        plt.show()

    showGaf()
    return


@app.cell
def _(plt, translate_cnn_dataset):
    def showWang():
        rnn_dataset_translated = translate_cnn_dataset(
            "data/rnn_test_raw.pt", "data/rnn_converted_wang.pt", seqMode="wang"
        )

        class_0, class_1 = [], []
        for x, y in rnn_dataset_translated:
            if y == 0:
                class_0.append(x)
            else:
                class_1.append(x)

        _, _axes_mtf = plt.subplots(1, 2, figsize=(12, 12))

        _axes_mtf[0].imshow(class_0[0][1], cmap="viridis", origin="lower")
        _axes_mtf[0].set_title("MTF of Class 0")

        _axes_mtf[1].imshow(class_1[0][1], cmap="viridis", origin="lower")
        _axes_mtf[1].set_title("MTF of Class 1")

        plt.show()

        _, _axes_gaf = plt.subplots(1, 2, figsize=(12, 12))

        _axes_gaf[0].imshow(class_0[0][0], cmap="viridis", origin="lower")
        _axes_gaf[0].set_title("GAF of Class 0")

        _axes_gaf[1].imshow(class_1[0][0], cmap="viridis", origin="lower")
        _axes_gaf[1].set_title("GAF of Class 1")

        plt.show()

    showWang()
    return


@app.cell
def _(mo):
    rnn_ui_samples = mo.ui.multiselect(
        options=["128", "256", "512", "1024", "2048"],
        value=["256", "512"],
        label="Dataset Sizes (Sweep)",
    )
    rnn_ui_epochs = mo.ui.slider(
        start=1, stop=100, step=1, value=20, label="Training Epochs"
    )
    rnn_ui_lr_values = mo.ui.multiselect(
        options=["0.0001", "0.001", "0.01", "0.1"],
        value=["0.001", "0.01"],
        label="Learning Rates to Sweep",
    )
    rnn_ui_run = mo.ui.run_button(label="Run RNN to CNN Experiment")

    mo.vstack(
        [
            mo.md("### Global Experiment Controls"),
            rnn_ui_samples,
            rnn_ui_epochs,
            rnn_ui_lr_values,
            rnn_ui_run,
        ]
    )
    return rnn_ui_epochs, rnn_ui_lr_values, rnn_ui_run, rnn_ui_samples


@app.cell
def _(
    generate_rnn_dataset,
    mo,
    rnn_ui_epochs,
    rnn_ui_lr_values,
    rnn_ui_run,
    rnn_ui_samples,
    train_and_evaluate,
    translate_cnn_dataset,
    translate_rnn_dataset,
    ui_noise,
):
    mo.stop(not rnn_ui_run.value, mo.md("Click 'Run Experiment' to start training."))
    mo.stop(not rnn_ui_samples.value, mo.md("Please select at least one dataset size."))
    mo.stop(
        not rnn_ui_lr_values.value, mo.md("Please select at least one learning rate.")
    )

    rnn_MODEL_TYPES = ["cnn_wang", "rnn"]
    rnn_MODEL_COLORS = {"cnn_wang": "steelblue", "rnn": "goldenrod"}

    rnn_sweep_sizes = [int(s) for s in rnn_ui_samples.value]
    rnn_learning_rates = [float(lr) for lr in rnn_ui_lr_values.value]
    rnn_val_size = 512
    rnn_max_size = max(rnn_sweep_sizes)

    rnn_results = []
    rnn_histories = []

    def rnn_prepare_dataset_rnn(num_samples, seed, tag):
        raw_path = f"data/rnn_experiment_{tag}_raw.pt"

        generate_rnn_dataset(
            num_samples=num_samples,
            save_path=raw_path,
            seed=seed,
        )

        return {
            "cnn_wang": translate_cnn_dataset(
                raw_path, raw_path.replace("_raw", "_cnn"), seqMode="wang"
            ),
            "rnn": translate_rnn_dataset(raw_path, raw_path.replace("_raw", "_rnn")),
        }

    rnn_total_steps = (
        len(rnn_sweep_sizes) * len(rnn_learning_rates) * len(rnn_MODEL_TYPES)
    )

    with mo.status.progress_bar(
        total=rnn_total_steps, title="Running RNN Sweeps"
    ) as _bar:
        rnn_val_sets = rnn_prepare_dataset_rnn(rnn_val_size, seed=999, tag="test")

        for _size in rnn_sweep_sizes:
            rnn_train_sets = rnn_prepare_dataset_rnn(_size, seed=42, tag=str(_size))
            rnn_scaled_epochs = max(
                1, int(rnn_ui_epochs.value * (rnn_max_size / _size))
            )

            for _lr in rnn_learning_rates:
                rnn_row = {"Size": _size, "LR": _lr}

                for _model in rnn_MODEL_TYPES:
                    _bar.update(
                        increment=1,
                        subtitle=f" size={_size} | {_model} | lr={_lr}",
                    )
                    rnn_hist = train_and_evaluate(
                        rnn_train_sets[_model],
                        rnn_val_sets[_model],
                        _model,
                        _lr,
                        rnn_scaled_epochs,
                        seed=42,  # Default seed for RNN run, could easily wrap in loop here too if wanted!
                    )

                    rnn_histories.append(
                        {
                            "Pattern": "RNN_Task",
                            "Size": _size,
                            "LR": _lr,
                            "Model": _model,
                            **rnn_hist,
                        }
                    )

                    rnn_final_acc = (
                        rnn_hist["val_acc"][-1] if rnn_hist["val_acc"] else 0.0
                    )
                    rnn_row[f"{_model.upper()} Acc"] = f"{rnn_final_acc:.2%}"
                    rnn_row[f"{_model}_raw"] = rnn_final_acc

                rnn_results.append(rnn_row)

    rnn_table = mo.ui.table(rnn_results, selection=None)
    rnn_setup = mo.ui.table(
        {
            "sweep_sizes": rnn_sweep_sizes,
            "learning_rates": rnn_learning_rates,
            "val_size": rnn_val_size,
            "epochs": rnn_ui_epochs.value,
            "feature_noise": ui_noise.value,
        },
        selection=None,
    )
    return (rnn_table,)


@app.cell
def _(rnn_table):
    rnn_table
    return


if __name__ == "__main__":
    app.run()
