import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell
def _():
    import sys
    import time
    from pathlib import Path

    import lightning as L
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    repo_root = Path(__file__).resolve().parents[1]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    from config import config
    from data_generation.cnn_gen import CNNPattern, generate_cnn_dataset
    from models.cnn import CNN
    from models.mlp import MLP
    from translation.to_cnn import translate_cnn_dataset
    from translation.to_mlp_example import translate_mlp_example_dataset

    return (
        CNN,
        CNNPattern,
        DataLoader,
        L,
        MLP,
        config,
        generate_cnn_dataset,
        mo,
        np,
        plt,
        torch,
        translate_cnn_dataset,
        translate_mlp_example_dataset,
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
        # Change 1: Set subplots to 1 row and 2 columns
        fig, axs = plt.subplots(1, 2, figsize=(6, 3))

        plot_configs = [(0, "Blues", "Class 0"), (1, "Oranges", "Class 1")]

        for idx, (cls_id, cmap, title) in enumerate(plot_configs):
            # Grab the first image available for this class
            imgs = [s[0].view(side, side).numpy() for s in samples if s[1] == cls_id]

            if imgs:
                img = imgs[0]
                # Change 2: Use 1D indexing for the axes
                ax = axs[idx]
                ax.imshow(img, cmap=cmap, interpolation="nearest")
                ax.axis("off")

                fig.suptitle(
                    f"Visualizing {name} in an 8x8 image. The bright areas are the active lines.",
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


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"""
    ## 2. Pattern Visualization
    The figures below visualize the various patterns. These procedurally generated patterns form the problem archetype datasets. In the subheadings below, the reasoning behind each pattern is explained.

    ### Horizontal & Vertical lines
    Most basic example that exploits translation invariance in classification by a CNN. The line can be located anywhere within the 8x8 grid. Furthermore, the spatial awareness of CNNs is tested with the spatial relationship of a line.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(visualize_pattern("Horizontal & Vertical lines", CNNPattern.HV_LINES))
    return


@app.cell
def _(mo):
    mo.md(f"""
    #### Missing Blocks
    To make it more difficult for RNNs to recognize subsequent blocks, middle block(s) can be hidden to randomize the offset between blocks.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Horizontal & Vertical lines with missing blocks",
            CNNPattern.HV_LINES_MISSING,
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"""
    #### Randomized
    To make it even more difficult for RNNs and to exploit the spatial awareness, blocks are randomly shifted by one (either up/down for the horizontal version, or left/right for the vertical one). This way, the offsets are randomized even further.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Horizontal & Vertical lines with positional shifts",
            CNNPattern.HV_LINES_RANDOMIZED,
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"""
    #### Missing & Randomized
    Combines both the missing blocks and randomized shifts to maximize irregularity in the horizontal/vertical lines.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Horizontal & Vertical lines with positional shifts & missing middle blocks",
            CNNPattern.HV_LINES_MISSING_RANDOMIZED,
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"""
    ### Slanted Lines
    When the 8x8 image is converted to a 64 dimensional feature vector, the horizontal line class will have subsequent blocks, while the vertical one will have ~8 blocks between. To avoid patterns that a RNN could recognize, slanted lines are used (either up or down). This way, the offsets don't dramatically differ between classes.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(visualize_pattern("Slanted lines", CNNPattern.SLANTED))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"""
    #### Missing Blocks
    Just like the horizontal/vertical version, blocks are sometimes skipped to scramble the offsets even more.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Slanted lines with missing blocks", CNNPattern.SLANTED_MISSING
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"""
    #### Randomized
    To make it even more difficult for spatial awareness, slanted lines are also randomly shifted.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Slanted lines with randomized horizontal shifts",
            CNNPattern.SLANTED_RANDOMIZED,
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"""
    #### Missing & Randomized
    Combines missing blocks and randomized shifts for slanted lines.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Slanted lines with randomized horizontal shifts & missing middle pixels",
            CNNPattern.SLANTED_MISSING_RANDOMIZED,
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"""
    Figures above show the active lines. These lines are the patterns that the CNN is supposed to recognize.
    """)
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

    pattern_names = [p.name for p in CNNPattern]

    ui_patterns = mo.ui.multiselect(
        options=pattern_names,
        value=[CNNPattern.HV_LINES.name, CNNPattern.SLANTED.name],
        label="Patterns to Sweep",
    )

    ui_run = mo.ui.run_button(label="Run Experiment")
    controls = mo.vstack(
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
    controls
    return ui_epochs, ui_lr, ui_noise, ui_patterns, ui_run, ui_samples


@app.cell
def _(CNN, DataLoader, L, MLP, torch):
    def train_and_evaluate(
        train_data, val_data, model_type, input_dim, epochs, lr, seed=42
    ):
        L.seed_everything(seed, workers=True)

        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

        if model_type == "cnn":
            model = CNN(
                learning_rate=lr, weight_decay=1e-5, in_channels=1, num_classes=1
            )
        else:
            model = MLP(
                input_dim=input_dim,
                hidden_dims=[32, 32],
                learning_rate=lr,
                weight_decay=1e-5,
                dropout=0.1,
            )

        class HistoryCallback(L.Callback):
            def __init__(self):
                self.history = {"loss": [], "val_acc": []}

            def on_train_epoch_end(self, trainer, pl_module):
                self.history["loss"].append(
                    trainer.callback_metrics.get("train_loss", torch.tensor(0.0)).item()
                )

            def on_validation_epoch_end(self, trainer, pl_module):
                if not trainer.sanity_checking:
                    self.history["val_acc"].append(
                        trainer.callback_metrics.get(
                            "val_metric", torch.tensor(0.0)
                        ).item()
                    )

        history_cb = HistoryCallback()

        trainer = L.Trainer(
            max_epochs=epochs,
            accelerator="cpu",
            devices=1,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            logger=False,
            callbacks=[history_cb],
        )

        trainer.fit(model, train_loader, val_loader)
        return history_cb.history

    return (train_and_evaluate,)


@app.cell
def _(
    CNNPattern,
    config,
    generate_cnn_dataset,
    mo,
    plt,
    train_and_evaluate,
    translate_cnn_dataset,
    translate_mlp_example_dataset,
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

    results = []
    histories = []
    sweep_sizes = [int(s) for s in ui_samples.value]
    patterns = [CNNPattern[name] for name in ui_patterns.value]

    total_runs = len(patterns) * len(sweep_sizes)

    # Bigger validation set since 80/20 split would not work well with small datasets (e.g. 128)
    val_size = 512
    max_size = max(sweep_sizes) if sweep_sizes else 1

    with mo.status.progress_bar(total=total_runs, title="Running Sweeps") as _bar:
        for _p in patterns:
            val_raw_path = f"data/cnn_{_p.name.lower()}_val_raw.pt"
            val_cnn_path = f"data/cnn_{_p.name.lower()}_val_cnn.pt"
            val_mlp_path = f"data/cnn_{_p.name.lower()}_val_mlp.pt"

            generate_cnn_dataset(
                num_samples=val_size,
                save_path=val_raw_path,
                n=config.data.input_dim,
                noise_std=ui_noise.value,
                pattern=_p,
                seed=999,
            )
            cnn_val = translate_cnn_dataset(val_raw_path, val_cnn_path)
            mlp_val = translate_mlp_example_dataset(val_raw_path, val_mlp_path)

            for _s in sweep_sizes:
                _bar.update(subtitle=f"Pattern: {_p.name}, Size: {_s}")
                raw_path = f"data/cnn_{_p.name.lower()}_{_s}_raw.pt"
                cnn_path = f"data/cnn_{_p.name.lower()}_{_s}_cnn.pt"
                mlp_path = f"data/cnn_{_p.name.lower()}_{_s}_mlp.pt"

                generate_cnn_dataset(
                    num_samples=_s,
                    save_path=raw_path,
                    n=config.data.input_dim,
                    noise_std=ui_noise.value,
                    pattern=_p,
                    seed=42,
                )

                cnn_train = translate_cnn_dataset(raw_path, cnn_path)
                mlp_train = translate_mlp_example_dataset(raw_path, mlp_path)

                # Scale epochs based on dataset size relative to the maximum sweep size, so # epochs is for the largest dataset
                # This way, models get to see the samples an equal amount of times for each dataset size variation
                scaled_epochs = max(1, int(ui_epochs.value * (max_size / _s)))

                cnn_hist = train_and_evaluate(
                    cnn_train,
                    cnn_val,
                    "cnn",
                    config.data.input_dim,
                    scaled_epochs,
                    ui_lr.value,
                )
                mlp_hist = train_and_evaluate(
                    mlp_train,
                    mlp_val,
                    "mlp",
                    config.data.input_dim,
                    scaled_epochs,
                    ui_lr.value,
                )

                results.append(
                    {
                        "Pattern": _p.name,
                        "Size": _s,
                        "CNN Acc": f"{cnn_hist['val_acc'][-1]:.2%}",
                        "MLP Acc": f"{mlp_hist['val_acc'][-1]:.2%}",
                        "cnn_raw": cnn_hist["val_acc"][-1],
                        "mlp_raw": mlp_hist["val_acc"][-1],
                    }
                )
                histories.append(
                    {
                        "Pattern": _p.name,
                        "Size": _s,
                        "cnn": cnn_hist,
                        "mlp": mlp_hist,
                    }
                )
                _bar.update(increment=1)

    fig_size, axs_size = plt.subplots(
        1, len(patterns), figsize=(5 * len(patterns), 4), squeeze=False
    )

    for _idx, _p in enumerate(patterns):
        pattern_results = [r for r in results if r["Pattern"] == _p.name]
        _sizes_plot = [r["Size"] for r in pattern_results]
        cnn_accs = [r["cnn_raw"] for r in pattern_results]
        mlp_accs = [r["mlp_raw"] for r in pattern_results]

        axs_size[0, _idx].plot(
            _sizes_plot, cnn_accs, marker="o", label="CNN", color="steelblue"
        )
        axs_size[0, _idx].plot(
            _sizes_plot, mlp_accs, marker="s", label="MLP", color="indianred"
        )
        axs_size[0, _idx].set_title(f"{_p.name}\nAccuracy vs Size")
        axs_size[0, _idx].set_xlabel("Dataset Size")
        axs_size[0, _idx].set_ylabel("Accuracy")
        axs_size[0, _idx].set_ylim(0, 1.05)
        axs_size[0, _idx].legend()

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
    selected = ui_history_select.value
    pattern_name = selected.split(" (Size ")[0]
    selected_size = int(selected.split(" (Size ")[1][:-1])

    h_data = next(
        h
        for h in histories
        if h["Pattern"] == pattern_name and h["Size"] == selected_size
    )

    fig_history, axs = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    axs[0].plot(h_data["cnn"]["loss"], label="CNN Loss", color="steelblue")
    axs[0].plot(h_data["mlp"]["loss"], label="MLP Loss", color="indianred")
    axs[0].set_title(f"{pattern_name} - Loss (Size {selected_size})")
    axs[0].set_xlabel("Epoch")
    axs[0].legend()

    # Accuracy
    axs[1].plot(
        h_data["cnn"]["val_acc"],
        label="CNN Val Acc",
        color="steelblue",
        linestyle="--",
    )
    axs[1].plot(
        h_data["mlp"]["val_acc"],
        label="MLP Val Acc",
        color="indianred",
        linestyle="--",
    )
    axs[1].set_title(f"{pattern_name} - Val Accuracy (Size {selected_size})")
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylim(0, 1.05)
    axs[1].legend()
    fig_history
    return (fig_history,)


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


@app.cell
def _(mo, np, plt, results):
    patterns_list = list(dict.fromkeys(r["Pattern"] for r in results))
    sizes_list = sorted(list(dict.fromkeys(r["Size"] for r in results)))

    x_pos = np.arange(len(patterns_list))
    n_sizes = len(sizes_list)
    bar_width = 0.8 / n_sizes

    fig_gap, ax_gap = plt.subplots(figsize=(max(10, len(patterns_list) * 1.5), 5))

    for s_idx, s_val in enumerate(sizes_list):
        gaps = []
        for p_name in patterns_list:
            entry = next(
                (r for r in results if r["Pattern"] == p_name and r["Size"] == s_val),
                None,
            )
            gaps.append((entry["cnn_raw"] - entry["mlp_raw"]) * 100 if entry else 0)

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


if __name__ == "__main__":
    app.run()
