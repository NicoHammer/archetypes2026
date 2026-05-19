import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell
def _():
    import datetime
    import glob
    import pickle
    import sys
    from pathlib import Path

    import lightning as L
    import marimo as mo
    import matplotlib.pyplot as plt

    # Improve resolution for Figma poster
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    import numpy as np
    import pandas as pd
    import torch
    from joblib import Parallel, delayed
    from torch.utils.data import DataLoader

    try:
        import torch_geometric
        from torch_geometric.loader import DataLoader as PyGDataLoader

        torch.serialization.add_safe_globals([torch_geometric.data.data.Data])
    except ImportError:
        pass

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from config import config
    from data_generation.cnn_gen import CNNPattern, generate_cnn_dataset
    from models.cnn import CNN
    from models.gcn import GCN
    from models.mlp import MLP
    from models.rnn import RNN
    from models.transformer import Transformer
    from translation.to_cnn import translate_cnn_dataset
    from translation.to_gcn import translate_gcn_dataset
    from translation.to_mlp_example import translate_mlp_example_dataset
    from translation.to_rnn import translate_rnn_dataset
    from translation.to_transformer import translate_transformer_dataset

    return (
        CNN,
        CNNPattern,
        DataLoader,
        GCN,
        L,
        MLP,
        Parallel,
        PyGDataLoader,
        RNN,
        Transformer,
        config,
        datetime,
        delayed,
        generate_cnn_dataset,
        glob,
        mo,
        np,
        pd,
        pickle,
        plt,
        torch,
        translate_cnn_dataset,
        translate_gcn_dataset,
        translate_mlp_example_dataset,
        translate_rnn_dataset,
        translate_transformer_dataset,
    )


@app.cell
def _(config, generate_cnn_dataset, np, plt, ui_noise):
    def visualize_pattern(name, pattern, distraction=False):
        samples = generate_cnn_dataset(
            num_samples=5,
            save_path="data/_viz_tmp.pt",
            n=config.data.input_dim,
            noise_std=ui_noise.value,
            pattern=pattern,
            brightness=10.0,
            seed=700,
            distraction=distraction,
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
    # Problem Archetype Competition

    ## Pattern Visualization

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
    ### Diagonal Lines

    When the 8×8 image is flattened to a 64-dimensional vector, a horizontal line
    produces consecutive active pixels while a vertical line produces pixels spaced
    ~8 apart. An RNN could potentially exploit these consistent offsets. Diagonal lines
    (diagonal up or diagonal down) equalise the inter-pixel spacing between the two
    classes, removing that shortcut and making the task fairer across architectures.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(visualize_pattern("Diagonal lines", CNNPattern.DIAGONAL))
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
        visualize_pattern(
            "Diagonal lines – missing blocks", CNNPattern.DIAGONAL_MISSING
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Randomized

    Diagonal lines with an additional random horizontal shift applied to each block.
    This further decorrelates spatial position from class identity.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Diagonal lines – randomized shifts", CNNPattern.DIAGONAL_RANDOMIZED
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Missing & Randomized

    The hardest diagonal variant: both blocks are dropped and positions are randomised.
    Intended to stress-test whether any architecture can still extract the diagonal
    orientation signal when the data is maximally irregular.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Diagonal lines – shifts & missing blocks",
            CNNPattern.DIAGONAL_MISSING_RANDOMIZED,
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Distraction pixels
    Adds 1 to 4 distracting pixels with the same brightness as the actual patterns.
    The pixels are randomly placed uniformly over the grid, excluding the actual pattern pixels.
    Both distracted and clean variants are swept in the experiment.
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Horizontal & Vertical lines, with distraction pixels placed within the 8x8 grid.",
            CNNPattern.HV_LINES,
            True,
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Comparison between HV & Diagonal

    Number of locations:
    - HV: 40 locations
    - Diagonal: 25 locations

    Fixed offsets (6 vs 8) in diagonal lines

    Fixed offsets over a range are easily spotted, combined with lower amount of locations. Therefore, RNNs can detect diagonal lines more easily.

    #### How to improve?
    - Go back to classical shapes of 3x3 to exploit the convolutional kernels in CNNs. However, less locations due to 3x3 grid size.

    - Introduce pixels to distract. RNNs will pick those up, while CNNs will skip over them due to the convolutional kernels.
    - Go from lines of 4 to lines of 3, increasing the amount of locations

    **TODO add results from experiment with # of epochs needed to gain accuracy**
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3. Training & Evaluation
    """)
    return


@app.cell
def _(mo):
    # Necesary to save & load histories of experiments
    # since those come from different sources
    get_histories, set_histories = mo.state([])
    return get_histories, set_histories


@app.cell
def _(glob, mo):
    # List available saved runs
    saved = sorted(glob.glob("data/experiment_*.pkl"))
    ui_load = mo.ui.dropdown(
        options=["(none)"] + saved,
        value="(none)",
        label="Load saved experiment",
    )
    ui_load
    return (ui_load,)


@app.cell
def _(CNNPattern, mo):
    ui_patterns = mo.ui.multiselect(
        options=[p.name for p in CNNPattern],
        value=[CNNPattern.HV_LINES.name, CNNPattern.DIAGONAL.name],
        label="Patterns to Sweep",
    )
    ui_samples = mo.ui.multiselect(
        options=["128", "256", "512", "1024", "2048"],
        value=["256", "512"],
        label="Dataset Sizes (Sweep)",
    )
    ui_distraction = mo.ui.multiselect(
        options=["False", "True"],
        value=["False", "True"],
        label="Distraction Variants",
    )
    ui_noise = mo.ui.slider(
        start=0.0, stop=1.0, step=0.05, value=0.15, label="Feature Noise (Std)"
    )
    ui_epochs = mo.ui.slider(
        start=1, stop=200, step=1, value=20, label="Training Epochs"
    )
    ui_lr_values = mo.ui.multiselect(
        options=["0.0001", "0.001", "0.01", "0.1"],
        value=["0.001", "0.01"],
        label="Learning Rates to Sweep",
    )
    ui_runs = mo.ui.slider(
        start=1, stop=10, step=1, value=3, label="Independent Runs per Config"
    )

    ui_n_jobs = mo.ui.slider(
        start=1, stop=10, step=1, value=6, label="Parallel Workers"
    )

    ui_run = mo.ui.run_button(label="Run Experiment")

    mo.vstack(
        [
            mo.md("### Global Settings for the experiment"),
            ui_patterns,
            ui_samples,
            ui_distraction,
            ui_noise,
            ui_epochs,
            ui_lr_values,
            ui_runs,
            ui_n_jobs,
            ui_run,
        ]
    )
    return (
        ui_distraction,
        ui_epochs,
        ui_lr_values,
        ui_n_jobs,
        ui_noise,
        ui_patterns,
        ui_run,
        ui_runs,
        ui_samples,
    )


@app.cell
def _(CNN, GCN, MLP, RNN, Transformer, config, plt):
    # Currently supported models
    MODEL_TYPES = ["cnn", "mlp", "rnn", "gcn", "transformer"]

    # So we can easily switch later
    cmap = plt.colormaps["Set2"]

    MODEL_COLORS = {
        "mlp": cmap(0),
        "cnn": cmap(1),
        "rnn": cmap(2),
        "gcn": cmap(3),
        "transformer": cmap(4),
    }

    def build_model(model_type, input_dim, lr):
        if model_type == "cnn":
            return CNN(
                learning_rate=lr, weight_decay=1e-5, in_channels=1, num_classes=1
            )
        if model_type == "gcn":
            return GCN(
                node_dim=1,
                hidden_dims=config.gcn.hidden_dims,
                dropout=config.gcn.dropout,
                learning_rate=lr,
                weight_decay=config.training.weight_decay,
            )
        if model_type == "transformer":
            _t = config.transformer
            _model = Transformer(
                input_dim=input_dim,
                n_tokens=_t.n_tokens,
                d_model=_t.d_model,
                n_heads=_t.n_heads,
                n_layers=_t.n_layers,
                dim_feedforward=_t.dim_feedforward,
                learning_rate=lr,
                weight_decay=config.training.weight_decay,
            )
        if model_type == "rnn":
            return RNN(
                input_dim=input_dim,
                hidden_dim=config.rnn.hidden_dim,
                num_layers=config.rnn.num_layers,
                learning_rate=lr,
                weight_decay=config.training.weight_decay,
                dropout=config.rnn.dropout,
            )
        return MLP(
            input_dim=input_dim,
            hidden_dims=config.mlp.hidden_dims,
            learning_rate=lr,
            weight_decay=config.training.weight_decay,
            dropout=config.mlp.dropout,
        )

    return MODEL_COLORS, MODEL_TYPES, build_model


@app.cell
def _(DataLoader, L, PyGDataLoader, build_model, config, pd):
    def train_and_evaluate(
        train_data, val_data, test_data, model_type, lr, epochs, run_name, seed=42
    ):
        L.seed_everything(seed, workers=True)

        LoaderClass = PyGDataLoader if model_type == "gcn" else DataLoader
        train_loader = LoaderClass(train_data, batch_size=32, shuffle=True)
        val_loader = LoaderClass(val_data, batch_size=32, shuffle=False)
        test_loader = LoaderClass(test_data, batch_size=32, shuffle=False)

        model = build_model(model_type, config.data.input_dim, lr)

        logger = L.pytorch.loggers.CSVLogger(save_dir="logs", name=run_name)

        early_stop = L.pytorch.callbacks.EarlyStopping(
            monitor="val_metric",
            patience=40,
            mode="max",
            verbose=False,
        )

        checkpoint_callback = L.pytorch.callbacks.ModelCheckpoint(
            dirpath=f"checkpoints/{logger.name}",
            filename="best",
            monitor="val_metric",
            mode="max",
            save_top_k=1,
        )

        trainer = L.Trainer(
            max_epochs=epochs,
            accelerator="auto",
            devices=1,
            enable_checkpointing=True,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            logger=logger,
            callbacks=[early_stop, checkpoint_callback],
        )
        trainer.fit(model, train_loader, val_loader)

        test_res = trainer.test(
            ckpt_path=checkpoint_callback.best_model_path,
            dataloaders=test_loader,
            verbose=False,
        )
        test_acc = test_res[0]["test_metric"]

        metrics = pd.read_csv(f"{logger.log_dir}/metrics.csv")

        loss_list = metrics["train_loss"].dropna().tolist()
        val_acc_list = metrics["val_metric"].dropna().tolist()

        return {
            "loss": loss_list,
            "val_acc": val_acc_list,
            "test_acc": test_acc,
        }

    return (train_and_evaluate,)


@app.cell
def _(
    config,
    generate_cnn_dataset,
    translate_cnn_dataset,
    translate_gcn_dataset,
    translate_mlp_example_dataset,
    translate_rnn_dataset,
    translate_transformer_dataset,
):
    def prepare_datasets(pattern, num_samples, noise_std, seed, tag, distraction):
        raw = f"data/cnn_{pattern.name.lower()}_{tag}_raw.pt"

        generate_cnn_dataset(
            num_samples=num_samples,
            save_path=raw,
            n=config.data.input_dim,
            noise_std=noise_std,
            pattern=pattern,
            seed=seed,
            distraction=distraction,
        )

        return {
            "cnn": translate_cnn_dataset(raw, raw.replace("_raw", "_cnn")),
            "mlp": translate_mlp_example_dataset(raw, raw.replace("_raw", "_mlp")),
            "rnn": translate_rnn_dataset(raw, raw.replace("_raw", "_rnn")),
            "gcn": translate_gcn_dataset(raw, raw.replace("_raw", "_gcn")),
            "transformer": translate_transformer_dataset(
                raw, raw.replace("_raw", "_transformer")
            ),
        }

    return (prepare_datasets,)


@app.cell
def _(MODEL_TYPES, np, pd):
    # Disclaimer: generative AI was used to set-up this data aggregation
    # Prompt: data structure + "How can I aggregate these experiment results into a single table?"
    def aggregate_results(histories):
        if not histories:
            return []

        _df_hist = pd.DataFrame(histories)
        _results = []

        for (_pat, _size_key, _lr, _distraction), _grp in _df_hist.groupby(
            ["Pattern", "Size", "LR", "Distraction"]
        ):
            _row = {
                "Pattern": _pat,
                "Size": _size_key,
                "LR": _lr,
                "Distraction": _distraction,
            }
            for _model in MODEL_TYPES:
                _model_grp = _grp[_grp["Model"] == _model]

                # Validation stats
                _accs = [
                    h["val_acc"][-1]
                    for h in _model_grp.to_dict("records")
                    if h["val_acc"]
                ]
                _mean_acc = np.mean(_accs) if _accs else 0.0
                _std_acc = np.std(_accs) if _accs else 0.0
                _row[f"{_model.upper()} Val Acc"] = f"{_mean_acc:.2%} ±{_std_acc:.2%}"
                _row[f"{_model}_mean"] = _mean_acc
                _row[f"{_model}_std"] = _std_acc

                # Test stats
                _test_accs = [
                    h.get("test_acc", 0.0) for h in _model_grp.to_dict("records")
                ]
                _mean_test = np.mean(_test_accs) if _test_accs else 0.0
                _std_test = np.std(_test_accs) if _test_accs else 0.0
                _row[f"{_model.upper()} Test Acc"] = (
                    f"{_mean_test:.2%} ±{_std_test:.2%}"
                )
                _row[f"{_model}_test_mean"] = _mean_test
                _row[f"{_model}_test_std"] = _std_test

            _results.append(_row)
        return _results

    return (aggregate_results,)


@app.cell
def _(
    CNNPattern,
    MODEL_TYPES,
    Parallel,
    aggregate_results,
    datetime,
    delayed,
    mo,
    pickle,
    prepare_datasets,
    set_histories,
    torch,
    train_and_evaluate,
    ui_distraction,
    ui_epochs,
    ui_lr_values,
    ui_n_jobs,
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
    mo.stop(
        not ui_distraction.value,
        mo.md("Please select at least one distraction variant."),
    )

    sweep_sizes = [int(s) for s in ui_samples.value]
    learning_rates = [float(lr) for _ui_lr in ui_lr_values.value for lr in [_ui_lr]]
    sweep_patterns = [CNNPattern[name] for name in ui_patterns.value]
    distraction_sweep = [v == "True" for v in ui_distraction.value]
    runs_count = ui_runs.value
    val_size = 512
    epochs = ui_epochs.value
    noise = ui_noise.value
    n_jobs = ui_n_jobs.value

    _all_dataset_paths = {}

    for _run_idx in range(runs_count):
        train_seed = 42 + _run_idx
        val_seed = 42 + _run_idx + 999
        test_seed = 42 + _run_idx + 9999

        for _distraction in distraction_sweep:
            _distraction_tag = "distraction" if _distraction else "clean"
            for _pattern in sweep_patterns:
                _val_sets = prepare_datasets(
                    _pattern,
                    val_size,
                    noise,
                    seed=val_seed,
                    tag=f"val_{_distraction_tag}",
                    distraction=_distraction,
                )
                _all_dataset_paths[
                    (_pattern.name, "val", _distraction_tag, _run_idx)
                ] = _val_sets

                _test_sets = prepare_datasets(
                    _pattern,
                    val_size,
                    noise,
                    seed=test_seed,
                    tag=f"test_{_distraction_tag}",
                    distraction=_distraction,
                )
                _all_dataset_paths[
                    (_pattern.name, "test", _distraction_tag, _run_idx)
                ] = _test_sets

                for _size in sweep_sizes:
                    _train_sets = prepare_datasets(
                        _pattern,
                        _size,
                        noise,
                        seed=train_seed,
                        tag=f"{_size}_{_distraction_tag}",
                        distraction=_distraction,
                    )
                    _all_dataset_paths[
                        (_pattern.name, _size, _distraction_tag, _run_idx)
                    ] = _train_sets

    def _run_single(pattern_name, size, lr, model_type, run_idx, distraction):
        """Single training run that will be parallelized"""
        _distraction_tag = "distraction" if distraction else "clean"
        train_path = (
            f"data/cnn_{pattern_name.lower()}_{size}_{_distraction_tag}_{model_type}.pt"
        )
        val_path = (
            f"data/cnn_{pattern_name.lower()}_val_{_distraction_tag}_{model_type}.pt"
        )
        test_path = (
            f"data/cnn_{pattern_name.lower()}_test_{_distraction_tag}_{model_type}.pt"
        )

        train_data = torch.load(train_path, weights_only=False)
        val_data = torch.load(val_path, weights_only=False)
        test_data = torch.load(test_path, weights_only=False)

        seed = 42 + run_idx
        run_name = (
            f"{model_type}_{pattern_name}_s{size}_lr{lr}_d{distraction}_r{run_idx}"
        )

        _hist = train_and_evaluate(
            train_data,
            val_data,
            test_data,
            model_type,
            lr,
            epochs,
            run_name=run_name,
            seed=seed,
        )

        return {
            "Pattern": pattern_name,
            "Size": size,
            "LR": lr,
            "Model": model_type,
            "Run": run_idx,
            "Distraction": distraction,
            **_hist,
        }

    _jobs = [
        delayed(_run_single)(pattern.name, size, lr, model, run_idx, distraction)
        for pattern in sweep_patterns
        for size in sweep_sizes
        for lr in learning_rates
        for model in MODEL_TYPES
        for run_idx in range(runs_count)
        for distraction in distraction_sweep
    ]

    _total = len(_jobs)

    # Disclaimer: generative AI was used to set-up the parallel structure for the independent experiment runs
    # Prompt: sequential code + "How to parallelize this experimental loop using joblib?" using Claude Sonnet 4.6
    with mo.status.progress_bar(total=_total, title="Training runs") as _bar:
        all_histories = []
        for _result in Parallel(
            n_jobs=n_jobs, prefer="processes", return_as="generator"
        )(_jobs):
            all_histories.append(_result)

            _bar.update(
                increment=1,
                subtitle=f"{_result['Pattern']} | {_result['Model']} | size={_result['Size']} | distraction={_result['Distraction']}",
            )

    set_histories(all_histories)

    _run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _save_path = f"data/experiment_{_run_id}.pkl"

    _results_to_save = aggregate_results(all_histories)

    with open(_save_path, "wb") as _f:
        pickle.dump(
            {
                "histories": all_histories,
                "results": _results_to_save,
                "config": {
                    "sweep_sizes": sweep_sizes,
                    "learning_rates": learning_rates,
                    "patterns": [p.name for p in sweep_patterns],
                    "runs_count": runs_count,
                    "epochs": epochs,
                    "noise": noise,
                },
            },
            _f,
        )
    return (
        distraction_sweep,
        epochs,
        n_jobs,
        noise,
        runs_count,
        sweep_patterns,
        sweep_sizes,
    )


@app.cell
def _(aggregate_results, get_histories, pickle, ui_load):
    # TODO: current bug, an experiment needs to be run before an older experiment can be loaded
    # Need to fix the marimo stop stuff in the above cell
    if ui_load.value != "(none)":
        with open(ui_load.value, "rb") as _f:
            _loaded = pickle.load(_f)
        histories = _loaded["histories"]
        results = _loaded["results"]
    else:
        histories = get_histories()
        results = aggregate_results(histories)
    return histories, results


@app.cell
def _(
    distraction_sweep,
    epochs,
    mo,
    n_jobs,
    noise,
    results,
    runs_count,
    sweep_patterns,
    sweep_sizes,
    ui_lr_values,
):
    if not results:
        setup = None
        table = None
    else:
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
                "learning_rates": ui_lr_values.value,
                "patterns": [p.name for p in sweep_patterns] if sweep_patterns else [],
                "distraction_variants": distraction_sweep,
                "runs_per_config": runs_count,
                "epochs": epochs,
                "feature_noise": noise,
                "parallel_workers": n_jobs,
            },
            selection=None,
        )
    return setup, table


@app.cell
def _(histories, mo):
    if not histories:
        ui_history_select = None
    else:
        _options = sorted(
            {
                f"{h['Pattern']} | size={h['Size']} | lr={h['LR']} | distraction={h['Distraction']}"
                for h in histories
            }
        )

        ui_history_select = mo.ui.dropdown(
            options=_options,
            value=_options[-1] if _options else None,
            label="Select combination to inspect (Showing Run 1 of N)",
        )
    return (ui_history_select,)


@app.cell
def _(MODEL_COLORS, MODEL_TYPES, histories, plt, ui_history_select):
    if not histories or not ui_history_select.value:
        fig_history = None
    else:
        _parts = ui_history_select.value.split(" | ")
        _pat = _parts[0]
        _size = int(_parts[1].split("=")[1])
        _lr = float(_parts[2].split("=")[1])
        _distraction = _parts[3].split("=")[1] == "True"

        _runs = {
            h["Model"]: h
            for h in histories
            if h["Pattern"] == _pat
            and h["Size"] == _size
            and h["LR"] == _lr
            and h["Distraction"] == _distraction
            and h["Run"] == 0
        }

        fig_history, _axs = plt.subplots(1, 2, figsize=(12, 4))
        _title = f"{_pat} | size={_size} | lr={_lr} | distraction={_distraction}"

        for _model in MODEL_TYPES:
            if _model not in _runs:
                continue

            _color = MODEL_COLORS[_model]
            _axs[0].plot(_runs[_model]["loss"], color=_color, label=_model.upper())
            _axs[1].plot(
                _runs[_model]["val_acc"],
                color=_color,
                label=_model.upper(),
                linestyle="--",
            )

        _axs[0].set_title(f"Train Loss — {_title}")
        _axs[0].set_xlabel("Epoch")
        _axs[0].set_ylabel("Training Loss")
        _axs[0].legend()

        _axs[1].set_title(f"Val Accuracy — {_title}")
        _axs[1].set_xlabel("Epoch")
        _axs[1].set_ylim(0, 1.05)
        _axs[1].set_ylabel("Validation Accuracy")
        _axs[1].legend()

        plt.tight_layout()
    return (fig_history,)


@app.cell
def _(mo, pd, results):

    _df_init = pd.DataFrame(results)
    _all_pairs = _df_init[["Pattern", "Size", "Distraction"]].drop_duplicates()
    options = [
        f"{row['Pattern']} – {row['Size']} – {'distraction' if row['Distraction'] else 'clean'}"
        for _, row in _all_pairs.iterrows()
    ]

    bar_selector = mo.ui.multiselect(
        options=options,
        value=options,
        label="Select Dataset Variants to Display:",
    )
    return (bar_selector,)


@app.cell
def _(MODEL_COLORS, MODEL_TYPES, bar_selector, np, pd, plt, results):
    if not results or not bar_selector.value:
        fig_bars = None
        print("No data or no variants selected.")
    else:
        _df = pd.DataFrame(results)

        _labels = []
        _means = {m: [] for m in MODEL_TYPES}
        _stds = {m: [] for m in MODEL_TYPES}

        _pairs = _df[["Pattern", "Size", "Distraction"]].drop_duplicates()

        for _, _row in _pairs.iterrows():
            _p = _row["Pattern"]
            _s = _row["Size"]
            _d = _row["Distraction"]
            _current_label = f"{_p} – {_s} – {'distraction' if _d else 'clean'}"

            if _current_label not in bar_selector.value:
                continue

            _labels.append(_current_label)
            _subset = _df[
                (_df["Pattern"] == _p)
                & (_df["Size"] == _s)
                & (_df["Distraction"] == _d)
            ]

            for _m in MODEL_TYPES:
                _best_idx = _subset[f"{_m}_test_mean"].idxmax()
                _best_row = _subset.loc[_best_idx]

                _means[_m].append(_best_row[f"{_m}_test_mean"])
                _stds[_m].append(_best_row[f"{_m}_test_std"])

        _n = len(_labels)

        if _n == 0:
            fig_bars = None
            print("No variants selected.")
        else:
            _x = np.arange(_n)
            _n_models = len(MODEL_TYPES)
            _width = 0.8 / _n_models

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
            _ax.set_ylabel("Best Mean Test Acc. ± Std")
            _ax.set_ylim(0, 1.15)
            _ax.set_title(
                "Best model test accuracy per dataset variant & size (with standard deviation)"
            )
            _ax.legend(title="Model")
            _ax.grid(axis="y", color="lightgray", linewidth=0.5)
            _ax.spines[["top", "right"]].set_visible(False)
            plt.tight_layout()

            fig_bars
    return (fig_bars,)


@app.cell
def _(mo, pd, results):
    if not results:
        best_lr_table = mo.md("")
    else:
        _df = pd.DataFrame(results)
        _best_rows = []
        _model_types = ["cnn", "mlp", "rnn"]

        for _pat in _df["Pattern"].unique():
            for _d in _df["Distraction"].unique():
                for _model in _model_types:
                    _best = (
                        _df[(_df["Pattern"] == _pat) & (_df["Distraction"] == _d)]
                        .sort_values(f"{_model}_mean", ascending=False)
                        .iloc[0]
                    )

                    _best_rows.append(
                        {
                            "Pattern": _pat,
                            "Distraction": _d,
                            "Model": _model.upper(),
                            "Best LR": _best["LR"],
                            "Best Mean ± Std": f"{_best[f'{_model}_mean']:.2%} ±{_best[f'{_model}_std']:.2%}",
                        }
                    )

        best_lr_table = mo.vstack(
            [
                mo.md("### Best Learning Rate results per Model & Pattern"),
                mo.ui.table(_best_rows, selection=None),
            ]
        )
    return (best_lr_table,)


@app.cell
def _(MODEL_COLORS, np, pd, plt, results):
    if not results:
        fig_gap = None
    else:
        df = pd.DataFrame(results)

        alternative_models = ["mlp", "rnn", "gcn", "transformer"]
        plot_data = []

        pairs = df[["Pattern", "Size", "Distraction"]].drop_duplicates()

        for _, row in pairs.iterrows():
            p = row["Pattern"]
            s = row["Size"]
            d = row["Distraction"]
            variant_label = f"{p}\nsize={s} | {'dist' if d else 'clean'}"

            subset = df[
                (df["Pattern"] == p) & (df["Size"] == s) & (df["Distraction"] == d)
            ]

            if subset.empty:
                continue

            best_cnn_row = subset.loc[subset["cnn_test_mean"].idxmax()]
            cnn_mean = best_cnn_row["cnn_test_mean"]
            cnn_std = best_cnn_row["cnn_test_std"]

            best_alt_mean = -1.0
            best_alt_std = 0.0
            best_alt_name = ""

            for m in alternative_models:
                max_idx = subset[f"{m}_test_mean"].idxmax()
                m_mean = subset.loc[max_idx, f"{m}_test_mean"]
                m_std = subset.loc[max_idx, f"{m}_test_std"]

                if m_mean > best_alt_mean:
                    best_alt_mean = m_mean
                    best_alt_std = m_std
                    best_alt_name = m

            gap = cnn_mean - best_alt_mean

            plot_data.append(
                {
                    "label": variant_label,
                    "gap": gap,
                    "cnn_mean": cnn_mean,
                    "alt_mean": best_alt_mean,
                    "alt_name": best_alt_name.upper(),
                }
            )

        plot_data = sorted(plot_data, key=lambda x: x["gap"], reverse=True)

        # Take top 5
        plot_data = plot_data[:5]

        labels = [x["label"] for x in plot_data]
        gaps = [x["gap"] for x in plot_data]
        alt_names = [x["alt_name"] for x in plot_data]

        n_variants = len(labels)

        fig_gap, ax = plt.subplots(figsize=(max(8, n_variants * 1.5), 5))

        cnn_color = MODEL_COLORS.get("cnn", "#ff7f0e")

        bars = ax.bar(
            np.arange(n_variants),
            gaps,
            color=cnn_color,
            edgecolor="white",
            linewidth=0.7,
            alpha=0.85,
        )

        for rect, data in zip(bars, plot_data):
            height = rect.get_height()
            va_direction = "bottom" if height >= 0 else "top"
            offset = 0.02 if height >= 0 else -0.02

            ax.text(
                rect.get_x() + rect.get_width() / 2,
                height + offset,
                f"+{height:.0%}\nGap with {data['alt_name']}",
                ha="center",
                va=va_direction,
                fontsize=7.5,
                color="#333",
                weight="bold" if height > 0.1 else "normal",
            )

        ax.set_xticks(np.arange(n_variants))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
        ax.set_ylabel("Classification Accuracy Gap (CNN mean - Other Mean)")
        ax.set_title(
            "Classification Accuracy Gap between a CNN and the best performing alternative model",
            fontsize=11,
            pad=15,
        )

        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")

        min_y = min(0, min(gaps)) - 0.1
        max_y = max(gaps) + 0.12
        ax.set_ylim(min_y, max_y)

        ax.grid(axis="y", color="lightgray", linewidth=0.5, linestyle=":")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()

        fig_gap
    return (fig_gap,)


@app.cell
def _():
    return


@app.cell
def _(
    bar_selector,
    best_lr_table,
    fig_bars,
    fig_gap,
    fig_history,
    mo,
    setup,
    table,
    ui_history_select,
):
    if not table:
        display_block = mo.md("Run an experiment or load a file to see results.")
    else:
        display_block = mo.vstack(
            [
                mo.md("### Training Histories (all models combined)"),
                ui_history_select if ui_history_select else mo.md(""),
                fig_history if fig_history else mo.md(""),
                mo.md("### Best Accuracy per Dataset Variant & Size"),
                bar_selector if bar_selector else mo.md(""),
                fig_bars if fig_bars else mo.md(""),
                mo.md("### Gap between CNN and best performing alternative"),
                fig_gap if fig_gap else mo.md(""),
                mo.md("### Detailed Results"),
                table,
                best_lr_table,
                mo.md("### Experimental Set-up"),
                setup,
                mo.md("_Results saved to the `data/` directory_"),
            ]
        )
    return (display_block,)


@app.cell
def _(display_block):
    display_block
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Transformation from RNN
    Convert a feature vector with 64 time points to a grid to leverage the inductive bias of CNNs. Two methods described in literature.

    ### Transforming with GAFs & MTFs (Wang 2015)
    Combine those two into two channels for the CNN.
    In the paper, combined with a Tiled CNN.

    ### Transforming with Recurrence Plots (Hatami 2017)
    Singular channel of a Recurrence Plot with a deep CNN. Superior performance for some problems.

    ### Library with methods
    PyTS already provides all methods.

    https://pyts.readthedocs.io/en/stable/modules/image.html
    """)
    return


@app.cell
def _(np):
    from pyts.image import GramianAngularField, MarkovTransitionField, RecurrencePlot

    from data_generation.rnn_gen import generate_rnn_dataset

    dataset = generate_rnn_dataset(num_samples=1, save_path="data/rnn_test_raw.pt")
    threshold = 5.0

    X_raw = np.array([item[0] for item in dataset])

    gaf = GramianAngularField()
    X_gaf = gaf.fit_transform(X_raw)

    mtf = MarkovTransitionField(n_bins=8)
    X_mtf = mtf.fit_transform(X_raw)

    rp = RecurrencePlot()
    X_rp = rp.fit_transform(X_raw)
    return X_gaf, X_mtf, X_rp, generate_rnn_dataset


@app.cell
def _(X_gaf, X_mtf, X_rp, mo, plt):

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))

    axes[0].imshow(X_gaf[0], cmap="viridis", origin="lower")
    axes[0].set_title("GAF")

    axes[1].imshow(X_mtf[0], cmap="viridis", origin="lower")
    axes[1].set_title("MTF")

    axes[2].imshow(X_rp[0], cmap="viridis", origin="lower")
    axes[2].set_title("RP")

    mo.center(fig)
    return


@app.cell
def _(generate_rnn_dataset):
    _ = generate_rnn_dataset(num_samples=10, save_path="data/rnn_test_raw.pt")
    return


@app.cell
def _(mo, plt, translate_cnn_dataset):
    def gafPlot():
        rnn_dataset_translated = translate_cnn_dataset(
            "data/rnn_test_raw.pt", "data/rnn_converted_hatami.pt", seqMode="hatami"
        )

        class_0, class_1 = [], []
        for x, y in rnn_dataset_translated:
            if y == 0:
                class_0.append(x)
            else:
                class_1.append(x)

        _fig, _axes_gaf = plt.subplots(1, 2, figsize=(12, 12))

        _axes_gaf[0].imshow(class_0[0].squeeze(), cmap="viridis", origin="lower")
        _axes_gaf[0].set_title("GAF of Class 0")

        _axes_gaf[1].imshow(class_1[0].squeeze(), cmap="viridis", origin="lower")
        _axes_gaf[1].set_title("GAF of Class 1")

        return [
            mo.md(
                "## Examples of RPs generated by the translation layer, using the Wang mode"
            ),
            _fig,
        ]

    mo.vstack(gafPlot())
    return


@app.cell
def _(mo, plt, translate_cnn_dataset):
    def wangPlot():
        rnn_dataset_translated = translate_cnn_dataset(
            "data/rnn_test_raw.pt", "data/rnn_converted_wang.pt", seqMode="wang"
        )

        class_0, class_1 = [], []
        for x, y in rnn_dataset_translated:
            if y == 0:
                class_0.append(x)
            else:
                class_1.append(x)

        _fig, _axes_mtf = plt.subplots(1, 2, figsize=(12, 12))

        _axes_mtf[0].imshow(class_0[0][1], cmap="viridis", origin="lower")
        _axes_mtf[0].set_title("MTF of Class 0")

        _axes_mtf[1].imshow(class_1[0][1], cmap="viridis", origin="lower")
        _axes_mtf[1].set_title("MTF of Class 1")

        _fig_2, _axes_gaf = plt.subplots(1, 2, figsize=(12, 12))

        _axes_gaf[0].imshow(class_0[0][0], cmap="viridis", origin="lower")
        _axes_gaf[0].set_title("GAF of Class 0")

        _axes_gaf[1].imshow(class_1[0][0], cmap="viridis", origin="lower")
        _axes_gaf[1].set_title("GAF of Class 1")

        return [
            mo.md(
                "## Examples of MTFs & GAFs generated by the translation layer, using the Hatami mode"
            ),
            _fig,
            _fig_2,
        ]

    mo.vstack(wangPlot())
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
