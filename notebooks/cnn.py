import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell
def _():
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

    # Required due to weird security issues
    try:
        import torch_geometric
        from torch_geometric.loader import DataLoader as PyGDataLoader

        torch.serialization.add_safe_globals([torch_geometric.data.data.Data])
    except ImportError:
        PyGDataLoader = None

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from config import config
    from data_generation.cnn_gen import CNNPattern, generate_cnn_dataset
    from data_generation.gcn_gen import generate_gcn_dataset
    from evaluation.archetype_eval import _build_model as eval_build_model
    from translation.to_cnn import translate_cnn_dataset
    from translation.to_gcn import translate_gcn_dataset
    from translation.to_mlp_example import translate_mlp_example_dataset
    from translation.to_rnn import translate_rnn_dataset
    from translation.to_transformer import translate_transformer_dataset

    return (
        CNNPattern,
        DataLoader,
        L,
        Parallel,
        Path,
        PyGDataLoader,
        config,
        delayed,
        eval_build_model,
        generate_cnn_dataset,
        generate_gcn_dataset,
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
def _(config, generate_cnn_dataset, plt, ui_noise):
    def visualize_pattern(name, pattern, distraction=False):
        samples = generate_cnn_dataset(
            num_samples=5,
            save_path="data/_viz_tmp.pt",
            n=config.data.input_dim,
            noise_std=ui_noise.value,
            pattern=pattern,
            brightness=10.0,
            seed=99,
            distraction=distraction,
        )

        side = 8

        fig, axs = plt.subplots(1, 2, figsize=(6, 3))
        for ax, (cls_id, cmap) in zip(axs, [(0, "Blues"), (1, "Oranges")]):
            imgs = [s[0].view(side, side).numpy() for s in samples if s[1] == cls_id]
            if imgs:
                ax.imshow(imgs[0], cmap=cmap, interpolation="nearest")
            ax.axis("off")
        fig.suptitle(
            "",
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


@app.cell(disabled=True, hide_code=True)
def _(mo):
    mo.md(r"""
    #### Missing Blocks

    Middle blocks of the line are randomly removed, preventing models from relying
    on a continuous, unbroken streak of pixels. This forces models to recognise
    the overall spatial orientation rather than a simple local pattern.
    """)
    return


@app.cell(disabled=True)
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern("HV lines – missing blocks", CNNPattern.HV_LINES_MISSING)
    )
    return


@app.cell(disabled=True, hide_code=True)
def _(mo):
    mo.md(r"""
    #### Randomized

    Each block of the line is randomly shifted by one position (up/down for horizontal,
    left/right for vertical). This randomises the offset between blocks, making it
    harder for sequential models like RNNs to detect a consistent step pattern.
    """)
    return


@app.cell(disabled=True)
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "HV lines – positional shifts", CNNPattern.HV_LINES_RANDOMIZED
        )
    )
    return


@app.cell(disabled=True, hide_code=True)
def _(mo):
    mo.md(r"""
    #### Missing & Randomized

    Combines missing blocks and random positional shifts to maximise irregularity.
    This is the hardest HV variant, designed to isolate whether a model can still
    pick up on the dominant orientation despite significant structural noise.
    """)
    return


@app.cell(disabled=True)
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


@app.cell(disabled=True, hide_code=True)
def _(mo):
    mo.md(r"""
    #### Missing Blocks

    Same rationale as the HV variant: randomly dropping middle blocks scrambles the
    offset regularity, preventing RNNs from detecting consistent step sizes.
    """)
    return


@app.cell(disabled=True)
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Diagonal lines – missing blocks", CNNPattern.DIAGONAL_MISSING
        )
    )
    return


@app.cell(disabled=True, hide_code=True)
def _(mo):
    mo.md(r"""
    #### Randomized

    Diagonal lines with an additional random horizontal shift applied to each block.
    This further decorrelates spatial position from class identity.
    """)
    return


@app.cell(disabled=True)
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "Diagonal lines – randomized shifts", CNNPattern.DIAGONAL_RANDOMIZED
        )
    )
    return


@app.cell(disabled=True, hide_code=True)
def _(mo):
    mo.md(r"""
    #### Missing & Randomized

    The hardest diagonal variant: both blocks are dropped and positions are randomised.
    Intended to stress-test whether any architecture can still extract the diagonal
    orientation signal when the data is maximally irregular.
    """)
    return


@app.cell(disabled=True)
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
    ## Smiley & Parallel Diagonal
    """)
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "HV lines – shifts & missing blocks", CNNPattern.SMILEY, False
        )
    )
    return


@app.cell
def _(CNNPattern, mo, visualize_pattern):
    mo.center(
        visualize_pattern(
            "HV lines – shifts & missing blocks", CNNPattern.PARALLEL_DIAGONAL
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Paper visualisation of figures
    """)
    return


@app.cell
def _(CNNPattern, generate_cnn_dataset, plt):
    def visualize_all_patterns():
        patterns = [
            ("Horizontal & Vertical", CNNPattern.HV_LINES),
            ("Diagonal", CNNPattern.DIAGONAL),
            ("Parallel Diagonal", CNNPattern.PARALLEL_DIAGONAL),
        ]

        side = 8
        fig, axs = plt.subplots(3, 2, figsize=(3, 4.5), gridspec_kw={"wspace": 0.2})

        for ax, label in zip(axs[0], ["Class 0", "Class 1"]):
            ax.set_title(label, fontsize=8, pad=4)

        for row_idx, (name, pattern) in enumerate(patterns):
            samples = generate_cnn_dataset(
                num_samples=10,
                save_path="data/_viz_tmp.pt",
                n=8,
                noise_std=0.15,
                pattern=pattern,
                brightness=10.0,
                seed=9999,
            )

            for col_idx, cls_id in enumerate([0, 1]):
                ax = axs[row_idx, col_idx]

                imgs = [
                    s[0].view(side, side).numpy() for s in samples if s[1] == cls_id
                ]

                if imgs:
                    ax.imshow(
                        imgs[0],
                        cmap="Blues" if cls_id == 0 else "Oranges",
                        interpolation="nearest",
                    )

                ax.axis("off")

            axs[row_idx, 0].text(
                -0.15,
                0.5,
                name,
                transform=axs[row_idx, 0].transAxes,
                fontsize=7,
                rotation=90,
                va="center",
                ha="right",
            )

        plt.tight_layout(pad=0.5)
        return fig

    visualize_all_patterns()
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
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3. Training & Evaluation
    """)
    return


@app.cell
def _(Path, pickle):
    """Save/load named experiment files."""
    # Dislaimer: Generative AI was used to draft these file utility helpers
    # Prompt: "Running experiments with Pytorch. How can I easily save/load files. Generate some helpers to save, load, and list experiment data" with Gemini Flash
    # Code below was the output

    def _experiment_path(name_or_path: str) -> Path:
        p = Path(name_or_path)
        if p.suffix == ".pkl" or p.parent != Path("."):
            return p
        return Path("data") / f"experiment_{name_or_path}.pkl"

    def save_experiment(name: str, histories: list, run_config: dict) -> Path:
        path = _experiment_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"histories": histories, "config": run_config}, f)
        return path

    def load_experiment(name: str) -> tuple[list | None, dict | None]:
        path = _experiment_path(name)
        if not path.exists():
            return None, None
        with open(path, "rb") as f:
            d = pickle.load(f)
        return d["histories"], d["config"]

    def list_experiments() -> list[str]:
        return sorted(
            p.stem.removeprefix("experiment_")
            for p in Path("data").glob("experiment_*.pkl")
        )

    return list_experiments, load_experiment, save_experiment


@app.cell
def _(eval_build_model, plt):
    # Parameter size sweeping is not supported, using fixed ones for now
    PARAM_TARGETS = {
        "mlp": 10_000,
        "transformer": 20_000,
        "cnn": 5_000,
        "rnn": 20_000,
        "gcn": 5_000,
    }

    # TODO add gcn when it has some meaningful translation layer
    MODEL_TYPES = ["mlp", "transformer", "cnn", "rnn", "gcn"]

    # Some nice colors :)
    cmap = plt.colormaps["Set2"]
    MODEL_COLORS = {
        "mlp": cmap(0),
        "cnn": cmap(1),
        "rnn": cmap(2),
        "gcn": cmap(3),
        "transformer": cmap(4),
    }

    # hijack eval build model to prevent code dup
    def build_model(model_type: str, target_params: int | None = None):
        tp = target_params if target_params is not None else PARAM_TARGETS[model_type]
        return eval_build_model(model_type, "classification", tp, "spatial")

    return MODEL_COLORS, MODEL_TYPES, PARAM_TARGETS, build_model


@app.cell(hide_code=True)
def _(DataLoader, L, PyGDataLoader, build_model, pd):
    # Inspired from eval_archetype, but customised
    def train_and_evaluate(
        train_data,
        val_data,
        test_data,
        model_type,
        lr,
        epochs,
        run_name,
        seed=42,
        target_params=None,
    ):
        L.seed_everything(seed, workers=True)

        LoaderClass = PyGDataLoader if model_type == "gcn" else DataLoader
        train_loader = LoaderClass(train_data, batch_size=32, shuffle=True)
        val_loader = LoaderClass(val_data, batch_size=32, shuffle=False)
        test_loader = LoaderClass(test_data, batch_size=32, shuffle=False)

        model = build_model(model_type, target_params)

        logger = L.pytorch.loggers.CSVLogger(save_dir="logs", name=run_name)

        callbacks = [
            L.pytorch.callbacks.EarlyStopping(
                monitor="val_metric", patience=75, mode="max", verbose=False
            ),
            # Save the best model so we can use those for the benchmarking at the end
            L.pytorch.callbacks.ModelCheckpoint(
                dirpath=f"checkpoints/{logger.name}",
                filename="best",
                monitor="val_metric",
                mode="max",
                save_top_k=1,
            ),
        ]

        trainer = L.Trainer(
            max_epochs=epochs,
            accelerator="cpu",
            devices=1,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            logger=logger,
            callbacks=callbacks,
        )
        trainer.fit(model, train_loader, val_loader)

        test_res = trainer.test(
            ckpt_path=callbacks[1].best_model_path,
            dataloaders=test_loader,
            verbose=False,
        )

        metrics = pd.read_csv(f"{logger.log_dir}/metrics.csv")
        return {
            "loss": metrics["train_loss"].dropna().tolist(),
            "val_acc": metrics["val_metric"].dropna().tolist(),
            "test_acc": test_res[0]["test_metric"],
        }

    return (train_and_evaluate,)


@app.cell(hide_code=True)
def _(
    config,
    generate_cnn_dataset,
    translate_cnn_dataset,
    translate_gcn_dataset,
    translate_mlp_example_dataset,
    translate_rnn_dataset,
    translate_transformer_dataset,
):
    TRANSLATORS = {
        "cnn": translate_cnn_dataset,
        "mlp": translate_mlp_example_dataset,
        "rnn": translate_rnn_dataset,
        "transformer": translate_transformer_dataset,
        "gcn": translate_gcn_dataset,
    }

    def prepare_datasets(
        pattern, num_samples, noise_std, seed, tag, distraction, line_length
    ):
        raw = f"data/cnn_{pattern.name.lower()}_{tag}_ll{line_length}_raw.pt"

        generate_cnn_dataset(
            num_samples=num_samples,
            save_path=raw,
            n=config.data.input_dim,
            noise_std=noise_std,
            pattern=pattern,
            seed=seed,
            distraction=distraction,
            line_length=line_length,
        )

        return {
            model: trans(raw, raw.replace("_raw", f"_{model}"))
            for model, trans in TRANSLATORS.items()
        }

    return (prepare_datasets,)


@app.cell(hide_code=True)
def _(MODEL_TYPES, np, pd):
    _GROUP_KEYS = [
        "Pattern",
        "Size",
        "LR",
        "Distraction",
        "Line Length",
        "Param Target",
    ]

    # Generated with AI
    # Prompt: code + "Got this experiment data. Write code to aggregate results into a data format that can be easily consumed by plotting functions. Group for patterns, sizes, learning rates, distraction or not, and line length (3 and 4)."
    def aggregate_results(histories):
        if not histories:
            return []
        df = pd.DataFrame(histories)
        keys = [k for k in _GROUP_KEYS if k in df.columns]
        results = []
        for key_tuple, grp in df.groupby(keys):
            row = dict(
                zip(keys, key_tuple if isinstance(key_tuple, tuple) else (key_tuple,))
            )
            for model in MODEL_TYPES:
                m_grp = grp[grp["Model"] == model]
                val_accs = [h[-1] for h in m_grp["val_acc"].tolist() if h]
                test_accs = [v for v in m_grp["test_acc"].tolist() if v is not None]
                v_mean, v_std = (
                    (np.mean(val_accs), np.std(val_accs)) if val_accs else (0.0, 0.0)
                )
                t_mean, t_std = (
                    (np.mean(test_accs), np.std(test_accs)) if test_accs else (0.0, 0.0)
                )
                row[f"{model.upper()} Val Acc"] = f"{v_mean:.2%} ±{v_std:.2%}"
                row[f"{model.upper()} Test Acc"] = f"{t_mean:.2%} ±{t_std:.2%}"
                row[f"{model}_mean"] = v_mean
                row[f"{model}_std"] = v_std
                row[f"{model}_test_mean"] = t_mean
                row[f"{model}_test_std"] = t_std
            results.append(row)

        return results

    return (aggregate_results,)


@app.cell
def _(
    CNNPattern,
    MODEL_TYPES,
    PARAM_TARGETS,
    Parallel,
    delayed,
    mo,
    np,
    prepare_datasets,
    save_experiment,
    torch,
    train_and_evaluate,
):
    def run_experiment(
        patterns: list[CNNPattern],
        sweep_sizes: list[int],
        learning_rates: list[float],
        distraction_sweep: list[bool],
        line_lengths: list[int],
        runs_count: int,
        epochs: int,
        noise: float,
        n_jobs: int,
        val_size: int = 512,
        save_name: str | None = None,
        model_types: list[str] | None = None,
        param_targets: dict[str, int] | None = None,
        param_sweep_per_model: dict[str, list[int]] | None = None,
    ) -> tuple[list[dict], dict]:
        """
        Experiment function, runs a sweep
        """
        _model_types = model_types if model_types is not None else MODEL_TYPES
        if param_sweep_per_model is not None:
            _param_per_model = param_sweep_per_model
        elif param_targets is not None:
            _param_per_model = {m: [param_targets[m]] for m in _model_types}
        else:
            _param_per_model = {m: [PARAM_TARGETS[m]] for m in _model_types}

        for run_idx in range(runs_count):
            # From https://numpy.org/doc/2.1/reference/random/generator.html
            root_random = np.random.SeedSequence(entropy=42 + run_idx)
            train_seq, val_seq, test_seq = root_random.spawn(3)

            train_seed = int(train_seq.generate_state(1)[0])
            val_seed = int(val_seq.generate_state(1)[0])
            test_seed = int(test_seq.generate_state(1)[0])

            for distraction in distraction_sweep:
                dist_tag = "distraction" if distraction else "clean"

                for line_length in line_lengths:
                    for pattern in patterns:
                        for split_seed, split_name in [
                            (val_seed, f"val_r{run_idx}_{dist_tag}"),
                            (test_seed, f"test_r{run_idx}_{dist_tag}"),
                        ]:
                            prepare_datasets(
                                pattern,
                                val_size,
                                noise,
                                seed=split_seed,
                                tag=split_name,
                                distraction=distraction,
                                line_length=line_length,
                            )

                        for size in sweep_sizes:
                            prepare_datasets(
                                pattern,
                                size,
                                noise,
                                seed=train_seed,
                                tag=f"train_r{run_idx}_{size}_{dist_tag}",
                                distraction=distraction,
                                line_length=line_length,
                            )

        def _run_single(
            pattern_name,
            size,
            lr,
            model_type,
            run_idx,
            distraction,
            line_length,
            param_target,
        ):
            dist_tag = "distraction" if distraction else "clean"
            base = f"data/cnn_{pattern_name.lower()}"

            # Ugly but woorks for now
            train_path = (
                f"{base}_train_r{run_idx}_{size}_{dist_tag}"
                f"_ll{line_length}_{model_type}.pt"
            )
            val_path = (
                f"{base}_val_r{run_idx}_{dist_tag}_ll{line_length}_{model_type}.pt"
            )
            test_path = (
                f"{base}_test_r{run_idx}_{dist_tag}_ll{line_length}_{model_type}.pt"
            )

            run_name = (
                f"{model_type}_{pattern_name}_s{size}_lr{lr}"
                f"_d{distraction}_ll{line_length}_r{run_idx}_p{param_target}"
            )

            hist = train_and_evaluate(
                torch.load(train_path, weights_only=False),
                torch.load(val_path, weights_only=False),
                torch.load(test_path, weights_only=False),
                model_type,
                lr,
                epochs,
                run_name=run_name,
                seed=42 + run_idx,
                target_params=param_target,
            )
            result = {
                "Pattern": pattern_name,
                "Size": size,
                "LR": lr,
                "Model": model_type,
                "Run": run_idx,
                "Distraction": distraction,
                "Line Length": line_length,
                **hist,
            }
            if param_sweep_per_model is not None:
                result["Param Target"] = param_target
            return result

        jobs = [
            delayed(_run_single)(
                pattern.name,
                size,
                lr,
                model,
                run_idx,
                distraction,
                line_length,
                param_target,
            )
            for pattern in patterns
            for size in sweep_sizes
            for lr in learning_rates
            for model in _model_types
            for param_target in _param_per_model[model]
            for run_idx in range(runs_count)
            for distraction in distraction_sweep
            for line_length in line_lengths
        ]

        gen = Parallel(
            n_jobs=n_jobs, prefer="processes", return_as="generator_unordered"
        )(jobs)

        title = f"Training: {save_name}" if save_name else "Training runs"
        all_histories = list(
            mo.status.progress_bar(
                gen,
                total=len(jobs),
                title=title,
                subtitle=f"{len(jobs)} runs across {n_jobs} workers",
            )
        )

        run_config = {
            "patterns": [p.name for p in patterns],
            "sweep_sizes": sweep_sizes,
            "learning_rates": learning_rates,
            "distraction_sweep": distraction_sweep,
            "line_lengths": line_lengths,
            "runs_count": runs_count,
            "epochs": epochs,
            "noise": noise,
            "model_types": _model_types,
            "param_sweep_per_model": _param_per_model,
        }

        if save_name is not None:
            save_experiment(save_name, all_histories, run_config)

        return all_histories, run_config

    return (run_experiment,)


@app.cell
def _(mo):
    # State for current exp.
    get_current, set_current = mo.state({"histories": [], "config": None, "name": None})
    return get_current, set_current


@app.cell
def _(CNNPattern, PARAM_TARGETS, config, list_experiments, mo):
    ui_patterns = mo.ui.multiselect(
        options=[p.name for p in CNNPattern],
        value=[CNNPattern.HV_LINES.name, CNNPattern.DIAGONAL.name],
        label="Patterns to Sweep",
    )
    ui_samples = mo.ui.multiselect(
        options=["16", "32", "64", "128", "256", "512", "1024", "2048", "4096"],
        value=["256", "512"],
        label="Dataset Sizes (Sweep)",
    )
    ui_distraction = mo.ui.multiselect(
        options=["False", "True"],
        value=["False", "True"],
        label="Distraction Variants",
    )
    ui_line_lengths = mo.ui.multiselect(
        options=["3", "4"], value=["3"], label="Line Lengths"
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
    ui_exp_name = mo.ui.text(
        value="adhoc",
        label="Experiment name (saved as data/experiment_<name>.pkl)",
    )
    ui_run = mo.ui.run_button(label="Run Experiment")
    ui_load = mo.ui.dropdown(
        options=["(adhoc)"] + list_experiments(),
        value="(adhoc)",
        label="Show saved experiment",
    )

    def _param_opts(sweep):
        return [str(k) for k in sorted(sweep.keys())]

    ui_param_mlp = mo.ui.dropdown(
        options=_param_opts(config.mlp.sweep),
        value=str(PARAM_TARGETS["mlp"]),
        label="MLP param target",
    )
    ui_param_cnn = mo.ui.dropdown(
        options=_param_opts(config.cnn.sweep),
        value=str(PARAM_TARGETS["cnn"]),
        label="CNN param target",
    )
    ui_param_rnn = mo.ui.dropdown(
        options=_param_opts(config.rnn.sweep),
        value=str(PARAM_TARGETS["rnn"]),
        label="RNN param target",
    )
    ui_param_gcn = mo.ui.dropdown(
        options=_param_opts(config.gcn.sweep),
        value=str(PARAM_TARGETS["gcn"]),
        label="GCN param target",
    )
    ui_param_transformer = mo.ui.dropdown(
        options=_param_opts(config.transformer.sweep),
        value=str(PARAM_TARGETS["transformer"]),
        label="Transformer param target",
    )

    mo.vstack(
        [
            mo.md("### Global Settings for the experiment"),
            ui_patterns,
            ui_samples,
            ui_distraction,
            ui_line_lengths,
            ui_noise,
            ui_epochs,
            ui_lr_values,
            ui_runs,
            ui_n_jobs,
            ui_exp_name,
            mo.md("#### Hyperparameter sizes per model"),
            mo.hstack(
                [
                    ui_param_mlp,
                    ui_param_cnn,
                    ui_param_rnn,
                    ui_param_gcn,
                    ui_param_transformer,
                ]
            ),
            ui_run,
            mo.md("---"),
            ui_load,
        ]
    )
    return (
        ui_distraction,
        ui_epochs,
        ui_exp_name,
        ui_line_lengths,
        ui_load,
        ui_lr_values,
        ui_n_jobs,
        ui_noise,
        ui_param_cnn,
        ui_param_gcn,
        ui_param_mlp,
        ui_param_rnn,
        ui_param_transformer,
        ui_patterns,
        ui_run,
        ui_runs,
        ui_samples,
    )


@app.cell
def _(
    CNNPattern,
    mo,
    run_experiment,
    set_current,
    ui_distraction,
    ui_epochs,
    ui_exp_name,
    ui_line_lengths,
    ui_lr_values,
    ui_n_jobs,
    ui_noise,
    ui_param_cnn,
    ui_param_gcn,
    ui_param_mlp,
    ui_param_rnn,
    ui_param_transformer,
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
    mo.stop(not ui_line_lengths.value, mo.md("Please select at least one line length."))
    mo.stop(not ui_exp_name.value.strip(), mo.md("Please provide an experiment name."))

    _hist, _cfg = run_experiment(
        patterns=[CNNPattern[name] for name in ui_patterns.value],
        sweep_sizes=[int(s) for s in ui_samples.value],
        learning_rates=[float(lr) for lr in ui_lr_values.value],
        distraction_sweep=[v == "True" for v in ui_distraction.value],
        line_lengths=[int(ll) for ll in ui_line_lengths.value],
        runs_count=ui_runs.value,
        epochs=ui_epochs.value,
        noise=ui_noise.value,
        n_jobs=ui_n_jobs.value,
        save_name=ui_exp_name.value,
        param_targets={
            "mlp": int(ui_param_mlp.value),
            "cnn": int(ui_param_cnn.value),
            "rnn": int(ui_param_rnn.value),
            "gcn": int(ui_param_gcn.value),
            "transformer": int(ui_param_transformer.value),
        },
    )
    set_current({"histories": _hist, "config": _cfg, "name": ui_exp_name.value})
    return


@app.cell
def _(aggregate_results, get_current, load_experiment, ui_load):
    # Pick exp, can be current one (adhoc) or saved one
    if ui_load.value != "(adhoc)":
        histories, run_config = load_experiment(ui_load.value)
        active_name = ui_load.value
    else:
        _cur = get_current()
        histories = _cur["histories"]
        run_config = _cur["config"]
        active_name = _cur["name"]

    histories = histories or []
    results = aggregate_results(histories)
    return active_name, histories, results, run_config


@app.cell
def _(MODEL_COLORS, MODEL_TYPES, np, pd, plt):
    # Disclaimer: generative AI was used to generate the plotting  code
    # Prompt: aggregate results function + "Want to plot the history of the first run and a bar plot of the best runs and the gap between the CNN and the best performing alternative model. Keep the code simple"
    def _variant_cols(df):
        return [
            k
            for k in ["Pattern", "Size", "Distraction", "Line Length"]
            if k in df.columns
        ]

    def variant_label(row):
        dist = "dist" if row["Distraction"] else "clean"

        label = f"{row['Pattern']} – {row['Size']} – {dist}"

        if "Line Length" in row.index:
            label = f"{label} – ll{int(row['Line Length'])}"

        return label

    def _filter_runs(histories, **kwargs):
        return [h for h in histories if all(h.get(k) == v for k, v in kwargs.items())]

    def plot_history(histories, selection):
        """Training loss & validation accuracy curves for run 0 of a single config."""
        if not histories or not selection:
            return None

        parts = dict(p.split("=", 1) for p in selection.split(" | ") if "=" in p)
        print(parts)
        pattern = selection.split(" | ", 1)[0]
        filt = {
            "Pattern": pattern,
            "Size": int(parts["size"]),
            "LR": float(parts["lr"]),
            "Distraction": parts["distraction"] == "True",
            "Run": int(parts["run"]),
        }
        if "ll" in parts:
            filt["Line Length"] = int(parts["ll"])

        runs = {h["Model"]: h for h in _filter_runs(histories, **filt)}
        if not runs:
            return None

        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        title = selection
        for model in MODEL_TYPES:
            if model not in runs:
                continue
            color = MODEL_COLORS[model]
            axs[0].plot(runs[model]["loss"], color=color, label=model.upper())
            axs[1].plot(
                runs[model]["val_acc"],
                color=color,
                label=model.upper(),
                linestyle="--",
            )

        axs[0].set_title(f"Train Loss — {title}")
        axs[0].set_xlabel("Epoch")
        axs[0].set_ylabel("Training Loss")
        axs[0].legend()

        axs[1].set_title(f"Val Accuracy — {title}")
        axs[1].set_xlabel("Epoch")
        axs[1].set_ylabel("Validation Accuracy")
        axs[1].set_ylim(0, 1.05)
        axs[1].legend()

        plt.tight_layout()
        return fig

    def _best_per_variant(df):
        """Yield (label, variant_row, subset_df) for each unique variant."""
        cols = _variant_cols(df)
        for _, v in df[cols].drop_duplicates().iterrows():
            subset = df
            for c in cols:
                subset = subset[subset[c] == v[c]]
            yield variant_label(v), v, subset

    def plot_bars(results, selected_variants=None):
        if not results:
            return None
        df = pd.DataFrame(results)
        rows = []

        for label, variant_row, subset in _best_per_variant(df):
            if selected_variants and label not in selected_variants:
                continue

            entry = {
                "label": label,
                "size": variant_row.get("Size", ""),
                "distraction": variant_row["Distraction"],
                "pattern": variant_row.get("Pattern", ""),
            }

            for m in MODEL_TYPES:
                col = f"{m}_test_mean"
                if col in subset and subset[col].notna().any():
                    best = subset.loc[subset[col].idxmax()]
                    entry[m] = (best[col], best[f"{m}_test_std"])
                else:
                    entry[m] = (0.0, 0.0)

            rows.append(entry)
        if not rows:
            return None

        labels = [
            f"{r['pattern']}\nSize: {r['size']}{' (with distraction)' if r['distraction'] else ''}"
            for r in rows
        ]

        x = np.arange(len(labels))
        width = 0.8 / len(MODEL_TYPES)
        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.8), 5))

        for i, m in enumerate(MODEL_TYPES):
            offset = (i - len(MODEL_TYPES) / 2 + 0.5) * width
            means = [r[m][0] for r in rows]
            stds = [r[m][1] for r in rows]

            bars = ax.bar(
                x + offset,
                means,
                yerr=stds,
                capsize=3,
                width=width,
                label=m.upper(),
                color=MODEL_COLORS[m],
                edgecolor="white",
                linewidth=0.5,
            )

            for rect, acc in zip(bars, means):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_height() + 0.02,
                    f"{acc:.0%}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#333",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel("Test Accuracy", fontsize=11, labelpad=8)

        ax.set_ylim(0, 1.05)
        ax.legend(title="Model", frameon=True)
        ax.grid(axis="y", color="lightgray", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)

        plt.tight_layout()
        return fig

    def plot_gap(results, top_n=5):
        if not results:
            return None
        df = pd.DataFrame(results)
        plot_data = []
        for _, _, subset in _best_per_variant(df):
            if subset.empty:
                continue
            cnn_mean = subset["cnn_test_mean"].max()
            best_alt_mean, best_alt_name = -1.0, ""
            for m in MODEL_TYPES:
                if m == "cnn":
                    continue
                col = f"{m}_test_mean"
                if col not in subset:
                    continue
                m_mean = subset[col].max()
                if m_mean > best_alt_mean:
                    best_alt_mean, best_alt_name = m_mean, m
            row = subset.iloc[0]
            label = variant_label(row).replace(" – ", "\n")
            plot_data.append(
                {
                    "label": label,
                    "gap": cnn_mean - best_alt_mean,
                    "alt": best_alt_name.upper(),
                }
            )

        plot_data = sorted(plot_data, key=lambda d: d["gap"], reverse=True)[:top_n]
        if not plot_data:
            return None

        labels = [d["label"] for d in plot_data]
        gaps = [d["gap"] for d in plot_data]
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 5))
        bars = ax.bar(
            np.arange(len(labels)),
            gaps,
            color=MODEL_COLORS["cnn"],
            edgecolor="white",
            linewidth=0.7,
            alpha=0.85,
        )
        for rect, data in zip(bars, plot_data):
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h + (0.02 if h >= 0 else -0.02),
                f"+{h:.0%}\nvs {data['alt']}",
                ha="center",
                va="bottom" if h >= 0 else "top",
                fontsize=7.5,
                color="#333",
                weight="bold" if h > 0.1 else "normal",
            )

        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
        ax.set_ylabel("Accuracy gap (CNN − best alternative)")
        ax.set_title("CNN vs best alternative — accuracy gap", fontsize=11, pad=15)
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_ylim(min(0, min(gaps)) - 0.1, max(gaps) + 0.12)
        ax.grid(axis="y", color="lightgray", linewidth=0.5, linestyle=":")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        return fig

    return plot_bars, plot_gap, plot_history, variant_label


@app.cell
def _(MODEL_TYPES, mo, pd, plot_bars, plot_gap, variant_label):
    def display_experiment(
        histories, results, run_config, name=None, selected_variants=None
    ):
        """Build a standard results display block (bars, gap, table, config)."""
        if not histories:
            return mo.md("_No experiment loaded, run one above or pick a saved file._")

        df = pd.DataFrame(results)
        cols = [
            c
            for c in ["Pattern", "Size", "Distraction", "Line Length"]
            if c in df.columns
        ]
        variant_labels = [
            variant_label(r) for _, r in df[cols].drop_duplicates().iterrows()
        ]

        fig_bars = plot_bars(
            results,
            selected_variants if selected_variants is not None else variant_labels,
        )
        fig_gap = plot_gap(results)

        display_rows = [
            {
                k: v
                for k, v in r.items()
                if not (k.endswith("_mean") or k.endswith("_std"))
            }
            for r in results
        ]

        # Best LR per (Pattern, Distraction, Model)
        best_rows = []
        for pat in df["Pattern"].unique():
            for d in df["Distraction"].unique():
                for model in [m for m in MODEL_TYPES if m != "transformer"]:
                    subset = df[(df["Pattern"] == pat) & (df["Distraction"] == d)]
                    if subset.empty or f"{model}_mean" not in subset:
                        continue
                    best = subset.sort_values(f"{model}_mean", ascending=False).iloc[0]
                    best_rows.append(
                        {
                            "Pattern": pat,
                            "Distraction": d,
                            "Model": model.upper(),
                            "Best LR": best["LR"],
                            "Best Mean ± Std": f"{best[f'{model}_mean']:.2%} ±{best[f'{model}_std']:.2%}",
                        }
                    )

        header = mo.md(f"### Results — `{name}`") if name else mo.md("### Results")

        return mo.vstack(
            [
                header,
                fig_bars or mo.md("_No bar plot._"),
                mo.md("#### Gap between CNN and best performing alternative"),
                fig_gap or mo.md("_No gap plot._"),
                mo.md("#### Detailed results"),
                mo.ui.table(display_rows, selection=None),
                mo.md("#### Best learning rate per Model & Pattern"),
                mo.ui.table(best_rows, selection=None),
                mo.md("#### Run configuration"),
                mo.ui.table([run_config] if run_config else [], selection=None),
            ]
        )

    return (display_experiment,)


@app.cell
def _(mo, pd, results, variant_label):
    _df = pd.DataFrame(results) if results else pd.DataFrame()
    _cols = [
        c for c in ["Pattern", "Size", "Distraction", "Line Length"] if c in _df.columns
    ]
    _labels = (
        [variant_label(r) for _, r in _df[_cols].drop_duplicates().iterrows()]
        if not _df.empty
        else []
    )
    ui_bar_filter = mo.ui.multiselect(
        options=_labels, value=_labels, label="Bar chart variants"
    )
    ui_bar_filter
    return (ui_bar_filter,)


@app.cell
def _(
    active_name,
    display_experiment,
    histories,
    results,
    run_config,
    ui_bar_filter,
):
    display_experiment(
        histories,
        results,
        run_config,
        name=active_name,
        selected_variants=ui_bar_filter.value,
    )
    return


@app.cell
def _(histories, mo):
    if not histories:
        ui_history_select = None
    else:
        _options = sorted(
            {
                (
                    f"{h['Pattern']} | size={h['Size']} | lr={h['LR']} "
                    f"| distraction={h['Distraction']} | ll={h.get('Line Length', 3)} "
                    f"| run={h['Run']}"
                )
                for h in histories
            }
        )
        ui_history_select = mo.ui.dropdown(
            options=_options,
            value=_options[-1] if _options else None,
            label="Inspect training curves (Run 0)",
        )
    ui_history_select
    return (ui_history_select,)


@app.cell
def _(histories, mo, plot_history, ui_history_select):
    if ui_history_select is None:
        _block = mo.md("")
    else:
        _fig = plot_history(histories, ui_history_select.value)
        _block = _fig if _fig else mo.md("_No matching runs._")
    _block
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ---

    ## Defined Experiments
    To keep things clear/repeatable, experiments that support conclusions are listed here.
    """)
    return


@app.cell(hide_code=True)
def _(aggregate_results, load_experiment, run_experiment):
    def run_or_load(name, params, run_button_value):
        if run_button_value:
            hist, cfg = run_experiment(**params, save_name=name)
        else:
            hist, cfg = load_experiment(name)
        hist = hist or []
        return hist, aggregate_results(hist), cfg

    return (run_or_load,)


@app.cell
def _(CNNPattern, mo):
    HV_DIAG_NAME = "hv_vs_diagonal"
    HV_DIAG_PARAMS = dict(
        patterns=[
            CNNPattern.HV_LINES,
            CNNPattern.DIAGONAL,
        ],
        sweep_sizes=[128, 256, 512, 1024, 2048],
        learning_rates=[1e-3, 1e-2],
        distraction_sweep=[False, True],
        line_lengths=[3, 4],
        runs_count=3,
        epochs=200,
        noise=0.15,
        n_jobs=6,
    )
    ui_hv_diag_run = mo.ui.run_button(label=f"Run '{HV_DIAG_NAME}' experiment")
    return HV_DIAG_NAME, HV_DIAG_PARAMS, ui_hv_diag_run


@app.cell
def _(
    HV_DIAG_NAME,
    HV_DIAG_PARAMS,
    display_experiment,
    mo,
    run_or_load,
    ui_hv_diag_run,
):
    _hist, _results, _cfg = run_or_load(
        HV_DIAG_NAME, HV_DIAG_PARAMS, ui_hv_diag_run.value
    )
    mo.vstack(
        [
            mo.md("## Midterm: HV vs Diagonal lines & Line Length 3 vs 4"),
            mo.md(
                """
                Used to measure whether the diagonal variant is effective at increasing the accuracy gap between the models.

                Used to measure the effect of increasing the locations per class (more for ll=3 than ll=4).
                """
            ),
            mo.md(
                """
                ### Conclusion
                With ll of 4, the diagonal variant allows RNNs to perform well (see size 512, clean). But, reducing it to a line length of 3, causes the RNN to go back to the random guessing baseline. This is likely due to the higher variety of locations with a smaller line length (25 vs 36 per class (up or down)) and the weaker signal (3 active blocks vs 4).

                It shows that Transformers can grasp the HV lines pattern way better than the diagonal one (due to the signal of subsequent blocks, easy to learn). Eventhough the HV pattern has more variation between locations, the signal of subsequent blocks is easier to learn.
                """
            ),
            # ui_hv_diag_run,
            display_experiment(_hist, _results, _cfg, name=HV_DIAG_NAME),
        ]
    )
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


@app.cell(disabled=True)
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


@app.cell(disabled=True)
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## GPGL (Graph-Preserving Grid Layout) — Lyu et al. 2019

    Drops a graph onto a 2D grid using a regularized Kamada-Kawai algorithm so a
    CNN can be used as a backbone for relational data. The cells below show the
    intermediate steps: original graph, continuous KK layout, rounded integer
    grid positions, and the final feature image fed into the CNN.
    """)
    return


@app.cell
def _(generate_gcn_dataset, mo, plt, torch):
    import networkx as _nx

    from translation.to_cnn import graph_grid_layout

    GRID_SIZE = 16

    _samples = generate_gcn_dataset(
        size=20, save_path="data/gpgl_debug_raw.pt", seed=42
    )

    def unpack_graph(flat_vec):
        n = 8  # number of nodes
        m = flat_vec.view(n, n)
        feats = torch.diag(m)
        adj = m - torch.diag(feats)
        return adj, feats

    def _pick_one_per_class(samples):
        c0 = next(s for s in samples if s[1] == 0)
        c1 = next(s for s in samples if s[1] == 1)
        return c0, c1

    def gpglDebug():
        sample_class0, sample_class1 = _pick_one_per_class(_samples)
        samples_to_plot = [
            ("Class 0", sample_class0),
            ("Class 1", sample_class1),
        ]
        layout_modes = ["kamada", "spectral"]

        fig, axes = plt.subplots(4, 4, figsize=(16, 16))

        for class_index, (class_label, sample) in enumerate(samples_to_plot):
            adjacency_matrix, node_features = unpack_graph(sample[0])

            node_labels = {
                node_index: f"{node_features[node_index].item():.2f}"
                for node_index in range(8)
            }

            for mode_index, layout_mode in enumerate(layout_modes):
                row = class_index * len(layout_modes) + mode_index

                cnn_image, debug_info = graph_grid_layout(
                    adjacency_matrix,
                    node_features,
                    return_debug=True,
                    graphMode=layout_mode,
                )
                continuous_positions = debug_info["pos_continiuous"]
                grid_positions = debug_info["pos_int"]
                networkx_graph = debug_info["graph"]

                nx_pos = {
                    node_index: (
                        continuous_positions[node_index, 0],
                        continuous_positions[node_index, 1],
                    )
                    for node_index in range(8)
                }
                _nx.draw(
                    networkx_graph,
                    pos=nx_pos,
                    ax=axes[row, 0],
                    node_color=node_features,
                    labels=node_labels,
                    font_color="white",
                )
                axes[row, 0].set_title(f"{class_label} — {layout_mode}")

                axes[row, 1].scatter(
                    continuous_positions[:, 0],
                    continuous_positions[:, 1],
                    c=node_features,
                )

                for node_index, (x, y) in enumerate(continuous_positions):
                    axes[row, 1].annotate(node_labels[node_index], (x, y))

                axes[row, 1].set_aspect("equal")
                axes[row, 1].set_title(f"{class_label} ({layout_mode}): continuous")

                axes[row, 2].scatter(
                    grid_positions[:, 0],
                    grid_positions[:, 1],
                    c=node_features,
                    marker="s",
                )

                for node_index, (x, y) in enumerate(grid_positions):
                    axes[row, 2].annotate(
                        node_labels[node_index],
                        (x, y),
                        color="white",
                        ha="center",
                        va="center",
                    )

                axes[row, 2].set_xlim(0, GRID_SIZE)
                axes[row, 2].set_ylim(0, GRID_SIZE)
                axes[row, 2].grid(True)
                axes[row, 2].set_title(f"{class_label} ({layout_mode}): grid")

                axes[row, 3].imshow(cnn_image, origin="lower", interpolation="nearest")
                axes[row, 3].set_title(f"{class_label} ({layout_mode}): CNN input")

        fig.suptitle("Graph Drawing pipeline: Kamada vs Spectral")
        plt.tight_layout()
        return fig

    mo.center(gpglDebug())
    return graph_grid_layout, unpack_graph


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Vertex loss check

    Sanity check to see whether there are a lot of duplicates. If there are, more elaborate duplicate handling must be added. If not, current normalization is fine.
    """)
    return


@app.cell
def _(generate_gcn_dataset, graph_grid_layout, mo, unpack_graph):
    _samples = generate_gcn_dataset(
        size=512, save_path="data/gpgl_debug_raw.pt", seed=13
    )

    def vertexLossStats():
        total_nodes = 0
        lost_nodes = 0

        for flat, _y, _label in _samples:
            adj, feats = unpack_graph(flat)

            _, dbg = graph_grid_layout(adj, feats, return_debug=True)

            pos = dbg["pos_int"].numpy()
            unique = set()
            for p in pos:
                coord = tuple(p)
                unique.add(coord)

            total_nodes += 8
            lost_nodes += 8 - len(unique)

        return mo.md(f"Lost nodes: **{lost_nodes}** over **512** graphs")

    vertexLossStats()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Graph Translations

    Benchmarks three ways to translate graphs to grids.

    - **Adjacency**: reshape the flat 8×8 feature/adjacency matrix to an 1x8x8 image
    - **Kamada**: place nodes on a 16×16 grid using Kamada-Kawai layout (Lyu 2019)
    - **Spectral**: do some eigenvector magic, built-in by NetworkX
    """)
    return


@app.cell
def _(
    Parallel,
    delayed,
    generate_gcn_dataset,
    mo,
    save_experiment,
    torch,
    train_and_evaluate,
    translate_cnn_dataset,
):
    _GRAPH_MODES = ["kamada", "adjacency", "spectral"]

    def _prep_gcn(size, seed, tag):
        raw = f"data/gcn_{tag}_raw.pt"
        generate_gcn_dataset(size=size, save_path=raw, seed=seed)
        for mode in _GRAPH_MODES:
            translate_cnn_dataset(raw, f"data/gcn_{tag}_{mode}.pt", graphMode=mode)

    def run_graph_experiment(
        sweep_sizes, learning_rates, runs_count, epochs, n_jobs, save_name=None
    ):
        val_size = 512
        for run_idx in range(runs_count):
            _prep_gcn(val_size, 10000 + run_idx, f"val_{run_idx}")
            _prep_gcn(val_size, 20000 + run_idx, f"test_{run_idx}")
            for size in sweep_sizes:
                _prep_gcn(size, run_idx, f"train_{size}_{run_idx}")

        def _run(size, lr, mode, run_idx):
            hist = train_and_evaluate(
                torch.load(
                    f"data/gcn_train_{size}_{run_idx}_{mode}.pt", weights_only=False
                ),
                torch.load(f"data/gcn_val_{run_idx}_{mode}.pt", weights_only=False),
                torch.load(f"data/gcn_test_{run_idx}_{mode}.pt", weights_only=False),
                "cnn",
                lr,
                epochs,
                run_name=f"graph_{mode}_s{size}_lr{lr}_r{run_idx}",
                seed=42 + run_idx,
            )
            return {"GraphMode": mode, "Size": size, "LR": lr, "Run": run_idx, **hist}

        jobs = [
            delayed(_run)(size, lr, mode, run_idx)
            for size in sweep_sizes
            for lr in learning_rates
            for mode in _GRAPH_MODES
            for run_idx in range(runs_count)
        ]
        gen = Parallel(
            n_jobs=n_jobs, prefer="processes", return_as="generator_unordered"
        )(jobs)
        all_histories = list(
            mo.status.progress_bar(
                gen, total=len(jobs), title="Graph translation comparison"
            )
        )

        cfg = {
            "sweep_sizes": sweep_sizes,
            "learning_rates": learning_rates,
            "runs_count": runs_count,
            "epochs": epochs,
        }
        if save_name:
            save_experiment(save_name, all_histories, cfg)
        return all_histories, cfg

    return (run_graph_experiment,)


@app.cell
def _(mo):

    graph_exp_name = "graph_translation"

    # Just manual controls for now
    graph_exp_params = dict(
        sweep_sizes=[128, 256, 512, 1024, 2048],
        learning_rates=[1e-3, 1e-2],
        runs_count=5,
        epochs=200,
        n_jobs=6,
    )
    ui_graph_run = mo.ui.run_button(label=f"Run '{graph_exp_name}' experiment")
    return graph_exp_name, graph_exp_params, ui_graph_run


@app.cell
def _(
    graph_exp_name,
    graph_exp_params,
    load_experiment,
    run_graph_experiment,
    ui_graph_run,
):
    if ui_graph_run.value:
        _hist, _cfg = run_graph_experiment(**graph_exp_params, save_name=graph_exp_name)
    else:
        _hist, _cfg = load_experiment(graph_exp_name)
    graph_histories = _hist or []
    graph_cfg = _cfg
    return graph_cfg, graph_histories


@app.cell
def _(
    MODEL_COLORS,
    graph_cfg,
    graph_exp_name,
    graph_histories,
    mo,
    np,
    pd,
    plt,
    ui_graph_run,
):
    def _plot_graph_results(histories):
        if not histories:
            return mo.md("_No results yet — click Run above._")
        df = pd.DataFrame(histories)
        modes = sorted(df["GraphMode"].unique())
        sizes = sorted(df["Size"].unique())

        # Best LR per mode+size, then aggregate test accuracy across runs
        rows = []
        for mode in modes:
            for size in sizes:
                sub = df[(df["GraphMode"] == mode) & (df["Size"] == size)]
                best_lr = sub.groupby("LR")["test_acc"].mean().idxmax()
                accs = sub[sub["LR"] == best_lr]["test_acc"]
                rows.append(
                    {"Mode": mode, "Size": size, "Mean": accs.mean(), "Std": accs.std()}
                )
        rdf = pd.DataFrame(rows)

        colors = [MODEL_COLORS["cnn"], MODEL_COLORS["mlp"], MODEL_COLORS["rnn"]]
        x = np.arange(len(sizes))
        width = 0.25
        fig, ax = plt.subplots(figsize=(8, 4))
        for i, mode in enumerate(modes):
            mdf = rdf[rdf["Mode"] == mode].sort_values("Size")
            ax.bar(
                x + (i - 1) * width,
                mdf["Mean"],
                width,
                yerr=mdf["Std"],
                capsize=4,
                label=mode,
                color=colors[i],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(sizes)
        ax.set_xlabel("Dataset Size")
        ax.set_ylabel("Mean Test Accuracy")
        ax.set_ylim(0, 1.15)
        ax.legend(title="Graph mode")
        ax.set_title("Kamada vs Spectral vs Adjacency CNN performance")
        ax.grid(axis="y", color="lightgray", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        return fig

    mo.vstack(
        [
            mo.md(f"### Results — `{graph_exp_name}`") if graph_cfg else mo.md(""),
            ui_graph_run,
            _plot_graph_results(graph_histories),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Hyperparameter Size Sweep

    Tests available parameter sizes
    """)
    return


@app.cell
def _(CNNPattern, mo):
    HP_SWEEP_NAME = "hp_sweep"
    HP_SWEEP_PARAMS = dict(
        patterns=[
            CNNPattern.HV_LINES,
            CNNPattern.DIAGONAL,
            CNNPattern.PARALLEL_DIAGONAL,
        ],
        # sweep_sizes=[128, 512, 1024],
        # learning_rates=[1e-2, 1e-3],
        sweep_sizes=[1024],
        learning_rates=[1e-3],
        distraction_sweep=[False],
        line_lengths=[3],
        runs_count=3,
        epochs=200,
        noise=0.15,
        n_jobs=6,
    )
    ui_hp_sweep_run = mo.ui.run_button(label=f"Run '{HP_SWEEP_NAME}' experiment")
    return HP_SWEEP_NAME, HP_SWEEP_PARAMS, ui_hp_sweep_run


@app.cell
def _(
    HP_SWEEP_NAME,
    HP_SWEEP_PARAMS,
    MODEL_TYPES,
    build_model,
    config,
    display_experiment,
    mo,
    np,
    pd,
    plt,
    run_or_load,
    ui_hp_sweep_run,
):
    from lightning.pytorch.utilities.model_summary import ModelSummary

    _param_sweep = {m: sorted(getattr(config, m).sweep.keys()) for m in MODEL_TYPES}

    _hp_params = {
        **HP_SWEEP_PARAMS,
        "param_sweep_per_model": _param_sweep,
        "model_types": ["cnn"],
    }
    _hist, _results, _cfg = run_or_load(
        HP_SWEEP_NAME, _hp_params, ui_hp_sweep_run.value
    )

    def _fmt_num(n):
        if n >= 1_000_000:
            return f"{n / 1_000_000:.1f}M"
        return f"{n / 1_000:.1f}K" if n >= 1_000 else str(int(n))

    def _plot_hp_curves(results):
        if not results:
            return mo.md("_No results yet._")
        df = pd.DataFrame(results)

        models = [m for m in MODEL_TYPES if f"{m}_test_mean" in df.columns]
        patterns = sorted(df["Pattern"].unique())
        pat_colors = {pat: plt.colormaps["tab10"](i) for i, pat in enumerate(patterns)}

        fig, axs = plt.subplots(
            1, len(models), figsize=(5 * len(models), 5), sharey=True, squeeze=False
        )

        for col, m in enumerate(models):
            ax = axs[0, col]
            param_targets = sorted(getattr(config, m).sweep.keys())
            x_pos = list(range(len(param_targets)))

            for pat in patterns:
                ys, errs = [], []
                for pt in param_targets:
                    sub = df[(df["Pattern"] == pat) & (df["Param Target"] == pt)]
                    if sub.empty:
                        ys.append(np.nan)
                        errs.append(0)
                    else:
                        best_idx = sub[f"{m}_test_mean"].idxmax()
                        ys.append(sub.loc[best_idx, f"{m}_test_mean"])
                        errs.append(sub.loc[best_idx, f"{m}_test_std"])

                xs, ys, errs = np.array(x_pos), np.array(ys), np.array(errs)
                ax.plot(xs, ys, marker="o", color=pat_colors[pat], label=pat)
                ax.fill_between(
                    xs, ys - errs, ys + errs, alpha=0.15, color=pat_colors[pat]
                )

            tick_labels = []
            for pt in param_targets:
                hp = getattr(config, m).sweep[pt]
                hidden = str(
                    hp.hidden_dims
                    if hasattr(hp, "hidden_dims")
                    else hp.hidden_dim
                    if hasattr(hp, "hidden_dim")
                    else hp.d_model
                )
                summary = ModelSummary(build_model(m, pt))
                params_str = _fmt_num(summary.trainable_parameters)
                flops_str = _fmt_num(summary.total_flops)
                tick_labels.append(f"{hidden}\n{params_str} params\n{flops_str} FLOPs")

            ax.set_xticks(x_pos)
            ax.set_xticklabels(tick_labels, fontsize=7, linespacing=1.5)
            ax.set_title(m.upper(), fontsize=11)
            ax.set_ylim(0, 1.05)
            ax.grid(axis="y", color="lightgray", linewidth=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel("Test Accuracy")
            ax.legend(title="Pattern", fontsize=8, loc="lower right")

        plt.tight_layout()
        return fig

    mo.vstack(
        [
            mo.md(f"### Results — `{HP_SWEEP_NAME}`"),
            ui_hp_sweep_run,
            _plot_hp_curves(_results),
            mo.md("#### Full result table"),
            display_experiment(_hist, _results, _cfg, name=HP_SWEEP_NAME),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
