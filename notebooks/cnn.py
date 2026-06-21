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
    from sklearn.model_selection import train_test_split

    # Improve resolution for Figma poster
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["savefig.format"] = "pdf"
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.serif"] = ["Liberation Serif", "Times New Roman", "DejaVu Serif"]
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
    from data_generation.cnn_gen import (
        CNNPattern,
        enumerate_configs,
        generate_cnn_dataset,
        generate_from_config_pool,
    )
    from data_generation.gcn_gen import generate_gcn_dataset
    from evaluation.archetype_eval import _build_model as eval_build_model
    from evaluation.archetype_eval import _get_trainer_callbacks as get_trainer_callback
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
        enumerate_configs,
        eval_build_model,
        generate_cnn_dataset,
        generate_from_config_pool,
        generate_gcn_dataset,
        mo,
        np,
        pd,
        pickle,
        plt,
        torch,
        train_test_split,
        translate_cnn_dataset,
        translate_gcn_dataset,
        translate_mlp_example_dataset,
        translate_rnn_dataset,
        translate_transformer_dataset,
    )


@app.cell
def _(mo):
    import io as _io

    # Util to download matplotlib figures as pdf
    def fig_with_download(fig, filename="figure.pdf"):
        import matplotlib.figure as _mpl_fig
    
        if not isinstance(fig, _mpl_fig.Figure):
            return fig
        
        buf = _io.BytesIO()
        fig.savefig(buf, format="pdf", bbox_inches="tight")
        buf.seek(0)
    
        return mo.vstack(
            [fig, mo.download(buf.read(), filename=filename, mimetype="application/pdf")],
            align="center",
        )

    return (fig_with_download,)


@app.cell
def _(config, fig_with_download, generate_cnn_dataset, plt, ui_noise):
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
        return fig_with_download(fig, filename=f"{name.replace(' ', '_')}.pdf")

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
def _(CNNPattern, fig_with_download, generate_cnn_dataset, plt):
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

    fig_with_download(visualize_all_patterns(), filename="all_patterns.pdf")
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
def _(plt):
    # Parameter size sweeping is not supported, using fixed ones for now
    PARAM_TARGETS = {
        "mlp": 10_000,
        "transformer": 20_000,
        "cnn": 1_000,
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
    return MODEL_COLORS, MODEL_TYPES, PARAM_TARGETS


@app.cell
def _(DataLoader, L, PyGDataLoader, eval_build_model, pd):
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

        model = eval_build_model(
            model_type, "classification", target_params, "spatial", learning_rate=lr
        )

        logger = L.pytorch.loggers.CSVLogger(save_dir="logs", name=run_name)

        callbacks = [
            L.pytorch.callbacks.EarlyStopping(
                monitor="val_metric",
                mode="max",
                patience=25,
                # min_delta=1e-4,
            ),
            L.pytorch.callbacks.ModelCheckpoint(
                monitor="val_metric",
                mode="max",
                save_top_k=1,
                save_last=False,
                filename="best-{epoch:02d}-{val_metric:.4f}",
            ),
        ]

        trainer = L.Trainer(
            min_epochs=100,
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


@app.cell
def _(
    generate_from_config_pool,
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
        pattern,
        num_samples,
        noise_std,
        seed,
        tag,
        config_pool,
        distraction=False,
    ):
        raw = f"data/cnn_{pattern.name.lower()}_{tag}_raw.pt"

        generate_from_config_pool(
            config_pool,
            num_samples,
            raw,
            noise_seed=seed,
            distraction=distraction,
            noise_std=noise_std,
        )

        return {
            model: trans(raw, raw.replace("_raw", f"_{model}"))
            for model, trans in TRANSLATORS.items()
        }

    return (prepare_datasets,)


@app.cell
def _(MODEL_TYPES, np, pd):
    _GROUP_KEYS = [
        "Pattern",
        "Size",
        "LR",
        "Distraction",
        "Noise",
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
            if isinstance(key_tuple, tuple):
                row = dict(zip(keys, key_tuple))
            else:
                row = {keys[0]: key_tuple}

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
                t_min = np.min(test_accs) if test_accs else 0.0
                t_max = np.max(test_accs) if test_accs else 0.0
                row[f"{model.upper()} Val Acc"] = f"{v_mean:.2%} ±{v_std:.2%}"
                row[f"{model.upper()} Test Acc"] = f"{t_mean:.2%} ±{t_std:.2%}"
                row[f"{model}_mean"] = v_mean
                row[f"{model}_std"] = v_std
                row[f"{model}_test_mean"] = t_mean
                row[f"{model}_test_std"] = t_std
                row[f"{model}_test_min"] = t_max
                row[f"{model}_test_max"] = t_min
            results.append(row)

        return results

    return (aggregate_results,)


@app.cell
def _(
    CNNPattern,
    Parallel,
    delayed,
    enumerate_configs,
    mo,
    np,
    prepare_datasets,
    save_experiment,
    torch,
    train_and_evaluate,
    train_test_split,
):
    def run_experiment(
        patterns: list[CNNPattern],
        sweep_sizes: list[int],
        learning_rates: list[float],
        distraction_sweep: list[bool],
        runs_count: int,
        epochs: int,
        noise_levels: list[float],
        n_jobs: int,
        param_sweep_per_model: dict[str, list[int]],
        model_types: list[str],
        val_size: int = 512,
        save_name: str | None = None,
    ) -> tuple[list[dict], dict]:
        """
        Experiment function, runs a sweep
        """

        for run_idx in range(runs_count):
            # From https://numpy.org/doc/2.1/reference/random/generator.html
            root_random = np.random.SeedSequence(entropy=42 + run_idx)
            config_seq, train_seq, val_seq, test_seq = root_random.spawn(4)

            config_seed = int(config_seq.generate_state(1)[0])
            train_seed = int(train_seq.generate_state(1)[0])
            val_seed = int(val_seq.generate_state(1)[0])
            test_seed = int(test_seq.generate_state(1)[0])

            for distraction in distraction_sweep:
                dist_tag = "distraction" if distraction else "clean"

                for pattern in patterns:
                    all_cfgs = enumerate_configs(pattern)
                    all_y = [cfg.y for cfg in all_cfgs]

                    # Train 60%, Val 20%, Test 20%

                    # Split train and (val + test)
                    train_pool, temp_pool = train_test_split(
                        all_cfgs,
                        test_size=0.4,
                        stratify=all_y,
                        random_state=config_seed,
                    )

                    # Split test & Val (20/20)
                    temp_y = [cfg.y for cfg in temp_pool]
                    val_pool, test_pool = train_test_split(
                        temp_pool,
                        test_size=0.5,
                        stratify=temp_y,
                        random_state=config_seed,
                    )

                    for noise in noise_levels:
                        noise_tag = f"noise{int(round(noise * 100))}"
                    
                        for split_seed, split_name, pool in [
                            (val_seed, f"val_r{run_idx}_{dist_tag}_{noise_tag}", val_pool),
                            (test_seed, f"test_r{run_idx}_{dist_tag}_{noise_tag}", test_pool),
                        ]:
                            prepare_datasets(
                                pattern,
                                val_size,
                                noise,
                                seed=split_seed,
                                tag=split_name,
                                config_pool=pool,
                                distraction=distraction,
                            )

                        for size in sweep_sizes:
                            prepare_datasets(
                                pattern,
                                size,
                                noise,
                                seed=train_seed,
                                tag=f"train_r{run_idx}_{size}_{dist_tag}_{noise_tag}",
                                config_pool=train_pool,
                                distraction=distraction,
                            )

        def _run_single(
            pattern_name,
            size,
            lr,
            model_type,
            run_idx,
            distraction,
            param_target,
            noise,
        ):
            dist_tag = "distraction" if distraction else "clean"
            noise_tag = f"noise{int(round(noise * 100))}"
            base = f"data/cnn_{pattern_name.lower()}"

            train_path = f"{base}_train_r{run_idx}_{size}_{dist_tag}_{noise_tag}_{model_type}.pt"
            val_path = f"{base}_val_r{run_idx}_{dist_tag}_{noise_tag}_{model_type}.pt"
            test_path = f"{base}_test_r{run_idx}_{dist_tag}_{noise_tag}_{model_type}.pt"

            run_name = (
                f"{model_type}_{pattern_name}_s{size}_lr{lr}"
                f"_d{distraction}_r{run_idx}_p{param_target}_n{int(round(noise * 100))}"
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
                "Noise": noise,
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
                param_target,
                noise,
            )
            for pattern in patterns
            for size in sweep_sizes
            for lr in learning_rates
            for model in model_types
            for param_target in param_sweep_per_model[model]
            for run_idx in range(runs_count)
            for distraction in distraction_sweep
            for noise in noise_levels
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
            "runs_count": runs_count,
            "epochs": epochs,
            "noise_levels": noise_levels,
            "model_types": model_types,
            "param_sweep_per_model": param_sweep_per_model,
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
        options=[
            "16",
            "32",
            "64",
            "128",
            "256",
            "512",
            "1024",
            "2048",
            "4096",
            "8192",
            "16384",
            "32768",
            "65536",
            "1000",
            "5000",
            "10000",
            "20000",
            "30000",
        ],
        value=["512", "1024"],
        label="Dataset Sizes (Sweep)",
    )
    ui_distraction = mo.ui.multiselect(
        options=["False", "True"],
        value=["False"],
        label="Distraction Variants",
    )
    ui_noise = mo.ui.slider(
        start=0.0, stop=1.0, step=0.05, value=0.15, label="Feature Noise (Std, for pattern viz)"
    )
    ui_noise_levels = mo.ui.multiselect(
        options=["0.0", "0.05", "0.1", "0.2", "0.4", "0.8"],
        value=["0.0", "0.2", "0.4"],
        label="Noise Levels to Sweep",
    )
    ui_epochs = mo.ui.slider(
        start=1, stop=300, step=5, value=200, label="Training Epochs"
    )
    ui_lr_values = mo.ui.multiselect(
        options=["0.0001", "0.001", "0.01", "0.1"],
        value=["0.001"],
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
        label="Experiment name",
    )
    ui_run = mo.ui.run_button(label="Run Experiment")
    ui_load = mo.ui.dropdown(
        options=["(adhoc)"] + list_experiments(),
        value="(adhoc)",
        label="Show saved experiment",
    )

    def _param_opts(sweep):
        return [str(k) for k in sorted(sweep.keys())]

    ui_param_mlp = mo.ui.multiselect(
        options=_param_opts(config.mlp.sweep),
        value=[str(PARAM_TARGETS["mlp"])],
        label="MLP",
    )
    ui_param_cnn = mo.ui.multiselect(
        options=_param_opts(config.cnn.sweep),
        value=[str(PARAM_TARGETS["cnn"])],
        label="CNN",
    )
    ui_param_rnn = mo.ui.multiselect(
        options=_param_opts(config.rnn.sweep),
        value=[str(PARAM_TARGETS["rnn"])],
        label="RNN",
    )
    ui_param_gcn = mo.ui.multiselect(
        options=_param_opts(config.gcn.sweep),
        value=[str(PARAM_TARGETS["gcn"])],
        label="GCN",
    )
    ui_param_transformer = mo.ui.multiselect(
        options=_param_opts(config.transformer.sweep),
        value=[str(PARAM_TARGETS["transformer"])],
        label="Transformer",
    )

    mo.vstack(
        [
            mo.md("### Global Settings for the experiment"),
            ui_patterns,
            ui_samples,
            ui_distraction,
            ui_noise,
            ui_noise_levels,
            ui_epochs,
            ui_lr_values,
            ui_runs,
            ui_n_jobs,
            ui_exp_name,
            mo.md(
                "#### Param targets per model (select multiple for HP sweep, empty = skip)"
            ),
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
        ui_load,
        ui_lr_values,
        ui_n_jobs,
        ui_noise,
        ui_noise_levels,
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
def _(CNNPattern, enumerate_configs, mo, pd, ui_patterns):
    _rows = []
    for _pname in ui_patterns.value:
        _pat = CNNPattern[_pname]
        _cfgs = enumerate_configs(_pat)
        _c0 = sum(1 for cfg in _cfgs if cfg.y == 0)
        _c1 = sum(1 for cfg in _cfgs if cfg.y == 1)
        _n_train = int(_c0 * 0.6)
        _n_val = (_c0 - _n_train) // 2
        _n_test = _c0 - _n_train - _n_val
        _rows.append(
            {
                "Pattern": _pat.type,
                "Total": len(_cfgs),
                "Cls 0": _c0,
                "Cls 1": _c1,
                "Train/cls": _n_train,
                "Val/cls": _n_val,
                "Test/cls": _n_test,
                "Train": _n_train * 2,
                "Val": _n_val * 2,
                "Test": _n_test * 2,
            }
        )
    mo.vstack(
        [
            mo.md("#### Config pool sizes (60/20/20 split per class)"),
            mo.ui.table(
                pd.DataFrame(_rows).to_dict("records") if _rows else [],
                selection=None,
            ),
        ]
    )
    return


@app.cell
def _(
    CNNPattern,
    mo,
    run_experiment,
    set_current,
    ui_distraction,
    ui_epochs,
    ui_exp_name,
    ui_lr_values,
    ui_n_jobs,
    ui_noise_levels,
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
    mo.stop(not ui_noise_levels.value, mo.md("Please select at least one noise level."))
    mo.stop(not ui_exp_name.value.strip(), mo.md("Please provide an experiment name."))

    _param_sweep = {
        m: [int(v) for v in ui.value]
        for m, ui in [
            ("mlp", ui_param_mlp),
            ("cnn", ui_param_cnn),
            ("rnn", ui_param_rnn),
            ("gcn", ui_param_gcn),
            ("transformer", ui_param_transformer),
        ]
        if ui.value
    }
    mo.stop(
        not _param_sweep,
        mo.md("Please select at least one param target for at least one model."),
    )
    _hist, _cfg = run_experiment(
        patterns=[CNNPattern[name] for name in ui_patterns.value],
        sweep_sizes=[int(s) for s in ui_samples.value],
        learning_rates=[float(lr) for lr in ui_lr_values.value],
        distraction_sweep=[v == "True" for v in ui_distraction.value],
        runs_count=ui_runs.value,
        epochs=ui_epochs.value,
        noise_levels=[float(n) for n in ui_noise_levels.value],
        n_jobs=ui_n_jobs.value,
        save_name=ui_exp_name.value,
        model_types=list(_param_sweep.keys()),
        param_sweep_per_model=_param_sweep,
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
def _(
    CNNPattern,
    MODEL_COLORS,
    MODEL_TYPES,
    config,
    eval_build_model,
    np,
    pd,
    plt,
):
    # Disclaimer: generative AI was used to generate the plotting  code
    # Prompt: aggregate results function + "Want to plot the history of the first run and a bar plot of the best runs and the gap between the CNN and the best performing alternative model. Keep the code simple"
    def _variant_cols(df):
        return [k for k in ["Pattern", "Size", "Distraction"] if k in df.columns]

    def variant_label(row):
        dist = "dist" if row["Distraction"] else "clean"
        return f"{row['Pattern']} – {row['Size']} – {dist}"

    def plot_history(histories, selection):
        """Training loss & validation accuracy curves for run 0 of a single config."""
        if not histories or not selection:
            return None

        parts = dict(p.split("=", 1) for p in selection.split(" | ") if "=" in p)
        pattern = selection.split(" | ", 1)[0]
        filt = {
            "Pattern": pattern,
            "Size": int(parts["size"]),
            "LR": float(parts["lr"]),
            "Distraction": parts["distraction"] == "True",
            "Run": int(parts["run"]),
        }
        if "param" in parts and parts["param"] != "default":
            filt["Param Target"] = int(parts["param"])

        runs = {
            h["Model"]: h
            for h in histories
            if all(h.get(k) == v for k, v in filt.items())
        }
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

        axs[0].set_title(f"Train Loss — {title}", fontsize=8)
        axs[0].set_xlabel("Epoch", fontsize=8)
        axs[0].set_ylabel("Training Loss", fontsize=8)
        axs[0].tick_params(labelsize=7)
        axs[0].legend(fontsize=7)

        axs[1].set_title(f"Val Accuracy — {title}", fontsize=8)
        axs[1].set_xlabel("Epoch", fontsize=8)
        axs[1].set_ylabel("Validation Accuracy", fontsize=8)
        axs[1].set_ylim(0, 1.05)
        axs[1].tick_params(labelsize=7)
        axs[1].legend(fontsize=7)

        plt.tight_layout()
        return fig

    def _best_per_variant(df):
        cols = _variant_cols(df)
        result = []
        for _, v in df[cols].drop_duplicates().iterrows():
            subset = df
            for c in cols:
                subset = subset[subset[c] == v[c]]
            result.append((variant_label(v), v, subset))
        return result

    def _pat_display(name):
        return CNNPattern[name].type if name in CNNPattern.__members__ else name

    def plot_bars(results, selected_variants=None, selected_noise=None, selected_models=None, show_size=True, show_name=True, show_baseline=True, show_labels=False):
        if not results:
            return None
        df = pd.DataFrame(results)
        if selected_noise is not None and "Noise" in df.columns:
            df = df[df["Noise"] == selected_noise]
        if df.empty:
            return None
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

        # Order groups: HV variants first, then Diagonal, then Parallel Diagonal
        def _pattern_sort_key(row):
            name = row["pattern"]
            if "PARALLEL" in name:
                return 2
            if "DIAGONAL" in name:
                return 1
            return 0

        rows.sort(key=_pattern_sort_key)

        size_only = show_size and not show_name

        def _make_label(r):
            parts = []
            if show_name:
                parts.append(_pat_display(r["pattern"]))
            if show_size and not size_only:
                parts.append(f"Size: {r['size']}")
            elif size_only:
                parts.append(str(r["size"]))
            if r["distraction"]:
                parts.append("(distraction)")
            return "\n".join(parts) if parts else str(r["size"])

        labels = [_make_label(r) for r in rows]

        _models = [m for m in MODEL_TYPES if selected_models is None or m in selected_models]
        x = np.arange(len(labels))
        width = 0.8 / max(len(_models), 1)
        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.8), 5))
        base_font_size = 14

        for i, m in enumerate(_models):
            offset = (i - len(_models) / 2 + 0.5) * width
            means = [r[m][0] * 100 for r in rows]
            stds = [r[m][1] * 100 for r in rows]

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
                zorder=2,
            )

            if show_labels:
                for rect, acc, std in zip(bars, means, stds):
                    ax.text(
                        rect.get_x() + rect.get_width() / 2,
                        rect.get_height() + std + 1.0,
                        f"{acc:.0f}%",
                        ha="center",
                        va="bottom",
                        fontsize=12,
                        color="#333",
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=base_font_size)
        ax.set_ylabel("Test Accuracy (%)", fontsize=base_font_size, labelpad=8)

        if size_only:
            ax.set_xlabel("Training set size", fontsize=base_font_size)

        ax.tick_params(axis="y", labelsize=base_font_size)

        if show_baseline:
            ax.axhline(
                50,
                color="gray",
                linestyle="--",
                linewidth=0.8,
                zorder=0,
            )

        yticks = list(range(0, 101, 10))
        ax.set_yticks(yticks)
        ax.set_ylim(0, 108 if show_labels else 100)
        legend = ax.legend(title="Model", frameon=True, loc="lower right", fontsize=base_font_size)
        legend.get_title().set_fontsize(base_font_size)
        ax.grid(axis="y", color="lightgray", linewidth=0.5, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

        plt.tight_layout()
        return fig

    def plot_size_curves(results, model="rnn", selected_patterns=None):
        """Accuracy vs dataset size for a single model, one line per pattern."""
        if not results:
            return None
        df = pd.DataFrame(results)
        if f"{model}_test_mean" not in df.columns:
            return None

        patterns = df["Pattern"].unique()
        if selected_patterns:
            patterns = [p for p in patterns if p in selected_patterns]
        if not patterns:
            return None

        sizes = sorted(df["Size"].unique())
        colors = plt.colormaps["tab10"]

        fig, ax = plt.subplots(figsize=(7, 4))

        for i, pattern in enumerate(patterns):
            subset = df[df["Pattern"] == pattern]
            ys, stds = [], []
            for size in sizes:
                size_sub = subset[subset["Size"] == size]
                if size_sub.empty or size_sub[f"{model}_test_mean"].isna().all():
                    ys.append(np.nan)
                    stds.append(np.nan)
                else:
                    best_idx = size_sub[f"{model}_test_mean"].idxmax()
                    ys.append(size_sub.loc[best_idx, f"{model}_test_mean"])
                    stds.append(size_sub.loc[best_idx, f"{model}_test_std"])

            ys = np.array(ys)
            stds = np.array(stds)
            color = colors(i % 10)

            pat_display = (
                CNNPattern[pattern].type
                if pattern in CNNPattern.__members__
                else pattern
            )
            ax.plot(sizes, ys, marker="o", color=color, label=pat_display)
            ax.fill_between(sizes, ys - stds, ys + stds, alpha=0.15, color=color)

        ax.axhline(
            0.5, color="gray", linewidth=0.8, linestyle="--", label="Random baseline"
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels(sizes, fontsize=7)
        ax.set_xlabel("Dataset Size", fontsize=8)
        ax.set_ylabel("Test Accuracy", fontsize=8)
        ax.set_title(f"{model.upper()} — accuracy vs dataset size", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(title="Pattern", fontsize=7)
        ax.grid(axis="y", color="lightgray", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        return fig

    def _fmt_num(n):
        if n >= 1_000_000:
            return f"{n / 1_000_000:.1f}M"
        return f"{n / 1_000:.1f}K" if n >= 1_000 else str(int(n))

    def plot_hp_curves(results, model, selected_variants=None):
        """One figure per model: architecture x-axis, accuracy y-axis, one line per dataset."""
        if not results:
            return None
        df = pd.DataFrame(results)
        if f"{model}_test_mean" not in df.columns or "Param Target" not in df.columns:
            return None

        # Only keep param targets that have at least one real score for this model
        all_pts = sorted(df["Param Target"].unique())
        param_targets = [
            pt
            for pt in all_pts
            if df[df["Param Target"] == pt][f"{model}_test_mean"].gt(0).any()
        ]
        if not param_targets:
            return None

        variant_cols = _variant_cols(df)
        variant_rows = df[variant_cols].drop_duplicates()
        variant_items = [(variant_label(r), r) for _, r in variant_rows.iterrows()]
        if selected_variants:
            variant_items = [
                (lbl, r) for lbl, r in variant_items if lbl in selected_variants
            ]
        if not variant_items:
            return None

        # Build x-axis tick labels: hidden dims + params + FLOPs
        from lightning.pytorch.utilities.model_summary import ModelSummary

        sweep = getattr(config, model).sweep
        tick_labels = []
        for pt in param_targets:
            hp = sweep.get(int(pt))
            if hp is None:
                tick_labels.append(_fmt_num(int(pt)))
                continue
            if model == "cnn":
                dims = hp.hidden_dims
                hidden_str = (
                    str(dims[0]) if len(dims) == 1 else ", ".join(str(d) for d in dims)
                )
            elif hasattr(hp, "hidden_dims"):
                hidden_str = str(list(hp.hidden_dims))
            elif hasattr(hp, "hidden_dim"):
                hidden_str = str(hp.hidden_dim)
            else:
                hidden_str = str(hp.d_model)

            summary = ModelSummary(
                eval_build_model(model, "classification", pt, "spatial")
            )
            params_str = _fmt_num(summary.trainable_parameters)
            flops_str = _fmt_num(summary.total_flops)
            tick_labels.append(f"{hidden_str}\n{params_str} params\n{flops_str} FLOPs")

        x_pos = list(range(len(param_targets)))
        colors = plt.colormaps["tab10"]
        fig, ax = plt.subplots(figsize=(max(5, len(param_targets) * 1.5), 5))

        for i, (lbl, v_row) in enumerate(variant_items):
            subset = df.copy()
            for c in variant_cols:
                subset = subset[subset[c] == v_row[c]]

            ys, mins, maxs = [], [], []
            for pt in param_targets:
                sub = subset[subset["Param Target"] == pt]
                if sub.empty or sub[f"{model}_test_mean"].isna().all():
                    ys.append(np.nan)
                    mins.append(np.nan)
                    maxs.append(np.nan)
                else:
                    best_idx = sub[f"{model}_test_mean"].idxmax()
                    ys.append(sub.loc[best_idx, f"{model}_test_mean"])
                    mins.append(sub.loc[best_idx, f"{model}_test_min"])
                    maxs.append(sub.loc[best_idx, f"{model}_test_max"])

            xs = np.array(x_pos, dtype=float)
            ys = np.array(ys)
            mins = np.array(mins)
            maxs = np.array(maxs)
            color = colors(i % 10)

            # Legend: pattern display name + size only
            pat_display = (
                CNNPattern[v_row["Pattern"]].type if "Pattern" in v_row.index else ""
            )
            size_str = str(int(v_row["Size"])) if "Size" in v_row.index else ""
            legend_lbl = (
                f"{pat_display} of size {size_str}" if size_str else pat_display
            )

            ax.plot(xs, ys, marker="o", color=color, label=legend_lbl)
            ax.fill_between(xs, mins, maxs, alpha=0.15, color=color)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(tick_labels, fontsize=7, linespacing=1.5)
        ax.set_xlabel("Architecture", fontsize=8)
        ax.set_ylabel("Test Accuracy", fontsize=8)
        ax.set_title(f"{model.upper()} — param sweep", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(title="Dataset", fontsize=7, loc="lower right")
        ax.grid(axis="y", color="lightgray", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()

        return fig

    return (
        plot_bars,
        plot_history,
        plot_hp_curves,
        plot_size_curves,
        variant_label,
    )


@app.cell
def _(
    MODEL_TYPES,
    fig_with_download,
    mo,
    pd,
    plot_bars,
    plot_hp_curves,
    plot_size_curves,
    ui_size_curve_model,
    variant_label,
):
    def display_experiment(
        histories, results, run_config, name=None, selected_variants=None, selected_noise=None, selected_models=None, show_size=True, show_name=True, show_baseline=True, show_labels=False
    ):
        """Build a standard results display block (bars, gap, table, config)."""
        if not histories:
            return mo.md("_No experiment loaded, run one above or pick a saved file._")

        df = pd.DataFrame(results)
        cols = [c for c in ["Pattern", "Size", "Distraction"] if c in df.columns]
        variant_labels = [
            variant_label(r) for _, r in df[cols].drop_duplicates().iterrows()
        ]

        fig_bars = plot_bars(
            results,
            selected_variants if selected_variants is not None else variant_labels,
            selected_noise=selected_noise,
            selected_models=selected_models,
            show_size=show_size,
            show_name=show_name,
            show_baseline=show_baseline,
            show_labels=show_labels,
        )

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

        hp_blocks = []
        if results and "Param Target" in pd.DataFrame(results).columns:
            hp_blocks.append(mo.md("#### Param sweep — accuracy vs model size"))
            _run_models = {h["Model"] for h in histories}
            swept_models = [m for m in MODEL_TYPES if m in _run_models]
            for m in swept_models:
                fig_hp = plot_hp_curves(results, m, selected_variants=selected_variants)
                if fig_hp is not None:
                    hp_blocks.append(fig_with_download(fig_hp, filename=f"hp_sweep_{m}.pdf"))

        _fig_size = plot_size_curves(results, model=ui_size_curve_model.value)

        return mo.vstack(
            [
                header,
                fig_with_download(fig_bars, filename="bar_chart.pdf") if fig_bars else mo.md("_No bar plot._"),
                *hp_blocks,
                mo.md("#### Detailed results"),
                mo.ui.table(display_rows, selection=None),
                mo.md("#### Best learning rate per Model & Pattern"),
                mo.ui.table(best_rows, selection=None),
                mo.md("#### Run configuration"),
                mo.ui.table([run_config] if run_config else [], selection=None),
                fig_with_download(_fig_size, filename="size_curve.pdf") if _fig_size else mo.md("_No data._"),
            ]
        )

    return (display_experiment,)


@app.cell
def _(MODEL_TYPES, mo, pd, results, variant_label):
    _df = pd.DataFrame(results) if results else pd.DataFrame()
    _cols = [
        c for c in ["Pattern", "Size", "Distraction", "Line Length"] if c in _df.columns
    ]
    _labels = (
        [variant_label(r) for _, r in _df[_cols].drop_duplicates().iterrows()]
        if not _df.empty
        else []
    )
    _noise_opts = (
        sorted(_df["Noise"].unique().tolist()) if "Noise" in _df.columns else []
    )
    ui_bar_filter = mo.ui.multiselect(
        options=_labels, value=_labels, label="Bar chart variants"
    )
    ui_noise_filter = mo.ui.dropdown(
        options=["(all)"] + [str(n) for n in _noise_opts],
        value="(all)",
        label="Noise level",
    )
    ui_model_filter = mo.ui.multiselect(
        options=MODEL_TYPES,
        value=MODEL_TYPES,
        label="Models to show",
    )
    ui_size_curve_model = mo.ui.dropdown(
        options=MODEL_TYPES,
        value="rnn",
        label="Model to inspect",
    )
    ui_bars_show_size = mo.ui.checkbox(value=True, label="Show size in x-labels")
    ui_bars_show_name = mo.ui.checkbox(value=True, label="Show dataset name in x-labels")
    ui_bars_show_baseline = mo.ui.checkbox(value=True, label="Show random baseline (50%)")
    ui_bars_show_labels = mo.ui.checkbox(value=False, label="Show % above bars")

    mo.vstack([ui_bar_filter, ui_noise_filter, ui_model_filter, ui_size_curve_model,
               mo.hstack([ui_bars_show_size, ui_bars_show_name, ui_bars_show_baseline, ui_bars_show_labels])])
    return (
        ui_bar_filter,
        ui_bars_show_baseline,
        ui_bars_show_labels,
        ui_bars_show_name,
        ui_bars_show_size,
        ui_model_filter,
        ui_noise_filter,
        ui_size_curve_model,
    )


@app.cell
def _(
    active_name,
    display_experiment,
    histories,
    results,
    run_config,
    ui_bar_filter,
    ui_bars_show_baseline,
    ui_bars_show_labels,
    ui_bars_show_name,
    ui_bars_show_size,
    ui_model_filter,
    ui_noise_filter,
):
    _noise = (
        float(ui_noise_filter.value)
        if ui_noise_filter.value != "(all)"
        else None
    )
    display_experiment(
        histories,
        results,
        run_config,
        name=active_name,
        selected_variants=ui_bar_filter.value,
        selected_noise=_noise,
        selected_models=ui_model_filter.value,
        show_size=ui_bars_show_size.value,
        show_name=ui_bars_show_name.value,
        show_baseline=ui_bars_show_baseline.value,
        show_labels=ui_bars_show_labels.value,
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
                    f"{h['Pattern']} | size={h['Size']} "
                    f"| distraction={h['Distraction']} | lr={h['LR']} "
                    f"| param={h.get('Param Target', 'default')} | run={h['Run']}"
                )
                for h in histories
            }
        )
        ui_history_select = mo.ui.dropdown(
            options=_options,
            value=_options[-1] if _options else None,
            label="Inspect training curves",
        )
    ui_history_select
    return (ui_history_select,)


@app.cell
def _(fig_with_download, histories, mo, plot_history, ui_history_select):
    if ui_history_select is None:
        _block = mo.md("")
    else:
        _fig = plot_history(histories, ui_history_select.value)
        _block = fig_with_download(_fig, filename="training_curves.pdf") if _fig else mo.md("_No matching runs._")
    _block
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
def _(fig_with_download, generate_gcn_dataset, mo, plt, torch):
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
        c0, c1 = None, None
        for s in samples:
            if s[1] == 0 and c0 is None:
                c0 = s
            if s[1] == 1 and c1 is None:
                c1 = s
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

    mo.center(fig_with_download(gpglDebug(), filename="gpgl_debug.pdf"))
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
    fig_with_download,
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
            fig_with_download(_plot_graph_results(graph_histories), filename="graph_results.pdf"),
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Plots for paper
    """)
    return


@app.cell
def _(MODEL_TYPES, mo, pd, results):
    _df = pd.DataFrame(results) if results else pd.DataFrame()
    _sizes = sorted(_df["Size"].unique().tolist()) if "Size" in _df.columns else []
    _large_default = [str(s) for s in _sizes if s >= 16384] or ([str(_sizes[-1])] if _sizes else [])

    ui_noise_plot_size = mo.ui.multiselect(
        options=[str(s) for s in _sizes],
        value=_large_default,
        label="Dataset sizes to compare",
    )
    ui_noise_plot_models = mo.ui.multiselect(
        options=MODEL_TYPES,
        value=MODEL_TYPES,
        label="Models to show",
    )

    mo.vstack([
        mo.md("### Noise Robustness"),
        ui_noise_plot_size,
        ui_noise_plot_models,
    ])
    return ui_noise_plot_models, ui_noise_plot_size


@app.cell
def _(
    MODEL_COLORS,
    fig_with_download,
    mo,
    np,
    pd,
    plt,
    results,
    ui_noise_plot_models,
    ui_noise_plot_size,
):
    def _plot_noise_robustness():
        if not results:
            return mo.md("_No experiment data loaded._")
        df = pd.DataFrame(results)
        noise_levels_sorted = sorted(df["Noise"].unique())

        selected_sizes = [int(s) for s in ui_noise_plot_size.value]
        selected_models = ui_noise_plot_models.value

        linestyles = ["-", "--", "-.", ":"]
        markers = {"mlp": "o", "cnn": "s", "rnn": "^", "gcn": "D", "transformer": "v"}
    
        fig, ax = plt.subplots(figsize=(9, 5))
    
        for model_type in selected_models:
            col_mean = f"{model_type}_test_mean"
            col_min = f"{model_type}_test_min"
            col_max = f"{model_type}_test_max"
            if col_mean not in df.columns:
                continue
            
            color = MODEL_COLORS[model_type]
            for size_idx, size in enumerate(selected_sizes):
                size_df = df[df["Size"] == size] if "Size" in df.columns else df
                ys, ymins, ymaxs = [], [], []
                for noise in noise_levels_sorted:
                    noise_df = size_df[size_df["Noise"] == noise]
                    valid = noise_df[noise_df[col_mean] > 0]
                    if valid.empty:
                        ys.append(np.nan)
                        ymins.append(np.nan)
                        ymaxs.append(np.nan)
                    else:
                        best_row = valid.loc[valid[col_mean].idxmax()]
                        ys.append(best_row[col_mean] * 100)
                        ymins.append(best_row[col_min] * 100)
                        ymaxs.append(best_row[col_max] * 100)
                    
                ys = np.array(ys)
                ymins = np.array(ymins)
                ymaxs = np.array(ymaxs)
                ls = linestyles[size_idx % len(linestyles)]
                lbl = (
                    f"{model_type.upper()} (n={size})"
                    if len(selected_sizes) > 1
                    else model_type.upper()
                )
                ax.plot(noise_levels_sorted, ys, marker=markers[model_type], color=color, linestyle=ls, label=lbl)
                ax.fill_between(noise_levels_sorted, ymins, ymaxs, alpha=0.1, color=color)

        font_base = 16

        ax.set_xlabel("Noise Level", fontsize=font_base)
        ax.set_ylabel("Test Accuracy (%)", fontsize=font_base)
        ax.set_ylim(45, 105)
        ax.set_xticks(noise_levels_sorted)
        ax.tick_params(labelsize=font_base)
        ax.legend(fontsize=font_base, loc="lower left")
        ax.grid(axis="y", color="lightgray", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        return fig

    fig_with_download(_plot_noise_robustness(), filename="exp4_noise_robustness.pdf")
    return


@app.cell
def _(CNNPattern, enumerate_configs, fig_with_download, np, plt):
    def plot_frequency_maps_paper():
        patterns = [
            (CNNPattern.HV_LINES, "Horizontal & Vertical"),
            (CNNPattern.DIAGONAL, "Diagonal"),
            (CNNPattern.PARALLEL_DIAGONAL, "Parallel Diagonal"),
        ]

        fig, axs = plt.subplots(3, 2, figsize=(3, 4.5), gridspec_kw={"wspace": 0.2})

        for ax, label in zip(axs[0], ["Class 0", "Class 1"]):
            ax.set_title(label, fontsize=8, pad=4)

        for row_idx, (pattern, row_label) in enumerate(patterns):
            configs = enumerate_configs(pattern)
            acc = {0: np.zeros((8, 8)), 1: np.zeros((8, 8))}
            cnt = {0: 0, 1: 0}
            for cfg in configs:
                grid = np.zeros((8, 8))
                for r, c in cfg.primary:
                    grid[r, c] = 1.0
                for r, c in cfg.secondary:
                    grid[r, c] = 1.0
                acc[cfg.y] += grid
                cnt[cfg.y] += 1
            avg = {cls: acc[cls] / cnt[cls] for cls in (0, 1)}

            for col_idx, (cls_id, cmap) in enumerate([(0, "Blues"), (1, "Oranges")]):
                ax = axs[row_idx, col_idx]
                ax.imshow(avg[cls_id], cmap=cmap, interpolation="nearest", vmin=0)
                ax.axis("off")

            axs[row_idx, 0].text(
                -0.15, 0.5,
                row_label,
                transform=axs[row_idx, 0].transAxes,
                fontsize=7,
                rotation=90,
                va="center",
                ha="right",
            )

        plt.tight_layout(pad=0.5)
        return fig

    fig_with_download(plot_frequency_maps_paper(), filename="frequency_maps.pdf")
    return


@app.cell
def _(CNNPattern, enumerate_configs, fig_with_download, mo, np, plt):
    from matplotlib.colors import LinearSegmentedColormap

    _class_cmap = LinearSegmentedColormap.from_list(
        "class_cmap", ["darkorange", "white", "steelblue"]
    )

    def _build_coactivation_data():
        pattern = CNNPattern.PARALLEL_DIAGONAL
        configs = enumerate_configs(pattern)
        cov = {0: np.zeros((64, 64)), 1: np.zeros((64, 64))}
        cnt = {0: 0, 1: 0}
    
        for cfg in configs:
            grid = np.zeros(64)
        
            for r, c in cfg.primary:
                grid[r * 8 + c] = 1.0
            
            for r, c in cfg.secondary:
                grid[r * 8 + c] = 1.0
            
            cov[cfg.y] += np.outer(grid, grid)
            cnt[cfg.y] += 1
        
        avg_cov = {cls: cov[cls] / cnt[cls] for cls in (0, 1)}
        return avg_cov, cnt

    _tick_pos = list(range(0, 64, 8)) + [63]
    _tick_lbl = [str(t) for t in _tick_pos]

    def _style_coact_ax(ax, fig, data, cmap, vmin=None, vmax=None):
        kwargs = dict(interpolation="nearest", cmap=cmap)
        if vmin is not None:
            kwargs.update(vmin=vmin, vmax=vmax)
        im = ax.imshow(data, **kwargs)
        fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
        ax.set_xticks(_tick_pos)
        ax.set_xticklabels(_tick_lbl, fontsize=12)
        ax.set_yticks(_tick_pos)
        ax.set_yticklabels(_tick_lbl, fontsize=12)

    def plot_coact_per_class():
        """Class 0 and Class 1 co-activation maps side by side."""
        avg_cov, cnt = _build_coactivation_data()
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.8))
        _style_coact_ax(axs[0], fig, avg_cov[0], "Blues")
        _style_coact_ax(axs[1], fig, avg_cov[1], "Oranges")
        plt.suptitle(
            "Parallel Diagonal — pairwise pixel co-activation per class (64×64)",
            fontsize=8, y=1.02,
        )
    
    
        plt.tight_layout()
        return fig

    def plot_coact_combined():
        """Difference map: blue = class 0 dominant, orange = class 1 dominant, white = neutral."""
        avg_cov, cnt = _build_coactivation_data()
        diff = avg_cov[0] - avg_cov[1]
        vmax = np.abs(diff).max() or 1.0
        fig, ax = plt.subplots(figsize=(5.5, 5))
        _style_coact_ax(ax, fig, diff, _class_cmap, vmin=-vmax, vmax=vmax)
        plt.tight_layout()
    
        ax.set_ylabel("Feature Index", fontsize=12)
        ax.set_xlabel("Feature Index", fontsize=12)
        return fig

    mo.vstack([
        fig_with_download(plot_coact_per_class(), filename="coact_per_class.pdf"),
        fig_with_download(plot_coact_combined(), filename="coact_combined.pdf"),
    ])
    return


@app.cell
def _(CNNPattern, enumerate_configs, fig_with_download, plt):
    def plot_offset_distributions():
        simple = [CNNPattern.HV_LINES, CNNPattern.DIAGONAL]
        parallel = CNNPattern.PARALLEL_DIAGONAL

        fig = plt.figure(figsize=(8, 6))
        ax_hv   = fig.add_subplot(2, 2, 1)
        ax_diag = fig.add_subplot(2, 2, 2)
        ax_para = fig.add_subplot(2, 1, 2)

        def _fill_ax(ax, pattern):
            configs = enumerate_configs(pattern)
            offsets = {0: [], 1: []}
            for cfg in configs:
                indices = sorted([r * 8 + c for r, c in cfg.primary + cfg.secondary])
                for i in range(len(indices)):
                    for j in range(i + 1, len(indices)):
                        offsets[cfg.y].append(indices[j] - indices[i])

            # Limit range as it is just empty
            _xlim = (0, 60) if "PARALLEL" in pattern.name else (0, 20)
            bins = range(0, _xlim[1] + 2)

            ax.hist(offsets[0], bins=bins, alpha=0.6, color="steelblue", label="Class 0")
            ax.hist(offsets[1], bins=bins, alpha=0.6, color="darkorange", label="Class 1")

            ax.set_xlim(_xlim)
            ax.set_title(pattern.type, fontsize=14)
            ax.set_xlabel("Active feature offset", fontsize=12)
            ax.set_ylabel("Offset Count", fontsize=12)

            ax.tick_params(labelsize=12)
            ax.legend(fontsize=12)

        _fill_ax(ax_hv,   simple[0])
        _fill_ax(ax_diag, simple[1])
        _fill_ax(ax_para, parallel)

        plt.tight_layout()
        return fig

    fig_with_download(plot_offset_distributions(), filename="offset_distributions.pdf")
    return


if __name__ == "__main__":
    app.run()
