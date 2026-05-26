import marimo

__generated_with = "0.23.3"
app = marimo.App()


app._unparsable_cell(
    r"""
    import marimo as mo
    import sys
    import torch
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from config import config
    from evaluation.archetype_eval import (
        EvalResult,
        _ensure_translated_dataset,
        evaluate_pair,
        save_run_results,
    )
    from models.transformer import Transformer

    return (
        EvalResult,
        Transformer,
        _ensure_translated_dataset,
        config,
        evaluate_pair,
        mo,
        save_run_results,
        torch,
    )
    """,
    name="_"
)


@app.cell
def _():
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    from data_generation.transformer_gen import TransformerDataset

    _dataset = TransformerDataset(seed=42)
    _n_tokens = _dataset.n_tokens
    _token_dim = _dataset.token_dim
    _noise_cols = _token_dim - 3

    def _draw_kv(ax, idx):
        x, label, _ = _dataset[idx]
        grid = x.numpy().reshape(_n_tokens, _token_dim)

        def _decode_type(v):
            if v < 0.25:
                return 'empty'
            if v < 0.75:
                return 'query'
            return 'kv'

        types = [_decode_type(grid[i, 0]) for i in range(_n_tokens)]
        query_row = next((i for i, t in enumerate(types) if t == 'query'), None)
        match_row = None
        if query_row is not None:
            kv_rows = [i for i, t in enumerate(types) if t == 'kv']
            match_row = min(kv_rows, key=lambda i: abs(grid[i, 1] - grid[query_row, 1]), default=None)

        ax.imshow(grid, cmap='Blues', vmin=0, vmax=1, aspect='auto')

        # Column headers
        for j, lbl in enumerate(['type', 'key', 'payload'] + [''] * _noise_cols):
            ax.text(j, -0.85, lbl, ha='center', va='bottom', fontsize=7.5,
                    color='#333333' if j < 3 else '#bbbbbb')
        if _noise_cols > 0:
            noise_cx = 3 + (_noise_cols - 1) / 2
            ax.text(noise_cx, -0.85, f'noise ×{_noise_cols}', ha='center', va='bottom',
                    fontsize=7.5, color='#bbbbbb')

        # Separator after col 2 (semantic | noise boundary)
        ax.axvline(2.5, color='black', lw=2, ls='--', alpha=0.85)

        # Row labels
        COLORS = {'query': '#D4821A', 'kv': '#2E74B5', 'empty': '#888888'}
        NAMES  = {'query': 'QUERY',   'kv': 'KV',      'empty': 'EMPTY'}
        for i, t in enumerate(types):
            ax.text(-1.15, i, NAMES[t], ha='center', va='center', fontsize=6.5,
                    fontweight='bold', color='white', clip_on=False,
                    bbox=dict(facecolor=COLORS[t], edgecolor='none', boxstyle='round,pad=0.28'))

        # Highlight lookup cells
        if query_row is not None and match_row is not None:
            for row, col, ec in [
                (query_row, 0, '#D4821A'),
                (query_row, 1, '#D4821A'),
                (match_row, 1, '#2E74B5'),
                (match_row, 2, '#27A040'),
            ]:
                ax.add_patch(mpatches.Rectangle(
                    (col - 0.5, row - 0.5), 1, 1,
                    lw=2.5, edgecolor=ec, facecolor='none', zorder=3
                ))
            rad = 0.45 if match_row > query_row else -0.45
            ax.annotate('', xy=(1, match_row), xytext=(1, query_row),
                        arrowprops=dict(arrowstyle='->', color='#111111', lw=1.5,
                                        connectionstyle=f'arc3,rad={rad}'))

        ax.set_xlim(-2.0, _token_dim - 0.5)
        ax.set_ylim(_n_tokens - 0.5, -1.3)
        ax.set_xticks(range(_token_dim))
        ax.set_xticklabels(range(_token_dim), fontsize=7)
        ax.set_yticks([])
        ax.set_title(
            f'Sample {idx}   —   label: {"positive (1)" if label == 1 else "negative (0)"}',
            fontweight='bold', fontsize=9, pad=6
        )

    fig_kv, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    fig_kv.suptitle(
        f'TransformerDataset — Key-Value Lookup ({_n_tokens} tokens × {_token_dim} dims)',
        fontweight='bold', fontsize=11, y=1.02
    )
    _draw_kv(ax1, 6)
    _draw_kv(ax2, 7)
    plt.tight_layout()
    plt.subplots_adjust(left=0.1)
    fig_kv
    return np, plt


@app.cell
def _(np, plt):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from data_generation.pairwise_dir_gen import PairwiseDirectionDataset

    _ds = PairwiseDirectionDataset(size=6, seed=17)

    def _draw_sphere(ax, idx):
        x, label, _ = _ds[idx]
        grid = x.numpy().reshape(_ds.n_tokens, _ds.token_dim)

        # Unit sphere wireframe
        _u = np.linspace(0, 2 * np.pi, 32)
        _v = np.linspace(0, np.pi, 16)
        _sx = np.outer(np.cos(_u), np.sin(_v))
        _sy = np.outer(np.sin(_u), np.sin(_v))
        _sz = np.outer(np.ones_like(_u), np.cos(_v))
        ax.plot_surface(_sx, _sy, _sz, color='lightgray', alpha=0.06, linewidth=0)
        ax.plot_wireframe(_sx, _sy, _sz, color='gray', alpha=0.15, linewidth=0.3)

        signal_rows = [i for i in range(_ds.n_tokens) if grid[i, 0] > 0.5]

        # Noise arrows: tiny, near origin (unmap from [0,1] to [-1,1])
        for i in range(_ds.n_tokens):
            if grid[i, 0] < 0.5:
                v = 2.0 * grid[i, 1:4] - 1.0
                ax.quiver(0, 0, 0, v[0], v[1], v[2],
                          color='#cccccc', linewidth=0.6, alpha=0.5,
                          arrow_length_ratio=0.25, normalize=False)

        # Signal arrows: bold, projected onto unit sphere
        COLORS = ['#D4821A', '#2E74B5']
        vecs = []
        for ci, si in enumerate(signal_rows[:2]):
            v = 2.0 * grid[si, 1:4] - 1.0
            v_hat = v / (np.linalg.norm(v) + 1e-8)
            vecs.append(v_hat)
            ax.quiver(0, 0, 0, v_hat[0], v_hat[1], v_hat[2],
                      color=COLORS[ci], linewidth=3,
                      arrow_length_ratio=0.12, zorder=5)
            ax.scatter(*v_hat, color=COLORS[ci], s=70, zorder=6, depthshade=False)

        # Hemisphere boundary: great circle perpendicular to signal_A
        if len(vecs) >= 1:
            n = vecs[0]
            ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            t1 = np.cross(n, ref); t1 /= np.linalg.norm(t1)
            t2 = np.cross(n, t1)
            theta = np.linspace(0, 2 * np.pi, 80)
            cx = np.cos(theta)[:, None] * t1 + np.sin(theta)[:, None] * t2
            ax.plot(cx[:, 0], cx[:, 1], cx[:, 2], '--', color='#888888',
                    alpha=0.7, linewidth=1.2)

        lc = '#27A040' if label == 1 else '#C0392B'
        ls = 'same hemisphere  ·  label = 1' if label == 1 else 'opposite hemispheres  ·  label = 0'
        ax.set_title(f'Sample {idx}\n{ls}', color=lc, fontweight='bold', fontsize=8.5)
        ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_zlim(-1.2, 1.2)
        ax.set_xlabel('x', fontsize=8); ax.set_ylabel('y', fontsize=8); ax.set_zlabel('z', fontsize=8)
        ax.tick_params(labelsize=6)
        ax.set_box_aspect([1, 1, 1])

    fig_pd = plt.figure(figsize=(13, 5.5))
    fig_pd.suptitle(
        f'PairwiseDirectionDataset -- Unit Sphere ({_ds.n_tokens} tokens x {_ds.token_dim} dims)\n'
        'Orange arrow = signal A  |  Blue arrow = signal B  |  '
        'Dashed circle = hemisphere boundary perpendicular to A',
        fontweight='bold', fontsize=10
    )
    for _pi, _si in enumerate([0, 1, 2]):
        _ax = fig_pd.add_subplot(1, 3, _pi + 1, projection='3d')
        _draw_sphere(_ax, _si)
    plt.tight_layout()
    fig_pd
    return


@app.cell
def _(mo):
    mo.md("""
    # Transformer — Interactive Notebook

    Three archetype datasets under investigation:

    | Dataset | Archetype | Winner |
    |---|---|---|
    | `mlp_example` | sum(x[:32]) − sum(x[32:]) — trivially local | **MLP** |
    | `transformer` | key-value lookup at randomised positions | **Transformer** |
    | `pairwise` | sign(contentA · contentB) — quadratic, random positions | **Transformer** (exp-004) |

    - Architecture summary + parameter count
    - Forward-pass smoke test
    - **Model × Dataset Matrix**: all models vs 2 datasets with accuracy curves
    - Per-dataset deep-dive with adjustable epochs and sample count
    """)
    return


app._unparsable_cell(
    r"""
    _targets = config.parameter_targets
    _target_opts = {str(t): t for t in _targets}
    _target_opts["(defaults)"] = None

    target_pick = mo.ui.dropdown(
        options=_target_opts,
        value='20000',
        label="parameter budget",
    )
    n_tokens_ui = mo.ui.number(start=4, stop=32, step=2, value=config.transformer.n_tokens, label="n_tokens")

    mo.vstack([target_pick, n_tokens_ui])
    return n_tokens_ui, target_pick
    """,
    name="_"
)


app._unparsable_cell(
    r"""
    def _current_hp(target):
        if target is not None and target in config.transformer.sweep:
            return config.transformer.sweep[target]
        return TransformerHyperparams()

    _hp = _current_hp(target_pick.value)
    d_model_ui = mo.ui.number(start=8, stop=256, step=8, value=_hp.d_model, label="d_model")
    n_heads_ui = mo.ui.number(start=1, stop=8, step=1, value=_hp.n_heads, label="n_heads")
    n_layers_ui = mo.ui.number(start=1, stop=6, step=1, value=_hp.n_layers, label="n_layers")
    dim_ff_ui = mo.ui.number(start=16, stop=512, step=16, value=_hp.dim_feedforward, label="dim_feedforward")
    dropout_ui = mo.ui.number(start=0.0, stop=0.5, step=0.05, value=config.transformer.dropout, label="dropout")
    use_mlp_ui = mo.ui.switch(value=config.transformer.use_mlp, label="use_mlp (FFN in encoder layers)")

    save_sweep_btn = mo.ui.run_button(label="Save to sweep")
    delete_sweep_btn = mo.ui.run_button(label="Delete entry")

    mo.vstack([
        mo.md("## Transformer Sweep Config"),
        mo.hstack([d_model_ui, n_heads_ui, n_layers_ui]),
        mo.hstack([dim_ff_ui, dropout_ui, use_mlp_ui]),
        mo.md("_Changes apply immediately to the architecture summary, smoke test, and all training runs below._"),
    ])
    return (
        d_model_ui,
        dim_ff_ui,
        dropout_ui,
        n_heads_ui,
        n_layers_ui,
        save_sweep_btn,
        use_mlp_ui,
    )
    """,
    name="_"
)


@app.cell
def _(
    config,
    d_model_ui,
    dim_ff_ui,
    dropout_ui,
    mo,
    n_heads_ui,
    n_layers_ui,
    n_tokens_ui,
    use_mlp_ui,
):
    config.transformer.n_tokens = int(n_tokens_ui.value)
    config.transformer.d_model = int(d_model_ui.value)
    config.transformer.n_heads = int(n_heads_ui.value)
    config.transformer.n_layers = int(n_layers_ui.value)
    config.transformer.dim_feedforward = int(dim_ff_ui.value)
    config.transformer.dropout = float(dropout_ui.value)
    config.transformer.use_mlp = bool(use_mlp_ui.value)

    _n_tok = int(n_tokens_ui.value)
    _d_mod = int(d_model_ui.value)
    _token_dim = config.data.input_dim // _n_tok
    mo.md(f"""
    ## Architecture

    | param | value |
    |---|---|
    | input_dim | {config.data.input_dim} |
    | n_tokens | {_n_tok} (token_dim = {_token_dim}) |
    | d_model | {_d_mod} |
    | n_heads | {int(n_heads_ui.value)} |
    | n_layers | {int(n_layers_ui.value)} |
    | dim_feedforward | {int(dim_ff_ui.value)} |
    | dropout | {float(dropout_ui.value)} |

    **Tokenization:** `({config.data.input_dim},)` → `({_n_tok}, {_token_dim})` → `({_n_tok}, {_d_mod})`

    **Pooling:** learned `[CLS]` token prepended; classifier reads `output[:, 0, :]`.
    """)
    return


@app.cell
def _(
    Transformer,
    config,
    d_model_ui,
    dim_ff_ui,
    dropout_ui,
    mo,
    n_heads_ui,
    n_layers_ui,
    n_tokens_ui,
    torch,
    use_mlp_ui,
):
    _model = Transformer(
        input_dim=config.data.input_dim,
        n_tokens=int(n_tokens_ui.value),
        d_model=int(d_model_ui.value),
        n_heads=int(n_heads_ui.value),
        n_layers=int(n_layers_ui.value),
        dim_feedforward=int(dim_ff_ui.value),
        dropout=float(dropout_ui.value),
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        use_mlp=bool(use_mlp_ui.value),
    )
    _params = sum(p.numel() for p in _model.parameters() if p.requires_grad)
    _budget = config.budget.max_parameters
    _x = torch.randn(4, config.data.input_dim)
    _out = _model(_x)

    mo.md(f"""
    ## Smoke Test

    - Parameters: **{_params:,}** / {_budget:,} budget ({100 * _params / _budget:.1f}% used)
    - Forward pass: `{tuple(_x.shape)}` → `{tuple(_out.shape)}` ✓
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Model × Dataset Matrix

    All models versus 2 datasets. First column (`mlp_example`) is the negative control —
    MLP should win there. Choose the second dataset from the dropdown to see which models
    can solve it.
    """)
    return


@app.cell
def _(mo):
    second_dataset_pick = mo.ui.dropdown(
        options=["pairwise", "transformer", "xor"],
        value="pairwise",
        label="second dataset",
    )
    n_slider = mo.ui.slider(start=128, stop=2048, step=128, value=512, label="num_samples")
    e_dropdown = mo.ui.dropdown(options=[1, 2, 5, 10, 20, 50, 100], value=5, label="epochs")
    matrix_patience_ui = mo.ui.slider(start=5, stop=50, step=5, value=15, label="patience")
    compare_button = mo.ui.run_button(label="Run matrix")

    mo.vstack([second_dataset_pick, n_slider, e_dropdown, matrix_patience_ui, compare_button])
    return (
        compare_button,
        e_dropdown,
        matrix_patience_ui,
        n_slider,
        second_dataset_pick,
    )


@app.cell
def _(
    EvalResult,
    compare_button,
    config,
    e_dropdown,
    evaluate_pair,
    matrix_patience_ui,
    mo,
    n_slider,
    second_dataset_pick,
    target_pick,
):
    from concurrent.futures import ThreadPoolExecutor

    mo.stop(not compare_button.value, mo.md("_Press **Run matrix** to train all combinations._"))

    _n = int(n_slider.value)
    _e = int(e_dropdown.value)
    _ds2 = second_dataset_pick.value
    _patience = int(matrix_patience_ui.value)
    _target = target_pick.value

    _MODELS = ["mlp", "transformer", "cnn", "rnn", "gcn"]

    _orig_workers = config.data.num_workers
    config.data.num_workers = 0

    _pairs = [
        (m, ds, i == 0)
        for ds in ["mlp_example", _ds2]
        for i, m in enumerate(_MODELS)
    ]

    def _run(model_name, archetype, force_regenerate):
        try:
            return evaluate_pair(
                model_name=model_name,
                archetype=archetype,
                epochs=_e,
                batch_size=32,
                num_samples=_n,
                seed=42,
                force_regenerate=force_regenerate,
                patience=_patience,
                target_params=_target,
            )
        except Exception as exc:
            return EvalResult(model=model_name, archetype=archetype, status="error", note=str(exc))

    with ThreadPoolExecutor(max_workers=12) as _pool:
        _futures = [_pool.submit(_run, m, a, f) for m, a, f in _pairs]
        matrix_results = {(m, a): fut.result() for (m, a, _), fut in zip(_pairs, _futures)}

    matrix_ds2 = _ds2
    matrix_n = _n
    matrix_e = _e

    config.data.num_workers = _orig_workers
    return matrix_ds2, matrix_e, matrix_n, matrix_results


app._unparsable_cell(
    r"""
    app._unparsable_cell(
    """,
    name="_"
)


@app.cell
def _(mo):
    mo.md("""
    ### Matrix — Results Table
    """)
    return


@app.cell
def _(matrix_ds2, matrix_e, matrix_n, matrix_results, mo):
    _MODELS = ["mlp", "transformer", "cnn", "rnn", "gcn"]

    def _cell(model, ds):
        r = matrix_results.get((model, ds))
        if r is None:
            return "—"
        if r.status == "ok" and r.test_metric is not None:
            return f"{r.test_metric:.4f}"
        return f"_{r.status}_"

    _rows = "\n".join(
        f"| `{m}` | {_cell(m, 'mlp_example')} | {_cell(m, matrix_ds2)} |"
        for m in _MODELS
    )

    mo.md(f"""
    ## Results — {matrix_n} samples, {matrix_e} epoch(s)

    | model | `mlp_example` | `{matrix_ds2}` |
    |---|---|---|
    {_rows}

    _`mlp_example`: MLP expected to win. `{matrix_ds2}`: Transformer expected to win._
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Model × Dataset Matrix — Visualization Controls
    """)
    return


@app.cell
def _(mo):
    matrix_plot_pick = mo.ui.dropdown(
        options=["val accuracy", "train accuracy", "val loss", "train loss", "combined dashboard"],
        value="combined dashboard",
        label="plot type",
    )
    mo.hstack([matrix_plot_pick])
    return (matrix_plot_pick,)


@app.cell
def _(matrix_ds2, matrix_e, matrix_n, matrix_plot_pick, matrix_results, plt):
    _MODELS = ["mlp", "transformer", "cnn", "rnn", "gcn"]
    _MODEL_COLORS = {
        "mlp": "#2196F3",
        "transformer": "#FF9800",
        "cnn": "#4CAF50",
        "rnn": "#E91E63",
        "gcn": "#9C27B0",
    }

    _plot_type = matrix_plot_pick.value

    plt.close("all")

    if _plot_type == "combined dashboard":
        _fig, _axes = plt.subplots(2, 2, figsize=(14, 9))
        _fig.suptitle(
            f"Training dashboard — {matrix_n} samples, {matrix_e} epoch(s)",
            fontweight="bold", fontsize=12,
        )
        _panel_configs = [
            (0, 0, "mlp_example", "val_metric", "val accuracy", (0, 1)),
            (0, 1, matrix_ds2,    "val_metric", "val accuracy", (0, 1)),
            (1, 0, "mlp_example", "val_loss",   "val loss",     None),
            (1, 1, matrix_ds2,    "val_loss",   "val loss",     None),
        ]
        for _row, _col, _ds_label, _col_key, _ylabel, _ylim in _panel_configs:
            _ax = _axes[_row][_col]
            for _m in _MODELS:
                _r = matrix_results.get((_m, _ds_label))
                if _r and _r.status == "ok" and _r.metrics_df is not None:
                    _df = _r.metrics_df.dropna(subset=[_col_key]).sort_values("epoch")
                    if not _df.empty:
                        _ax.plot(
                            _df["epoch"], _df[_col_key],
                            label=_m, color=_MODEL_COLORS[_m],
                            linewidth=2, marker="o", markersize=3,
                        )
            _ax.set_title(f"{_ds_label} — {_ylabel}", fontweight="bold", fontsize=9)
            _ax.set_xlabel("epoch")
            _ax.set_ylabel(_ylabel)
            if _ylim:
                _ax.set_ylim(*_ylim)
                _ax.axhline(0.5, color="gray", linestyle="--", alpha=0.4, linewidth=1)
            _ax.legend(fontsize=7)
            _ax.grid(True, alpha=0.25)
        plt.tight_layout()

    else:
        _metric_map = {
            "val accuracy":   ("val_metric",   "val accuracy",   (0, 1)),
            "train accuracy": ("train_metric",  "train accuracy", (0, 1)),
            "val loss":       ("val_loss",      "val loss",       None),
            "train loss":     ("train_loss",    "train loss",       None),
        }
        _col_key, _ylabel, _ylim = _metric_map[_plot_type]

        _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(12, 4))
        _fig.suptitle(
            f"{_plot_type} over epochs — {matrix_n} samples, {matrix_e} epoch(s)",
            fontweight="bold", fontsize=11,
        )
        for _ax, _ds_label in [(_ax1, "mlp_example"), (_ax2, matrix_ds2)]:
            for _m in _MODELS:
                _r = matrix_results.get((_m, _ds_label))
                if _r and _r.status == "ok" and _r.metrics_df is not None:
                    _df = _r.metrics_df.dropna(subset=[_col_key]).sort_values("epoch")
                    if not _df.empty:
                        _ax.plot(
                            _df["epoch"], _df[_col_key],
                            label=_m, color=_MODEL_COLORS[_m],
                            linewidth=2, marker="o", markersize=3,
                        )
            _ax.set_title(_ds_label, fontweight="bold")
            _ax.set_xlabel("epoch")
            _ax.set_ylabel(_ylabel)
            if _ylim:
                _ax.set_ylim(*_ylim)
                _ax.axhline(0.5, color="gray", linestyle="--", alpha=0.4, linewidth=1)
            _ax.legend(fontsize=8)
            _ax.grid(True, alpha=0.25)
        plt.tight_layout()

    _fig
    return


@app.cell
def _(matrix_ds2, matrix_e, matrix_results, mo, plt):
    mo.md("""### Matrix — Convergence speed: epoch at which each model first exceeds 90% val accuracy.""")
    _MODELS = ["mlp", "transformer", "cnn", "rnn", "gcn"]
    _MODEL_COLORS = {
        "mlp": "#2196F3",
        "transformer": "#FF9800",
        "cnn": "#4CAF50",
        "rnn": "#E91E63",
        "gcn": "#9C27B0",
    }

    def _first_epoch_above(df, threshold=0.90):
        """Return first epoch where val_metric >= threshold, or None."""
        _rows = df.dropna(subset=["val_metric"]).sort_values("epoch")
        _above = _rows[_rows["val_metric"] >= threshold]
        return int(_above["epoch"].iloc[0]) if not _above.empty else None

    _rows_conv = []
    for _ds_label in ["mlp_example", matrix_ds2]:
        for _m in _MODELS:
            _r = matrix_results.get((_m, _ds_label))
            if _r and _r.status == "ok" and _r.metrics_df is not None:
                _ep = _first_epoch_above(_r.metrics_df)
                _rows_conv.append({"model": _m, "dataset": _ds_label, "epoch_90": _ep if _ep is not None else matrix_e + 1})

    if _rows_conv:
        plt.close("all")
        _fig_conv, (_cax1, _cax2) = plt.subplots(1, 2, figsize=(11, 4))
        _fig_conv.suptitle(
            f"Convergence speed — first epoch ≥ 90% val accuracy\n"
            f"(bar at {matrix_e + 1} = never reached threshold within {matrix_e} epochs)",
            fontweight="bold", fontsize=10,
        )
        for _cax, _ds_label in [(_cax1, "mlp_example"), (_cax2, matrix_ds2)]:
            _ds_rows = [r for r in _rows_conv if r["dataset"] == _ds_label]
            _models_here = [r["model"] for r in _ds_rows]
            _epochs_here = [r["epoch_90"] for r in _ds_rows]
            _colors_here = [_MODEL_COLORS[m] for m in _models_here]
            _bars = _cax.bar(_models_here, _epochs_here, color=_colors_here, edgecolor="white", linewidth=0.8)
            _cax.axhline(matrix_e + 1, color="gray", linestyle="--", alpha=0.5, linewidth=1)
            _cax.set_title(_ds_label, fontweight="bold")
            _cax.set_xlabel("model")
            _cax.set_ylabel("epoch (lower = faster)")
            _cax.set_ylim(0, matrix_e + 2)
            _cax.grid(True, axis="y", alpha=0.25)
        plt.tight_layout()
        _output = _fig_conv
    else:
        _output = mo.md("_Run matrix first to see convergence speed._")
    _output
    return


@app.cell
def _(mo):
    mo.md("""
    ## Per-Dataset Deep-Dive

    Run a single model/dataset pair with fine-grained control over epochs and sample count.
    """)
    return


@app.cell
def _(mo):
    model_pick = mo.ui.dropdown(
        options=["mlp", "transformer", "cnn", "rnn", "gcn"],
        value="transformer",
        label="model",
    )
    dataset_pick = mo.ui.dropdown(
        options=["mlp_example", "transformer", "xor", "pairwise"],
        value="pairwise",
        label="dataset",
    )
    n_slider2 = mo.ui.slider(start=128, stop=4096, step=128, value=1024, label="num_samples")
    e_slider2 = mo.ui.slider(start=1, stop=300, step=1, value=10, label="epochs")
    min_acc_slider = mo.ui.slider(start=0.0, stop=1.0, step=0.05, value=0.0, label="min accuracy before early stop")
    dd_patience_ui = mo.ui.slider(start=5, stop=50, step=5, value=15, label="patience")
    run_button2 = mo.ui.run_button(label="Run")

    mo.vstack([model_pick, dataset_pick, n_slider2, e_slider2, min_acc_slider, dd_patience_ui, run_button2])
    return (
        dataset_pick,
        dd_patience_ui,
        e_slider2,
        min_acc_slider,
        model_pick,
        n_slider2,
        run_button2,
    )


@app.cell
def _(
    config,
    dataset_pick,
    dd_patience_ui,
    e_slider2,
    evaluate_pair,
    min_acc_slider,
    mo,
    model_pick,
    n_slider2,
    run_button2,
    target_pick,
):
    mo.stop(not run_button2.value, mo.md("_Configure and press **Run**._"))

    _orig2 = config.data.num_workers
    config.data.num_workers = 0

    dd_result = evaluate_pair(
        model_name=model_pick.value,
        archetype=dataset_pick.value,
        epochs=int(e_slider2.value),
        batch_size=32,
        num_samples=int(n_slider2.value),
        seed=42,
        force_regenerate=True,
        min_val_metric=float(min_acc_slider.value),
        patience=int(dd_patience_ui.value),
        target_params=target_pick.value,
        generative=True,
    )

    config.data.num_workers = _orig2

    dd_model_name = model_pick.value
    dd_dataset_name = dataset_pick.value
    dd_n_samples = int(n_slider2.value)
    dd_epochs = int(e_slider2.value)
    return dd_dataset_name, dd_epochs, dd_model_name, dd_n_samples, dd_result


@app.cell
def _(dd_dataset_name, dd_epochs, dd_model_name, dd_n_samples, dd_result, mo):
    if dd_result.status == "ok":
        _output = mo.md(f"""
    **model:** {dd_model_name} | **dataset:** {dd_dataset_name}
    | {dd_n_samples} samples | {dd_epochs} epochs

    - test_metric: **{dd_result.test_metric:.4f}**
    - test_loss:   **{dd_result.test_loss:.4f}**
    """)
    else:
        _output = mo.md(f"status: {dd_result.status} — {dd_result.note}")
    _output
    return


@app.cell
def _(mo):
    mo.md("""
    ### Deep-Dive — Visualization Controls
    """)
    return


@app.cell
def _(mo):
    dd_plot_pick = mo.ui.dropdown(
        options=["combined dashboard", "accuracy (train+val)", "loss (train+val)", "train vs val gap"],
        value="combined dashboard",
        label="plot type",
    )
    mo.hstack([dd_plot_pick])
    return (dd_plot_pick,)


@app.cell
def _(
    dd_dataset_name,
    dd_epochs,
    dd_model_name,
    dd_n_samples,
    dd_plot_pick,
    dd_result,
    mo,
    plt,
):
    _MODEL_COLOR = {
        "mlp": "#2196F3", "transformer": "#FF9800", "cnn": "#4CAF50",
        "rnn": "#E91E63", "gcn": "#9C27B0",
    }
    _color = _MODEL_COLOR.get(dd_model_name, "#607D8B")

    plt.close("all")

    if dd_result.status != "ok" or dd_result.metrics_df is None:
        _output = mo.md("_No metrics available — check training status above._")
    else:
        _df_all = dd_result.metrics_df
        _df_val = _df_all.dropna(subset=["val_metric", "val_loss"]).sort_values("epoch")
        _df_train = _df_all.dropna(subset=["train_metric", "train_loss"]).sort_values("epoch")

        _plot_type = dd_plot_pick.value

        if _plot_type == "combined dashboard":
            _fig, _axes = plt.subplots(2, 2, figsize=(13, 8))
            _fig.suptitle(
                f"{dd_model_name} on {dd_dataset_name} — {dd_n_samples} samples, {dd_epochs} epochs",
                fontweight="bold", fontsize=12,
            )
            _ax = _axes[0][0]
            if not _df_train.empty:
                _ax.plot(_df_train["epoch"], _df_train["train_metric"],
                         color=_color, linewidth=2, marker="o", markersize=3,
                         label="train accuracy", alpha=0.7, linestyle="--")
            if not _df_val.empty:
                _ax.plot(_df_val["epoch"], _df_val["val_metric"],
                         color=_color, linewidth=2, marker="o", markersize=3,
                         label="val accuracy")
            _ax.set_title("Accuracy", fontweight="bold")
            _ax.set_xlabel("epoch"); _ax.set_ylabel("accuracy")
            _ax.set_ylim(0, 1)
            _ax.axhline(0.5, color="gray", linestyle="--", alpha=0.4, linewidth=1)
            _ax.legend(fontsize=8); _ax.grid(True, alpha=0.25)

            _ax = _axes[0][1]
            if not _df_train.empty:
                _ax.plot(_df_train["epoch"], _df_train["train_loss"],
                         color=_color, linewidth=2, marker="o", markersize=3,
                         label="train loss", alpha=0.7, linestyle="--")
            if not _df_val.empty:
                _ax.plot(_df_val["epoch"], _df_val["val_loss"],
                         color=_color, linewidth=2, marker="o", markersize=3,
                         label="val loss")
            _ax.set_title("Loss", fontweight="bold")
            _ax.set_xlabel("epoch"); _ax.set_ylabel("loss")
            _ax.legend(fontsize=8); _ax.grid(True, alpha=0.25)

            _ax = _axes[1][0]
            if not _df_train.empty and not _df_val.empty:
                _merged_acc = _df_train[["epoch", "train_metric"]].merge(
                    _df_val[["epoch", "val_metric"]], on="epoch", how="inner"
                )
                if not _merged_acc.empty:
                    _gap_acc = _merged_acc["train_metric"] - _merged_acc["val_metric"]
                    _ax.fill_between(_merged_acc["epoch"], 0, _gap_acc,
                                     color=_color, alpha=0.3, label="train-val gap")
                    _ax.plot(_merged_acc["epoch"], _gap_acc, color=_color, linewidth=2)
                    _ax.axhline(0, color="gray", linewidth=1)
                    _ax.set_title("Accuracy Gap (train − val)", fontweight="bold")
                    _ax.set_xlabel("epoch"); _ax.set_ylabel("gap")
                    _ax.legend(fontsize=8); _ax.grid(True, alpha=0.25)
            else:
                _ax.text(0.5, 0.5, "insufficient data", ha="center", va="center", transform=_ax.transAxes)

            _ax = _axes[1][1]
            if not _df_train.empty and not _df_val.empty:
                _merged_loss = _df_train[["epoch", "train_loss"]].merge(
                    _df_val[["epoch", "val_loss"]], on="epoch", how="inner"
                )
                if not _merged_loss.empty:
                    _gap_loss = _merged_loss["val_loss"] - _merged_loss["train_loss"]
                    _ax.fill_between(_merged_loss["epoch"], 0, _gap_loss,
                                     color="#E91E63", alpha=0.3, label="val-train gap")
                    _ax.plot(_merged_loss["epoch"], _gap_loss, color="#E91E63", linewidth=2)
                    _ax.axhline(0, color="gray", linewidth=1)
                    _ax.set_title("Loss Gap (val − train)", fontweight="bold")
                    _ax.set_xlabel("epoch"); _ax.set_ylabel("gap")
                    _ax.legend(fontsize=8); _ax.grid(True, alpha=0.25)
            else:
                _ax.text(0.5, 0.5, "insufficient data", ha="center", va="center", transform=_ax.transAxes)

            plt.tight_layout()

        elif _plot_type == "accuracy (train+val)":
            _fig, _ax = plt.subplots(figsize=(9, 4))
            if not _df_train.empty:
                _ax.plot(_df_train["epoch"], _df_train["train_metric"],
                         color=_color, linewidth=2, marker="o", markersize=4,
                         label="train accuracy", alpha=0.7, linestyle="--")
            if not _df_val.empty:
                _ax.plot(_df_val["epoch"], _df_val["val_metric"],
                         color=_color, linewidth=2, marker="o", markersize=4,
                         label="val accuracy")
            _ax.set_title(f"{dd_model_name} on {dd_dataset_name} — Accuracy", fontweight="bold")
            _ax.set_xlabel("epoch"); _ax.set_ylabel("accuracy")
            _ax.set_ylim(0, 1)
            _ax.axhline(0.5, color="gray", linestyle="--", alpha=0.4, linewidth=1)
            _ax.legend(); _ax.grid(True, alpha=0.25)
            plt.tight_layout()

        elif _plot_type == "loss (train+val)":
            _fig, _ax = plt.subplots(figsize=(9, 4))
            if not _df_train.empty:
                _ax.plot(_df_train["epoch"], _df_train["train_loss"],
                         color=_color, linewidth=2, marker="o", markersize=4,
                         label="train loss", alpha=0.7, linestyle="--")
            if not _df_val.empty:
                _ax.plot(_df_val["epoch"], _df_val["val_loss"],
                         color=_color, linewidth=2, marker="o", markersize=4,
                         label="val loss")
            _ax.set_title(f"{dd_model_name} on {dd_dataset_name} — Loss", fontweight="bold")
            _ax.set_xlabel("epoch"); _ax.set_ylabel("loss")
            _ax.legend(); _ax.grid(True, alpha=0.25)
            plt.tight_layout()

        elif _plot_type == "train vs val gap":
            _fig, (_gax1, _gax2) = plt.subplots(1, 2, figsize=(12, 4))
            _fig.suptitle(
                f"{dd_model_name} on {dd_dataset_name} — Overfitting Indicator",
                fontweight="bold", fontsize=11,
            )
            if not _df_train.empty and not _df_val.empty:
                _ma = _df_train[["epoch", "train_metric"]].merge(
                    _df_val[["epoch", "val_metric"]], on="epoch", how="inner"
                )
                if not _ma.empty:
                    _gap = _ma["train_metric"] - _ma["val_metric"]
                    _gax1.fill_between(_ma["epoch"], 0, _gap, color=_color, alpha=0.3)
                    _gax1.plot(_ma["epoch"], _gap, color=_color, linewidth=2)
                    _gax1.axhline(0, color="gray", linewidth=1)
            _gax1.set_title("Accuracy Gap (train − val)", fontweight="bold")
            _gax1.set_xlabel("epoch"); _gax1.set_ylabel("gap"); _gax1.grid(True, alpha=0.25)

            if not _df_train.empty and not _df_val.empty:
                _ml = _df_train[["epoch", "train_loss"]].merge(
                    _df_val[["epoch", "val_loss"]], on="epoch", how="inner"
                )
                if not _ml.empty:
                    _gap2 = _ml["val_loss"] - _ml["train_loss"]
                    _gax2.fill_between(_ml["epoch"], 0, _gap2, color="#E91E63", alpha=0.3)
                    _gax2.plot(_ml["epoch"], _gap2, color="#E91E63", linewidth=2)
                    _gax2.axhline(0, color="gray", linewidth=1)
            _gax2.set_title("Loss Gap (val − train)", fontweight="bold")
            _gax2.set_xlabel("epoch"); _gax2.set_ylabel("gap"); _gax2.grid(True, alpha=0.25)

            plt.tight_layout()

        _output = _fig

    _output
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step-Level Logging

    Train loss at every batch step, not just per epoch. Uses a custom PyTorch Lightning
    callback injected into a bespoke trainer call — no modification to base.py required.

    Pick the same model/dataset as the deep-dive above (or a fresh combination), then run.
    The step-level data is separate from `dd_result` so it doesn't trigger a re-train above.
    """)
    return


@app.cell
def _(mo):
    sl_model_pick = mo.ui.dropdown(
        options=["mlp", "transformer", "cnn", "rnn", "gcn"],
        value="transformer",
        label="model",
    )
    sl_dataset_pick = mo.ui.dropdown(
        options=["mlp_example", "transformer", "xor", "pairwise"],
        value="pairwise",
        label="dataset",
    )
    sl_n_slider = mo.ui.slider(start=128, stop=2048, step=128, value=512, label="num_samples")
    sl_e_slider = mo.ui.slider(start=1, stop=30, step=1, value=5, label="epochs")
    sl_run_button = mo.ui.run_button(label="Run with step logging")

    mo.vstack([sl_model_pick, sl_dataset_pick, sl_n_slider, sl_e_slider, sl_run_button])
    return (
        sl_dataset_pick,
        sl_e_slider,
        sl_model_pick,
        sl_n_slider,
        sl_run_button,
    )


@app.cell
def _(
    config,
    mo,
    sl_dataset_pick,
    sl_e_slider,
    sl_model_pick,
    sl_n_slider,
    sl_run_button,
    target_pick,
):
    import lightning.pytorch as pl
    import pandas as pd
    from evaluation.archetype_eval import (
        ArchetypeDataModule,
        _build_model,
        _get_trainer_callbacks,
        _ensure_translated_dataset,
    )
    from lightning.pytorch.loggers import CSVLogger

    mo.stop(not sl_run_button.value, mo.md("_Configure and press **Run with step logging**._"))

    class StepMetricsCallback(pl.Callback):
        """Collects per-step (per-batch) train loss during training."""

        def __init__(self):
            super().__init__()
            self._records = []

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            loss_val = None
            if isinstance(outputs, dict):
                loss_val = outputs.get("loss")
            elif hasattr(outputs, "item"):
                loss_val = outputs
            else:
                loss_val = trainer.callback_metrics.get("train_loss")
            if loss_val is not None:
                try:
                    loss_float = float(loss_val)
                except (TypeError, ValueError):
                    loss_float = None
                if loss_float is not None:
                    self._records.append({
                        "epoch": trainer.current_epoch,
                        "step": trainer.global_step,
                        "train_loss_step": loss_float,
                    })

        def as_dataframe(self):
            import pandas as pd
            if not self._records:
                return pd.DataFrame(columns=["epoch", "step", "train_loss_step"])
            return pd.DataFrame(self._records)

    _sl_model = sl_model_pick.value
    _sl_ds = sl_dataset_pick.value
    _sl_n = int(sl_n_slider.value)
    _sl_e = int(sl_e_slider.value)

    _orig_sl = config.data.num_workers
    config.data.num_workers = 0

    _translated_path = _ensure_translated_dataset(
        model_name=_sl_model,
        archetype=_sl_ds,
        force_regenerate=True,
        seed=42,
        num_samples=_sl_n,
    )
    _translated_test_path = _ensure_translated_dataset(
        model_name=_sl_model,
        archetype=_sl_ds,
        force_regenerate=True,
        seed=42 + 2 * 10**9,
        num_samples=2048,
    )
    _datamodule = ArchetypeDataModule(
        translated_dataset_path=_translated_path,
        translated_test_path=_translated_test_path,
        batch_size=32,
        seed=42,
        model_name=_sl_model,
    )
    _task_type = "regression" if _sl_ds == "mathematical" else "classification"
    _model_obj = _build_model(_sl_model, _task_type, target_params=target_pick.value)

    _step_cb = StepMetricsCallback()
    _logger_sl = CSVLogger(save_dir="logs", name=f"{_sl_model}_{_sl_ds}_steplog")

    _trainer_sl = pl.Trainer(
        max_epochs=_sl_e,
        accelerator="auto",
        devices="auto",
        logger=_logger_sl,
        enable_checkpointing=False,
        enable_progress_bar=True,
        callbacks=[_step_cb] + _get_trainer_callbacks(),
        gradient_clip_val=1.0,
        reload_dataloaders_every_n_epochs=1,
    )
    _trainer_sl.fit(_model_obj, datamodule=_datamodule)

    config.data.num_workers = _orig_sl

    sl_step_df = _step_cb.as_dataframe()
    sl_model_label = _sl_model
    sl_dataset_label = _sl_ds
    sl_n_epochs = _sl_e
    return sl_dataset_label, sl_model_label, sl_n_epochs, sl_step_df


@app.cell
def _(mo):
    mo.md("""
    ### Step Logging — Visualization Controls
    """)
    return


@app.cell
def _(mo, sl_n_epochs):
    sl_epoch_pick = mo.ui.dropdown(
        options=list(range(sl_n_epochs)),
        value=0,
        label="view single epoch",
    )
    mo.hstack([sl_epoch_pick, mo.md("_(pick an epoch to see within-epoch step curve)_")])
    return (sl_epoch_pick,)


@app.cell
def _(mo, plt, sl_dataset_label, sl_epoch_pick, sl_model_label, sl_step_df):
    plt.close("all")

    if sl_step_df.empty:
        _output = mo.md("_No step-level data collected — check that the model returned a loss tensor from training_step._")
    else:
        _MODEL_COLOR = {
            "mlp": "#2196F3", "transformer": "#FF9800", "cnn": "#4CAF50",
            "rnn": "#E91E63", "gcn": "#9C27B0",
        }
        _color = _MODEL_COLOR.get(sl_model_label, "#607D8B")

        _fig_steps, (_ax_ep, _ax_all) = plt.subplots(1, 2, figsize=(13, 4))
        _fig_steps.suptitle(
            f"Step-level train loss — {sl_model_label} on {sl_dataset_label}",
            fontweight="bold", fontsize=11,
        )

        _ep_val = int(sl_epoch_pick.value)
        _df_ep = sl_step_df[sl_step_df["epoch"] == _ep_val]
        if not _df_ep.empty:
            _ax_ep.plot(
                range(len(_df_ep)), _df_ep["train_loss_step"].values,
                color=_color, linewidth=1.8, marker=".", markersize=5,
            )
        _ax_ep.set_title(f"Epoch {_ep_val} — loss per step", fontweight="bold")
        _ax_ep.set_xlabel("batch step (within epoch)")
        _ax_ep.set_ylabel("train loss")
        _ax_ep.grid(True, alpha=0.25)

        _ax_all.plot(
            sl_step_df["step"], sl_step_df["train_loss_step"],
            color=_color, linewidth=1.2, alpha=0.8,
        )
        _epoch_starts = sl_step_df.groupby("epoch")["step"].min()
        for _ep_idx, _step_start in _epoch_starts.items():
            _ax_all.axvline(_step_start, color="gray", linestyle="--", alpha=0.4, linewidth=0.8)
            _ax_all.text(_step_start, _ax_all.get_ylim()[1] if _ax_all.get_ylim()[1] != 0 else 1,
                         f"e{_ep_idx}", fontsize=6, color="gray", va="top")
        _ax_all.set_title("All steps — full training curve", fontweight="bold")
        _ax_all.set_xlabel("global step")
        _ax_all.set_ylabel("train loss")
        _ax_all.grid(True, alpha=0.25)

        plt.tight_layout()
        _output = _fig_steps

    _output
    return


@app.cell
def _(mo):
    mo.md("""
    ## Sample Size Sweep

    Train the selected model/dataset combination at multiple sample sizes.
    Shows how test accuracy and convergence change with dataset size.
    """)
    return


@app.cell
def _(mo):
    sweep_model_pick = mo.ui.dropdown(
        options=["mlp", "transformer", "cnn", "rnn", "gcn"],
        value="transformer",
        label="model",
    )
    sweep_dataset_pick = mo.ui.dropdown(
        options=["mlp_example", "transformer", "xor", "pairwise"],
        value="pairwise",
        label="dataset",
    )
    sweep_sizes_pick = mo.ui.multiselect(
        options=[128, 256, 512, 1024, 2048, 4096],
        value=[256, 512, 1024, 2048],
        label="sample sizes",
    )
    sweep_epochs_ui = mo.ui.slider(start=1, stop=100, step=1, value=10, label="epochs")
    sweep_patience_ui = mo.ui.slider(start=5, stop=50, step=5, value=15, label="patience")
    sweep_run_button = mo.ui.run_button(label="Run sweep")

    mo.vstack([
        mo.hstack([sweep_model_pick, sweep_dataset_pick]),
        sweep_sizes_pick,
        sweep_epochs_ui,
        sweep_patience_ui,
        sweep_run_button,
    ])
    return (
        sweep_dataset_pick,
        sweep_epochs_ui,
        sweep_model_pick,
        sweep_patience_ui,
        sweep_run_button,
        sweep_sizes_pick,
    )


@app.cell
def _(
    EvalResult,
    config,
    evaluate_pair,
    mo,
    save_run_results,
    sweep_dataset_pick,
    sweep_epochs_ui,
    sweep_model_pick,
    sweep_patience_ui,
    sweep_run_button,
    sweep_sizes_pick,
    target_pick,
):
    mo.stop(not sweep_run_button.value, mo.md("_Select sizes and press **Run sweep**._"))
    mo.stop(not sweep_sizes_pick.value, mo.md("_Select at least one sample size._"))

    _sw_model = sweep_model_pick.value
    _sw_ds = sweep_dataset_pick.value
    _sw_epochs = int(sweep_epochs_ui.value)
    _sw_sizes = sorted(sweep_sizes_pick.value)
    _sw_patience = int(sweep_patience_ui.value)
    _sw_target = target_pick.value

    _orig_sw = config.data.num_workers
    config.data.num_workers = 0

    sweep_results = {}
    for _size in _sw_sizes:
        try:
            _r = evaluate_pair(
                model_name=_sw_model,
                archetype=_sw_ds,
                epochs=_sw_epochs,
                batch_size=32,
                num_samples=_size,
                seed=42,
                force_regenerate=True,
                patience=_sw_patience,
                target_params=_sw_target,
                generative=True,
            )
            save_run_results(
                _r,
                archetype=_sw_ds,
                num_samples=_size,
                epochs=_sw_epochs,
                batch_size=32,
                seed=42,
                patience=_sw_patience,
                extra={"sweep_type": "sample_size"},
            )
            sweep_results[_size] = _r
        except Exception as _exc:
            sweep_results[_size] = EvalResult(
                model=_sw_model, archetype=_sw_ds, status="error", note=str(_exc)
            )

    config.data.num_workers = _orig_sw

    sweep_model_label = _sw_model
    sweep_dataset_label = _sw_ds
    sweep_epochs_used = _sw_epochs
    sweep_sizes_used = _sw_sizes
    return (
        sweep_dataset_label,
        sweep_epochs_used,
        sweep_model_label,
        sweep_results,
        sweep_sizes_used,
    )


@app.cell
def _(
    plt,
    sweep_dataset_label,
    sweep_epochs_used,
    sweep_model_label,
    sweep_results,
    sweep_sizes_used,
):
    _MODEL_COLOR = {
        "mlp": "#2196F3", "transformer": "#FF9800", "cnn": "#4CAF50",
        "rnn": "#E91E63", "gcn": "#9C27B0",
    }
    _color = _MODEL_COLOR.get(sweep_model_label, "#607D8B")

    _sizes_ok = [s for s in sweep_sizes_used if sweep_results.get(s) and sweep_results[s].status == "ok"]
    _accs = [sweep_results[s].test_metric for s in _sizes_ok]
    _losses = [sweep_results[s].test_loss for s in _sizes_ok]

    plt.close("all")
    _fig_sw, (_sw_ax1, _sw_ax2) = plt.subplots(1, 2, figsize=(12, 4))
    _fig_sw.suptitle(
        f"Sample size sweep — {sweep_model_label} on {sweep_dataset_label} ({sweep_epochs_used} epochs)",
        fontweight="bold", fontsize=11,
    )

    if _sizes_ok:
        _sw_ax1.plot(_sizes_ok, _accs, color=_color, linewidth=2, marker="o", markersize=7)
        _sw_ax1.set_title("Test accuracy vs num_samples", fontweight="bold")
        _sw_ax1.set_xlabel("num_samples")
        _sw_ax1.set_ylabel("test accuracy")
        _sw_ax1.set_ylim(0, 1)
        _sw_ax1.axhline(0.5, color="gray", linestyle="--", alpha=0.4, linewidth=1)
        _sw_ax1.grid(True, alpha=0.25)
        for _s, _a in zip(_sizes_ok, _accs):
            _sw_ax1.annotate(f"{_a:.3f}", (_s, _a), textcoords="offset points",
                              xytext=(0, 8), ha="center", fontsize=8)

        _sw_ax2.plot(_sizes_ok, _losses, color=_color, linewidth=2, marker="o", markersize=7)
        _sw_ax2.set_title("Test loss vs num_samples", fontweight="bold")
        _sw_ax2.set_xlabel("num_samples")
        _sw_ax2.set_ylabel("test loss")
        _sw_ax2.grid(True, alpha=0.25)
        for _s, _l in zip(_sizes_ok, _losses):
            _sw_ax2.annotate(f"{_l:.3f}", (_s, _l), textcoords="offset points",
                              xytext=(0, 8), ha="center", fontsize=8)
    else:
        for _ax in [_sw_ax1, _sw_ax2]:
            _ax.text(0.5, 0.5, "no successful runs", ha="center", va="center",
                     transform=_ax.transAxes, fontsize=12)

    plt.tight_layout()
    _fig_sw
    return


@app.cell
def _(
    mo,
    plt,
    sweep_dataset_label,
    sweep_model_label,
    sweep_results,
    sweep_sizes_used,
):
    """Convergence curves: val accuracy over epochs, one line per sample size."""
    _MODEL_COLOR = {
        "mlp": "#2196F3", "transformer": "#FF9800", "cnn": "#4CAF50",
        "rnn": "#E91E63", "gcn": "#9C27B0",
    }
    _base_color = _MODEL_COLOR.get(sweep_model_label, "#607D8B")

    import matplotlib.cm as cm
    import numpy as _np_sw

    _sizes_ok = [s for s in sweep_sizes_used if sweep_results.get(s) and sweep_results[s].status == "ok"]

    if _sizes_ok:
        plt.close("all")
        _fig_conv2, _ax_conv2 = plt.subplots(figsize=(9, 4))
        _cmap = cm.viridis
        _norm = _np_sw.linspace(0.2, 0.85, len(_sizes_ok))

        for _idx, _size in enumerate(_sizes_ok):
            _r = sweep_results[_size]
            if _r.metrics_df is not None:
                _df = _r.metrics_df.dropna(subset=["val_metric"]).sort_values("epoch")
                if not _df.empty:
                    _ax_conv2.plot(
                        _df["epoch"], _df["val_metric"],
                        linewidth=2, marker="o", markersize=3,
                        color=_cmap(_norm[_idx]),
                        label=f"n={_size}",
                    )

        _ax_conv2.set_title(
            f"Val accuracy over epochs by sample size\n{sweep_model_label} on {sweep_dataset_label}",
            fontweight="bold",
        )
        _ax_conv2.set_xlabel("epoch")
        _ax_conv2.set_ylabel("val accuracy")
        _ax_conv2.set_ylim(0, 1)
        _ax_conv2.axhline(0.5, color="gray", linestyle="--", alpha=0.4, linewidth=1)
        _ax_conv2.legend(fontsize=8)
        _ax_conv2.grid(True, alpha=0.25)
        plt.tight_layout()
        _output = _fig_conv2
    else:
        _output = mo.md("_Run sweep first._")
    _output
    return


@app.cell
def _(mo):
    mo.md("""
    ## Parameter Budget Sweep

    Train across **all saved sweep presets** for a given model and dataset.
    Each preset defines a different hyperparameter configuration (d_model, n_heads, etc.)
    keyed by a target parameter count. Results show how accuracy scales with model size.

    To add presets, use the **Transformer Sweep Config** section above: pick a parameter budget
    from the dropdown, adjust sliders, and press **Save to sweep**.
    """)
    return


@app.cell
def _(config, mo):
    ps_model_pick = mo.ui.dropdown(
        options=["mlp", "transformer", "cnn", "rnn", "gcn"],
        value="transformer",
        label="model",
    )
    ps_dataset_pick = mo.ui.dropdown(
        options=["mlp_example", "transformer", "xor", "pairwise"],
        value="pairwise",
        label="dataset",
    )
    ps_n_slider = mo.ui.slider(start=128, stop=4096, step=128, value=1024, label="num_samples")
    ps_epochs_ui = mo.ui.slider(start=1, stop=300, step=1, value=100, label="epochs")
    ps_patience_ui = mo.ui.slider(start=5, stop=50, step=5, value=20, label="patience")
    ps_run_button = mo.ui.run_button(label="Run all presets")

    _sweep_info = {name: getattr(config, name) for name in ["mlp", "transformer", "cnn", "rnn", "gcn"]
                   if hasattr(getattr(config, name, None), "sweep")}
    _info_lines = []
    for _name, _cfg in _sweep_info.items():
        _keys = sorted(_cfg.sweep.keys()) if _cfg.sweep else []
        _info_lines.append(f"- **{_name}**: {len(_keys)} preset(s) — {[f'{k:,}' for k in _keys]}")

    mo.vstack([
        mo.hstack([ps_model_pick, ps_dataset_pick]),
        mo.hstack([ps_n_slider, ps_epochs_ui, ps_patience_ui]),
        ps_run_button,
        mo.md("### Saved presets per model\n" + "\n".join(_info_lines)),
    ])
    return (
        ps_dataset_pick,
        ps_epochs_ui,
        ps_model_pick,
        ps_n_slider,
        ps_patience_ui,
        ps_run_button,
    )


@app.cell
def _(
    EvalResult,
    config,
    evaluate_pair,
    mo,
    ps_dataset_pick,
    ps_epochs_ui,
    ps_model_pick,
    ps_n_slider,
    ps_patience_ui,
    ps_run_button,
    save_run_results,
):
    mo.stop(not ps_run_button.value, mo.md("_Press **Run all presets** to train every saved sweep entry._"))

    _ps_model = ps_model_pick.value
    _ps_ds = ps_dataset_pick.value
    _ps_n = int(ps_n_slider.value)
    _ps_e = int(ps_epochs_ui.value)
    _ps_patience = int(ps_patience_ui.value)

    _model_cfg = getattr(config, _ps_model, None)
    if _model_cfg is None or not hasattr(_model_cfg, "sweep") or not _model_cfg.sweep:
        mo.stop(True, mo.md(f"_No sweep presets saved for **{_ps_model}**. Add some in the config section above._"))

    _orig_ps = config.data.num_workers
    config.data.num_workers = 0
    config.data.num_samples = _ps_n

    ps_results = {}
    ps_param_counts = {}
    for _target in sorted(_model_cfg.sweep.keys()):
        try:
            _r = evaluate_pair(
                model_name=_ps_model,
                archetype=_ps_ds,
                epochs=_ps_e,
                batch_size=32,
                seed=42,
                force_regenerate=True,
                patience=_ps_patience,
                target_params=_target,
                generative=True,
            )
            save_run_results(
                _r,
                archetype=_ps_ds,
                num_samples=_ps_n,
                epochs=_ps_e,
                batch_size=32,
                seed=42,
                patience=_ps_patience,
                extra={"sweep_type": "param_budget", "target_params": _target},
            )
            ps_results[_target] = _r
            if _r.model_obj is not None:
                ps_param_counts[_target] = sum(p.numel() for p in _r.model_obj.parameters() if p.requires_grad)
        except Exception as _exc:
            ps_results[_target] = EvalResult(
                model=_ps_model, archetype=_ps_ds, target_params=_target,
                status="error", note=str(_exc),
            )

    config.data.num_workers = _orig_ps

    ps_model_label = _ps_model
    ps_dataset_label = _ps_ds
    ps_n_used = _ps_n
    ps_epochs_used = _ps_e
    ps_targets_used = sorted(_model_cfg.sweep.keys())
    return (
        ps_dataset_label,
        ps_epochs_used,
        ps_model_label,
        ps_n_used,
        ps_param_counts,
        ps_results,
        ps_targets_used,
    )


@app.cell
def _(
    mo,
    np,
    ps_dataset_label,
    ps_epochs_used,
    ps_model_label,
    ps_n_used,
    ps_param_counts,
    ps_results,
    ps_targets_used,
):
    _ok = [t for t in ps_targets_used if ps_results.get(t) and ps_results[t].status == "ok"]

    def _best_val(r):
        if r.metrics_df is None:
            return None, None
        df = r.metrics_df
        val = df.dropna(subset=["val_metric"]).sort_values("val_metric", ascending=False)
        if val.empty:
            return None, None
        return float(val.iloc[0]["val_metric"]), float(val.iloc[0]["val_loss"]) if "val_loss" in val.columns else None

    def _row(t):
        r = ps_results[t]
        if r.status != "ok":
            return f"| {t:,} | — | _{r.status}_ | | | {r.note} |"
        _va, _vl = _best_val(r)
        _va_s = f"{_va:.4f}" if _va is not None else "—"
        _vl_s = f"{_vl:.4f}" if _vl is not None else "—"
        return (f"| {t:,} | {ps_param_counts.get(t, '?'):,} | "
                f"{r.test_metric:.4f} | {r.test_loss:.4f} | {_va_s} | {_vl_s} |")

    _rows_md = "\n".join(_row(t) for t in ps_targets_used)

    _accs = [ps_results[t].test_metric for t in _ok]
    _summary = ""
    if _accs:
        _summary = f"\n\n**Range:** {min(_accs):.3f} — {max(_accs):.3f} | **Mean:** {np.mean(_accs):.3f} ± {np.std(_accs):.3f}"

    mo.md(f"""
    ### Results — {ps_model_label} on {ps_dataset_label} | {ps_n_used} samples, {ps_epochs_used} epochs

    | target params | actual params | test acc | test loss | best val acc | best val loss |
    |---|---|---|---|---|---|
    {_rows_md}
    {_summary}
    """)
    return


@app.cell
def _(
    mo,
    np,
    plt,
    ps_dataset_label,
    ps_epochs_used,
    ps_model_label,
    ps_n_used,
    ps_param_counts,
    ps_results,
    ps_targets_used,
):
    import matplotlib.cm as _cm_ps

    _ok = [t for t in ps_targets_used if ps_results.get(t) and ps_results[t].status == "ok"]

    plt.close("all")

    if not _ok:
        _output = mo.md("_No successful runs._")
    else:
        _actual = [ps_param_counts.get(t, t) for t in _ok]
        _accs = [ps_results[t].test_metric for t in _ok]
        _losses = [ps_results[t].test_loss for t in _ok]

        _fig_ps, (_ax_acc, _ax_loss, _ax_conv) = plt.subplots(1, 3, figsize=(16, 4.5))
        _fig_ps.suptitle(
            f"Parameter budget sweep — {ps_model_label} on {ps_dataset_label}\n"
            f"{ps_n_used} samples, {ps_epochs_used} epochs",
            fontweight="bold", fontsize=11,
        )

        _ax_acc.plot(_actual, _accs, "o-", color="#FF9800", linewidth=2, markersize=8)
        for _x, _y, _t in zip(_actual, _accs, _ok):
            _ax_acc.annotate(f"{_y:.3f}\n({_x:,}p)", (_x, _y),
                             textcoords="offset points", xytext=(0, 10),
                             ha="center", fontsize=7.5)
        _ax_acc.set_xlabel("actual parameters")
        _ax_acc.set_ylabel("test accuracy")
        _ax_acc.set_title("Accuracy vs model size", fontweight="bold")
        _ax_acc.set_ylim(0, 1)
        _ax_acc.axhline(0.5, color="gray", linestyle="--", alpha=0.4)
        _ax_acc.grid(True, alpha=0.25)

        _ax_loss.plot(_actual, _losses, "o-", color="#E91E63", linewidth=2, markersize=8)
        for _x, _y in zip(_actual, _losses):
            _ax_loss.annotate(f"{_y:.3f}", (_x, _y),
                              textcoords="offset points", xytext=(0, 10),
                              ha="center", fontsize=7.5)
        _ax_loss.set_xlabel("actual parameters")
        _ax_loss.set_ylabel("test loss")
        _ax_loss.set_title("Loss vs model size", fontweight="bold")
        _ax_loss.grid(True, alpha=0.25)

        _cmap = _cm_ps.viridis
        _norm_vals = np.linspace(0.2, 0.85, len(_ok))
        for _idx, _t in enumerate(_ok):
            _r = ps_results[_t]
            if _r.metrics_df is not None:
                _df = _r.metrics_df.dropna(subset=["val_metric"]).sort_values("epoch")
                if not _df.empty:
                    _lbl = f"{ps_param_counts.get(_t, _t):,}p"
                    _ax_conv.plot(_df["epoch"], _df["val_metric"],
                                  linewidth=2, marker="o", markersize=2,
                                  color=_cmap(_norm_vals[_idx]), label=_lbl)
        _ax_conv.set_xlabel("epoch")
        _ax_conv.set_ylabel("val accuracy")
        _ax_conv.set_title("Convergence by model size", fontweight="bold")
        _ax_conv.set_ylim(0, 1)
        _ax_conv.axhline(0.5, color="gray", linestyle="--", alpha=0.4)
        _ax_conv.legend(fontsize=7)
        _ax_conv.grid(True, alpha=0.25)

        plt.tight_layout()
        _output = _fig_ps

    _output
    return


@app.cell
def _(mo):
    mo.md("""
    ## Statistical Significance (Multi-Seed)

    Train the selected model/dataset N times with different seeds to estimate
    mean ± std of test accuracy and loss. Produces band plots showing variance.
    """)
    return


@app.cell
def _(mo):
    ms_model_pick = mo.ui.dropdown(
        options=["mlp", "transformer", "cnn", "rnn", "gcn"],
        value="transformer",
        label="model",
    )
    ms_dataset_pick = mo.ui.dropdown(
        options=["mlp_example", "transformer", "xor", "pairwise"],
        value="pairwise",
        label="dataset",
    )
    ms_n_slider = mo.ui.slider(start=128, stop=2048, step=128, value=512, label="num_samples")
    ms_epochs_ui = mo.ui.slider(start=1, stop=100, step=1, value=10, label="epochs")
    ms_seeds_ui = mo.ui.number(start=2, stop=20, step=1, value=5, label="num_seeds")
    ms_patience_ui = mo.ui.slider(start=5, stop=50, step=5, value=15, label="patience")
    ms_run_button = mo.ui.run_button(label="Run multi-seed")

    mo.vstack([
        mo.hstack([ms_model_pick, ms_dataset_pick]),
        mo.hstack([ms_n_slider, ms_epochs_ui, ms_seeds_ui]),
        ms_patience_ui,
        ms_run_button,
    ])
    return


app._unparsable_cell(
    r"""
    mo.stop(not ms_run_button.value, mo.md("_Configure and press **Run multi-seed**._"))

    _ms_model = ms_model_pick.value
    _ms_ds = ms_dataset_pick.value
    _ms_n = int(ms_n_slider.value)
    _ms_e = int(ms_epochs_ui.value)
    _ms_num_seeds = int(ms_seeds_ui.value)
    _ms_patience = int(ms_patience_ui.value)
    _ms_target = target_pick.value

    _orig_ms = config.data.num_workers
    config.data.num_workers = 0

    _ensure_translated_dataset(
        model_name=_ms_model,
        archetype=_ms_ds,
        num_samples=_ms_n,
        force_regenerate=True,
    )

    def _run_seed(seed_i):
        try:
            _r = evaluate_pair(
                model_name=_ms_model,
                archetype=_ms_ds,
                epochs=_ms_e,
                batch_size=32,
                num_samples=_ms_n,
                seed=seed_i,
                force_regenerate=True,
                patience=_ms_patience,
                target_params=_ms_target,
                generative=True,
            )
            save_run_results(
                _r,
                archetype=_ms_ds,
                num_samples=_ms_n,
                epochs=_ms_e,
                batch_size=32,
                seed=seed_i,
                patience=_ms_patience,
                extra={"sweep_type": "multi_seed"},
            )
            return _r
        except Exception as _exc:
            return EvalResult(
                model=_ms_model, archetype=_ms_ds, status="error", note=str(_exc)
            )

    with ThreadPoolExecutor(max_workers=_ms_num_seeds) as _pool:
        _futures = [_pool.submit(_run_seed, s) for s in range(1, _ms_num_seeds + 1)]
        ms_results = [f.result() for f in _futures]

    config.data.num_workers = _orig_ms

    ms_model_label = _ms_model
    ms_dataset_label = _ms_ds
    ms_n_used = _ms_n
    ms_epochs_used = _ms_e
    ms_num_seeds_used = _ms_num_seeds
    return (
        ms_dataset_label,
        ms_epochs_used,
        ms_model_label,
        ms_n_used,
        ms_num_seeds_used,
        ms_results,
    )
    """,
    name="_"
)


@app.cell
def _(
    mo,
    ms_dataset_label,
    ms_epochs_used,
    ms_model_label,
    ms_n_used,
    ms_num_seeds_used,
    ms_results,
    np,
    plt,
):
    import pandas as _pd_ms

    _ok_results = [r for r in ms_results if r.status == "ok"]
    _accs_ms = [r.test_metric for r in _ok_results if r.test_metric is not None]
    _losses_ms = [r.test_loss for r in _ok_results if r.test_loss is not None]

    plt.close("all")

    if not _ok_results:
        _output = mo.md("_No successful runs — check model/dataset combination._")
    else:
        _fig_ms, _axes_ms = plt.subplots(1, 3, figsize=(15, 4))
        _fig_ms.suptitle(
            f"Multi-seed results ({ms_num_seeds_used} seeds) — {ms_model_label} on {ms_dataset_label}\n"
            f"{ms_n_used} samples, {ms_epochs_used} epochs",
            fontweight="bold", fontsize=11,
        )
        _MODEL_COLOR = {
            "mlp": "#2196F3", "transformer": "#FF9800", "cnn": "#4CAF50",
            "rnn": "#E91E63", "gcn": "#9C27B0",
        }
        _color = _MODEL_COLOR.get(ms_model_label, "#607D8B")

        # Panel 1: box plot of test accuracy
        _ax_box = _axes_ms[0]
        _bp = _ax_box.boxplot([_accs_ms], patch_artist=True, widths=0.4)
        _bp["boxes"][0].set_facecolor(_color)
        _bp["boxes"][0].set_alpha(0.6)
        for _pt in _accs_ms:
            _ax_box.scatter(1, _pt, color=_color, alpha=0.7, zorder=5, s=40)
        _ax_box.set_xticklabels([ms_model_label])
        _ax_box.set_ylabel("test accuracy")
        _ax_box.set_title(
            f"Test accuracy\nmean={np.mean(_accs_ms):.3f} ± {np.std(_accs_ms):.3f}",
            fontweight="bold", fontsize=9,
        )
        _ax_box.set_ylim(0, 1)
        _ax_box.axhline(0.5, color="gray", linestyle="--", alpha=0.4)
        _ax_box.grid(True, axis="y", alpha=0.25)

        # Panel 2: accuracy over epochs — mean ± std band
        _ax_acc = _axes_ms[1]
        _dfs_val = []
        for _r in _ok_results:
            if _r.metrics_df is not None:
                _df_v = _r.metrics_df.dropna(subset=["val_metric"]).sort_values("epoch")[["epoch", "val_metric"]]
                if not _df_v.empty:
                    _dfs_val.append(_df_v.set_index("epoch")["val_metric"])

        if _dfs_val:
            _combined_acc = _pd_ms.concat(_dfs_val, axis=1)
            _mean_acc = _combined_acc.mean(axis=1)
            _std_acc = _combined_acc.std(axis=1)
            _epochs_idx = _combined_acc.index
            _ax_acc.fill_between(_epochs_idx, _mean_acc - _std_acc, _mean_acc + _std_acc,
                                  color=_color, alpha=0.25, label="±1 std")
            _ax_acc.plot(_epochs_idx, _mean_acc, color=_color, linewidth=2,
                          marker="o", markersize=3, label="mean val accuracy")
            _ax_acc.axhline(0.5, color="gray", linestyle="--", alpha=0.4, linewidth=1)
        _ax_acc.set_title("Val accuracy over epochs", fontweight="bold")
        _ax_acc.set_xlabel("epoch"); _ax_acc.set_ylabel("val accuracy")
        _ax_acc.set_ylim(0, 1); _ax_acc.legend(fontsize=8); _ax_acc.grid(True, alpha=0.25)

        # Panel 3: loss over epochs — mean ± std band
        _ax_loss = _axes_ms[2]
        _dfs_loss = []
        for _r in _ok_results:
            if _r.metrics_df is not None:
                _df_l = _r.metrics_df.dropna(subset=["val_loss"]).sort_values("epoch")[["epoch", "val_loss"]]
                if not _df_l.empty:
                    _dfs_loss.append(_df_l.set_index("epoch")["val_loss"])

        if _dfs_loss:
            _combined_loss = _pd_ms.concat(_dfs_loss, axis=1)
            _mean_loss = _combined_loss.mean(axis=1)
            _std_loss = _combined_loss.std(axis=1)
            _epochs_lidx = _combined_loss.index
            _ax_loss.fill_between(_epochs_lidx, _mean_loss - _std_loss, _mean_loss + _std_loss,
                                   color=_color, alpha=0.25, label="±1 std")
            _ax_loss.plot(_epochs_lidx, _mean_loss, color=_color, linewidth=2,
                           marker="o", markersize=3, label="mean val loss")
        _ax_loss.set_title("Val loss over epochs", fontweight="bold")
        _ax_loss.set_xlabel("epoch"); _ax_loss.set_ylabel("val loss")
        _ax_loss.legend(fontsize=8); _ax_loss.grid(True, alpha=0.25)

        plt.tight_layout()
        _output = _fig_ms

    _output
    return


@app.cell
def _(mo):
    mo.md("""
    ## Attention Heatmap (Transformer only)

    After running the Deep-Dive with a Transformer model, visualise what the attention
    heads learned. Registers forward hooks on each encoder layer to capture attention weights
    from a batch of test samples drawn from the dataset.

    Only available when the Deep-Dive model is `transformer`.
    """)
    return


@app.cell
def _(dd_dataset_name, dd_model_name, dd_result, mo, plt):
    if dd_model_name != "transformer":
        _output = mo.md("_Attention heatmap is only available when the deep-dive model is `transformer`._")
    elif dd_result.status != "ok" or dd_result.model_obj is None:
        _output = mo.md("_Run the deep-dive with the Transformer model first._")
    else:
        _model_attn = dd_result.model_obj
        _model_attn.eval()

        # Extract attention weights by calling self_attn directly with need_weights=True.
        # nn.TransformerEncoderLayer.forward() does not expose attn weights, so im
        # re-run the computation layer-by-layer, calling self_attn manually.
        _n_layers = _model_attn.hparams.n_layers
        _n_heads = _model_attn.hparams.n_heads
        _n_tok_attn = _model_attn.hparams.n_tokens + 1  # +1 for CLS

        # Build a sample input by generating data directly (no file dependency)
        import torch as _torch

        _trans_path = _ensure_translated_dataset(
            model_name="transformer",
            archetype=dd_dataset_name,
            num_samples=64,
            force_regenerate=False,
        )
        _samples = _torch.load(_trans_path, weights_only=False)
        # Take first 8 samples
        _batch_x = _torch.stack([_torch.as_tensor(s[0], dtype=_torch.float32) for s in _samples[:8]])
        _batch_y = _torch.as_tensor([s[1] for s in _samples[:8]], dtype=_torch.float32)

        # Manually run the encoder with need_weights=True for each layer
        with _torch.no_grad():
            _B = _batch_x.size(0)
            _n_tok_raw = _model_attn.hparams.n_tokens
            _x_tok = _batch_x.float().view(_B, _n_tok_raw, -1)
            _x_proj = _model_attn.input_proj(_x_tok)
            _cls = _model_attn.cls_token.expand(_B, -1, -1)
            _x_enc = _torch.cat([_cls, _x_proj], dim=1)  # (B, n_tok+1, d_model)

            _all_attn = []
            _current = _x_enc
            for _li, _layer in enumerate(_model_attn.encoder.layers):
                # Call self_attn with need_weights=True
                _attn_out, _attn_w = _layer.self_attn(
                    _current, _current, _current,
                    need_weights=True, average_attn_weights=True
                )
                _all_attn.append(_attn_w.cpu().numpy())  # (B, n_tok+1, n_tok+1)
                # Continue through the rest of the encoder layer manually
                if hasattr(_layer, "linear"):
                    _current = _layer.norm1(_current + _layer.dropout1(_attn_out)) if hasattr(_layer, "norm1") else _layer.norm(_current + _layer.dropout(_attn_out))
                    _ff_out = _layer.linear2(_layer.dropout(_layer.activation(_layer.linear(_current))))
                    _current = _layer.norm2(_current + _layer.dropout2(_ff_out)) if hasattr(_layer, "norm2") else _layer.norm(_current + _layer.dropout(_ff_out))
                else:
                    _current = _layer.norm(_current + _layer.dropout(_attn_out))

        # Plot: one row per layer, one col per sample (up to 4 samples)
        _n_show = min(4, _B)
        _n_layers_show = len(_all_attn)

        plt.close("all")
        _fig_attn, _axes_attn = plt.subplots(
            _n_layers_show, _n_show,
            figsize=(3.5 * _n_show, 3.0 * _n_layers_show),
            squeeze=False,
        )
        _fig_attn.suptitle(
            f"Attention weights — Transformer on {dd_dataset_name}\n"
            f"rows = layers, cols = samples (averaged over {_n_heads} head(s))",
            fontweight="bold", fontsize=10,
        )

        _tok_labels = ["CLS"] + [f"t{i}" for i in range(_n_tok_raw)]

        for _li in range(_n_layers_show):
            for _si in range(_n_show):
                _ax_a = _axes_attn[_li][_si]
                _w = _all_attn[_li][_si]  # (n_tok+1, n_tok+1)
                _im = _ax_a.imshow(_w, cmap="Blues", vmin=0, vmax=_w.max())
                _ax_a.set_xticks(range(_n_tok_attn))
                _ax_a.set_yticks(range(_n_tok_attn))
                _ax_a.set_xticklabels(_tok_labels, fontsize=6, rotation=45, ha="right")
                _ax_a.set_yticklabels(_tok_labels, fontsize=6)
                _title = f"L{_li} S{_si}"
                if _li == 0:
                    _lbl = int(_batch_y[_si].item())
                    _title += f" (label={_lbl})"
                _ax_a.set_title(_title, fontsize=7, fontweight="bold")
                plt.colorbar(_im, ax=_ax_a, fraction=0.046, pad=0.04)

        plt.tight_layout()
        _output = _fig_attn

    _output
    return


if __name__ == "__main__":
    app.run()
