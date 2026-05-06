import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import sys
    import torch
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from config import config
    from evaluation.archetype_eval import evaluate_pair
    from models.transformer import Transformer

    return Transformer, config, evaluate_pair, mo, torch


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
    return


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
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

        # Noise arrows: tiny, near origin (unmap from [0,1] → [-1,1])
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
        f'PairwiseDirectionDataset — Unit Sphere ({_ds.n_tokens} tokens × {_ds.token_dim} dims)\n'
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
    - **3×2 comparison grid**: 3 datasets × 2 models
    - Per-dataset deep-dive with adjustable epochs and sample count
    """)
    return


@app.cell
def _(config, mo):
    t = config.transformer
    d = config.data
    token_dim = d.input_dim // t.n_tokens
    mo.md(f"""
    ## Architecture

    | param | value |
    |---|---|
    | input_dim | {d.input_dim} |
    | n_tokens | {t.n_tokens} (token_dim = {token_dim}) |
    | d_model | {t.d_model} |
    | n_heads | {t.n_heads} |
    | n_layers | {t.n_layers} |
    | dim_feedforward | {t.dim_feedforward} |
    | dropout | {t.dropout} |

    **Tokenization:** `({d.input_dim},)` → `({t.n_tokens}, {token_dim})` → `({t.n_tokens}, {t.d_model})`

    **Pooling:** learned `[CLS]` token prepended; classifier reads `output[:, 0, :]`.
    """)
    return


@app.cell
def _(Transformer, config, mo, torch):
    _t = config.transformer
    _model = Transformer(
        input_dim=config.data.input_dim,
        n_tokens=_t.n_tokens,
        d_model=_t.d_model,
        n_heads=_t.n_heads,
        n_layers=_t.n_layers,
        dim_feedforward=_t.dim_feedforward,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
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
    ## 3×2 Comparison Grid

    All 6 combinations (3 datasets × 2 models) run in parallel.

    - **`mlp_example`** — trivially local signal; MLP wins, Transformer loses → negative control
    - **`transformer`** — KV-lookup at random positions; 2-hop attention required
    - **`pairwise`** — dot-product sign at random positions; label is quadratic + positional (exp-004)
    """)
    return


@app.cell
def _(mo):
    n_slider = mo.ui.slider(start=128, stop=2048, step=128, value=512, label="num_samples")
    e_dropdown = mo.ui.dropdown(options=[1, 2, 5, 10, 20], value=5, label="epochs")
    compare_button = mo.ui.run_button(label="Run 3×2 comparison")

    mo.vstack([n_slider, e_dropdown, compare_button])
    return compare_button, e_dropdown, n_slider


@app.cell
def _(compare_button, config, e_dropdown, evaluate_pair, mo, n_slider):
    from concurrent.futures import ThreadPoolExecutor

    mo.stop(not compare_button.value, mo.md("_Press **Run 3×2 comparison** to train all six combinations._"))

    _n = int(n_slider.value)
    _e = int(e_dropdown.value)

    _orig_workers = config.data.num_workers
    config.data.num_workers = 0

    _pairs = [
        ("mlp",         "mlp_example", True),
        ("transformer", "mlp_example", False),
        ("mlp",         "transformer", True),
        ("transformer", "transformer", False),
        ("mlp",         "pairwise",    True),
        ("transformer", "pairwise",    False),
    ]

    def _run(model_name, archetype, force_regenerate):
        return evaluate_pair(
            model_name=model_name,
            archetype=archetype,
            epochs=_e,
            batch_size=32,
            num_samples=_n,
            seed=42,
            force_regenerate=force_regenerate,
        )

    with ThreadPoolExecutor(max_workers=6) as _pool:
        _futures = [_pool.submit(_run, m, a, f) for m, a, f in _pairs]
        _results = {(m, a): fut.result() for (m, a, _), fut in zip(_pairs, _futures)}

    config.data.num_workers = _orig_workers

    def _acc(r):
        return f"{r.test_metric:.4f}" if r.status == "ok" and r.test_metric is not None else "-"

    _r = {key: _acc(val) for key, val in _results.items()}

    mo.md(f"""
    ## Results — {_n} samples, {_e} epoch(s)

    | dataset \\ model | MLP | Transformer |
    |---|---|---|
    | `mlp_example` | **{_r[("mlp","mlp_example")]}** | {_r[("transformer","mlp_example")]} |
    | `transformer` | {_r[("mlp","transformer")]} | **{_r[("transformer","transformer")]}** |
    | `pairwise` | {_r[("mlp","pairwise")]} | **{_r[("transformer","pairwise")]}** |

    Bold = expected winner. Transformer rows should show MLP near 0.50, Transformer high.
    """)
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
        options=["mlp", "transformer"], value="transformer", label="model"
    )
    dataset_pick = mo.ui.dropdown(
        options=["mlp_example", "transformer", "xor", "pairwise"],
        value="pairwise",
        label="dataset",
    )
    n_slider2 = mo.ui.slider(start=128, stop=4096, step=128, value=1024, label="num_samples")
    e_slider2 = mo.ui.slider(start=1, stop=50, step=1, value=10, label="epochs")
    run_button2 = mo.ui.run_button(label="Run")

    mo.vstack([model_pick, dataset_pick, n_slider2, e_slider2, run_button2])
    return dataset_pick, e_slider2, model_pick, n_slider2, run_button2


@app.cell
def _(
    config,
    dataset_pick,
    e_slider2,
    evaluate_pair,
    mo,
    model_pick,
    n_slider2,
    run_button2,
):
    mo.stop(not run_button2.value, mo.md("_Configure and press **Run**._"))

    _orig2 = config.data.num_workers
    config.data.num_workers = 0

    _r2 = evaluate_pair(
        model_name=model_pick.value,
        archetype=dataset_pick.value,
        epochs=int(e_slider2.value),
        batch_size=32,
        num_samples=int(n_slider2.value),
        seed=42,
        force_regenerate=True,
    )

    config.data.num_workers = _orig2

    if _r2.status == "ok":
        _out = f"""
    **model:** {model_pick.value} | **dataset:** {dataset_pick.value}
    | {int(n_slider2.value)} samples | {int(e_slider2.value)} epochs

    - test_metric: **{_r2.test_metric:.4f}**
    - test_loss:   **{_r2.test_loss:.4f}**
    """
    else:
        _out = f"status: {_r2.status} — {_r2.note}"

    mo.md(_out)
    return


if __name__ == "__main__":
    app.run()
