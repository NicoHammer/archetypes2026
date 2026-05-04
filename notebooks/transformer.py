import marimo

__generated_with = "0.23.2"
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
def _(mo):
    mo.md("""
    # Transformer — Interactive Notebook

    - Architecture summary and parameter count
    - Forward-pass smoke test
    - **2×2 comparison**: MLP vs Transformer on both datasets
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
    ## 2×2 Comparison

    Both models × both datasets, all four runs in parallel.

    - **mlp_example** — signal is `sum(x[:32]) − sum(x[32:])`. Trivially local; MLP wins.
    - **transformer** — key-value lookup at randomized positions. Requires attention; Transformer should win.
    """)
    return


@app.cell
def _(mo):
    n_slider = mo.ui.slider(start=128, stop=2048, step=128, value=512, label="num_samples")
    e_dropdown = mo.ui.dropdown(options=[1, 2, 5, 10, 20], value=5, label="epochs")
    compare_button = mo.ui.run_button(label="Run 2×2 comparison")

    mo.vstack([n_slider, e_dropdown, compare_button])
    return compare_button, e_dropdown, n_slider


@app.cell
def _(compare_button, config, e_dropdown, evaluate_pair, mo, n_slider):
    from concurrent.futures import ThreadPoolExecutor

    mo.stop(not compare_button.value, mo.md("_Press **Run 2×2 comparison** to train all four combinations._"))

    _n = int(n_slider.value)
    _e = int(e_dropdown.value)

    _orig_workers = config.data.num_workers
    config.data.num_workers = 0

    _pairs = [
        ("mlp",         "mlp_example", True),
        ("transformer", "mlp_example", False),
        ("mlp",         "transformer", True),
        ("transformer", "transformer", False),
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

    with ThreadPoolExecutor(max_workers=4) as _pool:
        _futures = [_pool.submit(_run, m, a, f) for m, a, f in _pairs]
        _results = {(m, a): fut.result() for (m, a, _), fut in zip(_pairs, _futures)}

    config.data.num_workers = _orig_workers

    def _acc(r):
        return f"{r.test_acc:.4f}" if r.status == "ok" and r.test_acc is not None else "-"

    _r_mlp_mlp   = _acc(_results[("mlp",         "mlp_example")])
    _r_tr_mlp    = _acc(_results[("transformer", "mlp_example")])
    _r_mlp_tr    = _acc(_results[("mlp",         "transformer")])
    _r_tr_tr     = _acc(_results[("transformer", "transformer")])

    mo.md(f"""
    ## Results — {_n} samples, {_e} epoch(s)

    | dataset \\ model | MLP | Transformer |
    |---|---|---|
    | mlp_example | **{_r_mlp_mlp}** | {_r_tr_mlp} |
    | transformer | {_r_mlp_tr} | **{_r_tr_tr}** |

    Diagonal should dominate: each architecture wins on its own archetype dataset.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Per-Dataset Deep-Dive

    Run a single model/dataset pair with more control.
    """)
    return


@app.cell
def _(mo):
    model_pick = mo.ui.dropdown(options=["mlp", "transformer"], value="transformer", label="model")
    dataset_pick = mo.ui.dropdown(options=["mlp_example", "transformer"], value="transformer", label="dataset")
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

    _r = evaluate_pair(
        model_name=model_pick.value,
        archetype=dataset_pick.value,
        epochs=int(e_slider2.value),
        batch_size=32,
        num_samples=int(n_slider2.value),
        seed=42,
        force_regenerate=True,
    )

    config.data.num_workers = _orig2

    if _r.status == "ok":
        _out = f"""
    **model:** {model_pick.value} | **dataset:** {dataset_pick.value}
    | {int(n_slider2.value)} samples | {int(e_slider2.value)} epochs

    - test_acc:  **{_r.test_acc:.4f}**
    - test_loss: **{_r.test_loss:.4f}**
    """
    else:
        _out = f"status: {_r.status} — {_r.note}"

    mo.md(_out)
    return


if __name__ == "__main__":
    app.run()
