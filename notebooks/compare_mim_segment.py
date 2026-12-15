import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    return Path, json, mo, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # `mim test` vs `scripts/segment.py` on BUSBRA fold 1

    Compares the run-level metrics that mmengine writes to `<work-dir>/<timestamp>/<timestamp>.json`
    for both commands of `run.sh` (4 and 8 points). These files hold one aggregate value per
    metric: no per-case values, so no distributions, confidence intervals or HD95 can be
    derived from them.
    """)
    return


@app.cell
def _(Path):
    ROOT_DIR = Path(__file__).parents[1]
    SOURCES = {
        "mim": ROOT_DIR / "work_dir" / "busbra_fold1_mim",
        "segment.py": ROOT_DIR / "work_dir" / "busbra_fold1",
    }
    N_POINTS = (4, 8)
    return N_POINTS, SOURCES


@app.cell
def _(N_POINTS, SOURCES, json, mo, pd):
    def load_metrics(run_dir):
        files = sorted(run_dir.glob("*/*.json"))
        mo.stop(len(files) != 1, mo.md(f"Expected one json in `{run_dir}`, found {len(files)}"))
        return json.loads(files[0].read_text())

    metrics = pd.DataFrame(
        {
            (n, name): load_metrics(root / f"UltraS4M_majmin_{n}pts")
            for n in N_POINTS
            for name, root in SOURCES.items()
        }
    ).drop(["data_time", "time"])
    metrics.columns.names = ["points", "run"]
    return (metrics,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Metrics, `segment.py` minus `mim`
    """)
    return


@app.cell
def _(N_POINTS, metrics, pd):
    _diff = pd.DataFrame(
        {f"{n} pts": metrics[(n, "segment.py")] - metrics[(n, "mim")] for n in N_POINTS}
    )
    _table = pd.concat(
        {
            f"{n} pts": pd.DataFrame(
                {
                    "mim": metrics[(n, "mim")],
                    "segment.py": metrics[(n, "segment.py")],
                    "diff": _diff[f"{n} pts"],
                }
            )
            for n in N_POINTS
        },
        axis=1,
    )
    _table.round(4)
    return


if __name__ == "__main__":
    app.run()
