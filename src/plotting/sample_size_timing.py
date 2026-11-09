"""Preparation and prediction time over training sample count, from MLflow.

Regenerate: uv run python -m src.plotting.sample_size_timing [--target mortality]
Outputs: plots/sample_size_timing/<all|main>/<target>/<tudd|mimic>_timing.pdf.
PLOT_MODEL_SET selects the existing all/main model views; no score metric applies.
Each training source gets one figure with preparation and prediction panels,
showing the mean and min/max of three repeats. T_prep is CV/HPO plus final fit;
T_pred sums both test predictions.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import pandas as pd
from matplotlib.figure import Figure

from src.config import config
from src.plotting.defaults import dataset_label, set_plot_style
from src.plotting.experiments import tasks_for, warn_skipped
from src.plotting.model_sets import MODEL_SET
from src.plotting.scientific_figstyle import WIDE, figure_grid, panel_labels, save
from src.plotting.utils.artifacts import MissingExperimentError, PlotArtifacts, load_plot_artifacts
from src.plotting.utils.rendering import instance_plot_styles, log_sample_ticks, short_count
from src.plotting.utils.runs import validate_model_identity, validated_point_rows


@dataclass(frozen=True)
class VisualSettings:
    figure_width: float = WIDE
    row_height: float = 0.48
    log_time_axis: bool = True
    show_repeat_range: bool = True
    legend_columns: int = 7 if MODEL_SET == "main" else 5
    output_formats: tuple[str, ...] = ("pdf",)


VISUAL = VisualSettings()
TIMINGS = {
    "T_prep": r"Preparation time $T_{\mathrm{prep}}$ (s)",
    "T_pred": r"Prediction time $T_{\mathrm{pred}}$ (s)",
}


def prepare_timings(artifacts: PlotArtifacts) -> pd.DataFrame:
    """Count each model/repeat once, not once per evaluation cohort or CI row."""
    columns = ["training_time", "predict_time_mimic", "predict_time_tudd"]
    data = validated_point_rows(
        artifacts, metrics=columns, datasets=("mimic", "tudd"), description="sample-size timing"
    )
    rows = data.points
    validate_model_identity(rows)

    keys = ["pipeline_mlflow_run_id", "model_instance"]
    rows[columns] = rows[columns].apply(pd.to_numeric, errors="coerce")
    rows = rows.drop_duplicates(keys).copy()
    rows["training_size"] = rows["pipeline_mlflow_run_id"].map(data.training_sizes)
    rows["T_prep"] = rows["training_time"]
    rows["T_pred"] = rows["predict_time_mimic"] + rows["predict_time_tudd"]
    summary = (
        rows.melt(
            id_vars=["training_size", "model_name", "model_instance"],
            value_vars=list(TIMINGS),
            var_name="timing",
            value_name="seconds",
        )
        .groupby(["training_size", "model_name", "model_instance", "timing"], sort=False)["seconds"]
        .agg(estimate="mean", lower="min", upper="max", repeats="size")
        .reset_index()
    )

    return summary


def make_figure(summary: pd.DataFrame, source: str, visual: VisualSettings = VISUAL) -> Figure:
    """Pair preparation and prediction for one training source, with shared axes."""
    set_plot_style()
    if visual.log_time_axis and summary["lower"].le(0).any():
        raise ValueError("Log time axes require positive timings; set VISUAL.log_time_axis=False for zeros")
    styles = instance_plot_styles(summary)
    fig, axes = figure_grid(
        1,
        len(TIMINGS),
        width=visual.figure_width,
        row_height=visual.row_height,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ax, timing in zip(axes.flat, TIMINGS, strict=True):
        rows = summary.query("timing == @timing")
        for instance, (style, label) in styles.items():
            curve = rows.loc[rows["model_instance"].eq(instance)].sort_values("training_size")
            if curve.empty:
                continue
            ax.plot(
                curve["training_size"],
                curve["estimate"],
                color=style.color,
                marker=style.marker,
                linestyle=style.linestyle,
                label=label,
            )
            if visual.show_repeat_range:
                ax.fill_between(
                    curve["training_size"],
                    curve["lower"],
                    curve["upper"],
                    color=style.color,
                    alpha=0.12,
                    linewidth=0,
                )
        sizes = tuple(sorted(rows["training_size"].unique()))
        ticks = log_sample_ticks(sizes, 6)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [short_count(value) for value in ticks])
        ax.set_xlabel(f"{dataset_label(source)} training samples")
        if visual.log_time_axis:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.set_ylabel(TIMINGS[timing])
        ax.tick_params(axis="y", labelleft=True)
        ax.grid(which="major", axis="both")
    # Keep only visible log ticks; distant decades confuse the shared audit.
    if visual.log_time_axis:
        lower, upper = axes[0, 0].get_ylim()
        axes[0, 0].set_yticks([tick for tick in axes[0, 0].get_yticks() if lower <= tick <= upper])
    entries = {}
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        entries.update(zip(labels, handles, strict=True))
    labels = list(entries)
    columns = visual.legend_columns
    order = [index for column in range(columns) for index in range(column, len(labels), columns)]
    fig.legend(
        [entries[labels[index]] for index in order],
        [labels[index] for index in order],
        loc="outside upper center",
        ncol=columns,
    )
    panel_labels(axes)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", action="append", dest="targets")
    args = parser.parse_args()
    for task in tasks_for("sample_size", args.targets):
        if task.experiment_name is None:
            warn_skipped(task, "the intended experiment has not been registered yet")
            continue
        try:
            artifacts = load_plot_artifacts(
                task.experiment_name,
                include_bootstrap=False,
                expected_target=task.target,
                expected_training_source=task.training_source,
            )
        except MissingExperimentError as missing:
            warn_skipped(task, missing)
            continue
        summary = prepare_timings(artifacts)
        print(f"{task.experiment_name}: three repeats per model/sample size")
        output_dir = config.dir_plots / "sample_size_timing" / MODEL_SET / task.target
        output_dir.mkdir(parents=True, exist_ok=True)
        fig = make_figure(summary, task.training_source)
        stem = output_dir / f"{task.training_source}_timing"
        for output in save(fig, str(stem), formats=VISUAL.output_formats):
            print(f"figure: {output}")


if __name__ == "__main__":
    main()
