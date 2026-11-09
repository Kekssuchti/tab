"""F7: training-data augmentation with external observations.

Regenerate with:

    uv run python -m src.plotting.augmentation

This figure fixes the complete external training pool and varies the number of
local target-center observations. It is declared per prediction task and target
center in `src.plotting.experiments`; a declaration without a registered
experiment, or without its matched local-only reference, is reported and skipped
rather than replaced by another experiment.

Every panel evaluates the designated target center. The external source is the
other center, so the figure keeps its training-source identity in the file name.

All-model renders also export both metrics to one CSV per target and direction
under ``plots/augmentation/<target>/``, independent of the figure metric/view.
Use ``--csv-only`` to refresh those tables without changing any figures; that
mode ignores PLOT_MODEL_SET and PLOT_METRIC. Values use the original 0–1 metric
scale; min/max columns describe repeat ranges, not bootstrap confidence bounds.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from mlflow import MlflowClient
from src.config import config
from src.mlflow.evaluation_data import DEFAULT_TRACKING_URI
from src.plotting.defaults import DATASET_COLORS, MetricPanelSettings, dataset_label, metric_label, set_plot_style
from src.plotting.experiments import DATA_SOURCES, MAIN_TARGETS, tasks_for, warn_skipped
from src.plotting.model_sets import MODEL_SET, PLOT_METRICS, plot_dir
from src.plotting.scientific_figstyle import PALETTE, WIDE, figure_grid, panel_labels, save
from src.plotting.utils import (
    FullExternalAugmentation,
    IncompleteExperimentError,
    MissingExperimentError,
    PlotArtifacts,
    load_plot_artifacts,
    prepare_full_external_augmentation,
)
from src.plotting.utils.augmentation import COMBINED, LOCAL_ONLY, reuse_full_pool_runs
from src.plotting.utils.rendering import (
    instance_plot_styles,
    interval_axis_limits,
    log_sample_ticks,
    short_count,
)
from src.plotting.utils.runs import read_training_sample_seed, select_artifact_runs


@dataclass(frozen=True)
class DataSettings:
    """Run/model selection and F7 output location."""

    pipeline_runs: tuple[str, ...] | None = None
    models: tuple[str, ...] | None = None
    exclude_models: tuple[str, ...] | None = None
    output_dir: Path = plot_dir("augmentation")
    csv_dir: Path = config.dir_plots / "augmentation"


@dataclass(frozen=True)
class VisualSettings(MetricPanelSettings):
    """Locally editable presentation choices for F7."""

    metrics: tuple[str, ...] = PLOT_METRICS
    show_ci: bool = True
    ci_level: float = 0.95
    figure_width: float = WIDE
    panel_height_ratio: float = 0.34
    max_columns: int = 3
    marker_size: float = 3.8
    line_width: float = 1.1
    ci_line_width: float = 0.7
    cap_size: float = 1.8
    ci_alpha: float = 0.7
    max_x_ticks: int = 6
    axis_padding_fraction: float = 0.08
    combined_color: str = PALETTE["purple"]
    output_formats: tuple[str, ...] = ("pdf",)


DATA = DataSettings()
VISUAL = VisualSettings()

_CONDITION_STYLES = {
    LOCAL_ONLY: {"marker": "o", "linestyle": "-"},
    COMBINED: {"marker": "^", "linestyle": "--"},
}


def make_full_external_figure(
    data: FullExternalAugmentation,
    metric: str,
    visual: VisualSettings = VISUAL,
) -> Figure:
    """Draw local-only versus full-external-plus-local curves for one metric."""
    set_plot_style()
    rows = _metric_rows(data.performance, data.metrics, metric, data.local_center)
    fig, axes, column_count = _model_grid(len(data.model_instances), visual)
    styles = instance_plot_styles(data.model_metadata)
    limits = interval_axis_limits(
        rows,
        scale=visual.score_scale,
        show_ci=visual.show_ci,
        padding_fraction=visual.axis_padding_fraction,
    )
    positions = _sample_axis(axes[0], data.local_counts, visual)

    for ax, instance in zip(axes, data.model_instances, strict=True):
        instance_rows = rows.loc[rows["model_instance"].astype(str).eq(instance)]
        for condition in (LOCAL_ONLY, COMBINED):
            cell = instance_rows.loc[instance_rows["training_condition"].eq(condition)].sort_values("local_count")

            _draw_condition(ax, cell, condition, positions, data, visual)
        ax.set_ylim(limits)
        ax.grid(axis="both")
        ax.annotate(
            styles[instance][1],
            xy=(1, 1),
            xycoords="axes fraction",
            xytext=(-2, -2),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize="small",
            fontweight="bold",
        )

    for ax in axes[::column_count]:
        ax.set_ylabel(f"{metric_label(metric)} on {dataset_label(data.local_center)}")
    for ax in _bottom_row(axes, column_count):
        ax.set_xlabel(f"{dataset_label(data.local_center)} training observations")
    legend = _condition_legend(data, visual)
    fig.legend(*legend, loc="outside upper center", ncol=2)
    panel_labels(axes)
    return fig


def _metric_rows(performance: pd.DataFrame, metrics: tuple[str, ...], metric: str, center: str) -> pd.DataFrame:
    if metric not in metrics:
        raise ValueError(f"Metric {metric!r} is unavailable; prepared metrics: {list(metrics)}")
    rows = performance.loc[performance["metric"].eq(metric) & performance["dataset"].eq(center)].copy()
    if rows.empty:
        raise ValueError(f"No {metric!r} rows are available for evaluation center {center!r}")
    return rows


def _draw_condition(
    ax,
    cell: pd.DataFrame,
    condition: str,
    positions: dict[int, float],
    data: FullExternalAugmentation,
    visual: VisualSettings,
) -> None:
    color = DATASET_COLORS[data.local_center] if condition == LOCAL_ONLY else visual.combined_color
    style = _CONDITION_STYLES[condition]
    curve = cell.loc[cell["local_count"].gt(0)].sort_values("local_count").copy()
    curve["position"] = curve["local_count"].astype(int).map(positions).astype(float)
    _draw_curve(ax, curve["position"], curve, color, style, label=condition, visual=visual)


def _draw_curve(
    ax,
    x: pd.Series,
    rows: pd.DataFrame,
    color: str,
    style: dict[str, str],
    *,
    label: str,
    visual: VisualSettings,
) -> None:
    estimates = visual.score_scale * rows["estimate"].to_numpy(dtype=float)
    lower = visual.score_scale * rows["lower"].to_numpy(dtype=float)
    upper = visual.score_scale * rows["upper"].to_numpy(dtype=float)
    ax.errorbar(
        x.to_numpy(dtype=float),
        estimates,
        yerr=np.vstack((estimates - lower, upper - estimates)) if visual.show_ci else None,
        color=color,
        marker=style["marker"],
        linestyle=style["linestyle"] if len(x) > 1 else "none",
        markersize=visual.marker_size,
        linewidth=visual.line_width,
        elinewidth=visual.ci_line_width,
        capsize=visual.cap_size if visual.show_ci else 0,
        alpha=visual.ci_alpha if visual.show_ci else 1.0,
        label=label,
    )


def _condition_legend(data: FullExternalAugmentation, visual: VisualSettings) -> tuple[list, list[str]]:
    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            marker=_CONDITION_STYLES[condition]["marker"],
            linestyle=_CONDITION_STYLES[condition]["linestyle"],
            markersize=visual.marker_size,
            linewidth=visual.line_width,
            label=label,
        )
        for condition, color, label in (
            (LOCAL_ONLY, DATASET_COLORS[data.local_center], f"Local {dataset_label(data.local_center)} only"),
            (
                COMBINED,
                visual.combined_color,
                f"Complete {dataset_label(data.external_source)} + local",
            ),
        )
    ]
    return handles, [handle.get_label() for handle in handles]


def _sample_axis(ax, local_counts: tuple[int, ...], visual: VisualSettings) -> dict[int, float]:
    """Set the local-count axis and return the drawn position of each count."""
    if not local_counts:
        raise ValueError("Augmentation requires at least one positive local training count")
    positions = {count: float(count) for count in local_counts}
    ax.set_xscale("log", base=2)
    ax.set_xlim(min(local_counts) / 1.6, max(local_counts) * 1.6)
    ticks = log_sample_ticks(local_counts, visual.max_x_ticks)
    ax.set_xticks([positions[value] for value in ticks], [short_count(value) for value in ticks])
    ax.minorticks_off()
    return positions


def _model_grid(count: int, visual: VisualSettings) -> tuple[Figure, list, int]:
    if count < 1:
        raise ValueError("Cannot draw an augmentation figure without models")
    if visual.max_columns < 1:
        raise ValueError("max_columns must be positive")
    column_count = min(visual.max_columns, math.ceil(math.sqrt(count)))
    row_count = math.ceil(count / column_count)
    fig, axes = figure_grid(
        row_count,
        column_count,
        width=visual.figure_width,
        row_height=visual.panel_height_ratio,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    flat = list(axes.ravel())
    for ax in flat[count:]:
        ax.set_axis_off()
    return fig, flat[:count], column_count


def _bottom_row(axes: list, column_count: int) -> list:
    """Return the axes of the final grid row, which may be partially filled."""
    remainder = len(axes) % column_count
    return axes[len(axes) - (remainder or column_count) :]


def augmentation_values(data: FullExternalAugmentation) -> pd.DataFrame:
    """Put the exact plotted summaries side by side on their original 0–1 scale."""
    rows = data.performance.loc[lambda frame: frame["dataset"].eq(data.local_center)]
    keys = ["model_name", "model_instance", "metric", "local_count"]
    values = ["estimate", "lower", "upper", "run_count"]
    conditions = []
    for condition in (LOCAL_ONLY, COMBINED):
        conditions.append(
            rows.loc[rows["training_condition"].eq(condition), keys + values].rename(
                columns={
                    "estimate": f"{condition}_mean",
                    "lower": f"{condition}_min",
                    "upper": f"{condition}_max",
                    "run_count": f"{condition}_repeats",
                }
            )
        )
    table = conditions[0].merge(conditions[1], on=keys, how="outer", validate="one_to_one")
    table.insert(0, "target", data.target)
    table.insert(1, "evaluation_center", data.local_center)
    table.insert(2, "external_source", data.external_source)
    table.insert(3, "external_count", data.external_count)
    table["combined_minus_local_mean"] = table["combined_mean"] - table["local_only_mean"]
    return table.sort_values(["model_name", "model_instance", "metric", "local_count"]).reset_index(drop=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        action="append",
        dest="targets",
        choices=MAIN_TARGETS,
        help="Prediction target to rebuild; repeat for several. Defaults to all three main targets.",
    )
    parser.add_argument(
        "--evaluation-center",
        action="append",
        dest="evaluation_centers",
        choices=DATA_SOURCES,
        help="Designated target center; repeat for several. Defaults to both centers.",
    )
    parser.add_argument("--run-id", action="append", dest="run_ids")
    parser.add_argument("--seed", type=int, help="Keep augmentation runs with this training_sample_seed.")
    parser.add_argument(
        "--csv-only", action="store_true", help="Export both metrics and all models without rendering PDFs."
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_ids = tuple(args.run_ids) if args.run_ids else DATA.pipeline_runs
    tasks = tasks_for("augmentation_full_external", args.targets, evaluation_centers=args.evaluation_centers)
    if len(tasks) > 1 and run_ids:
        raise SystemExit("--run-id pins one augmentation input; select exactly one target and evaluation center")
    for task in tasks:
        _run_task(task, run_ids, args.seed, csv_only=args.csv_only)


def _run_task(task, run_ids: tuple[str, ...] | None, seed: int | None, *, csv_only: bool = False) -> None:
    """Scope large sweep frames to one task, including skipped/failed tasks."""
    print(f"\n=== {task.label} [{task.direction}] ({task.experiment_name or 'not registered'})")
    if task.experiment_name is None:
        warn_skipped(task, "the intended augmentation experiment has not been registered yet")
        return
    try:
        artifacts = load_plot_artifacts(
            task.experiment_name,
            pipeline_runs=run_ids,
            models=DATA.models,
            exclude_models=DATA.exclude_models,
            expected_target=task.target,
            apply_model_view=not csv_only,
        )
    except MissingExperimentError as missing:
        warn_skipped(task, missing)
        return

    if seed is not None:
        client = MlflowClient(tracking_uri=DEFAULT_TRACKING_URI)
        selected_ids = [run_id for run_id in artifacts.run_ids if read_training_sample_seed(client, run_id) == seed]
        if not selected_ids:
            warn_skipped(task, f"no augmentation runs record training_sample_seed={seed}")
            return
        artifacts = select_artifact_runs(artifacts, selected_ids)

    reciprocal_tasks = tasks_for(
        "augmentation_full_external", [task.target], evaluation_centers=[str(task.training_source)]
    )
    reciprocal_name = reciprocal_tasks[0].experiment_name
    if reciprocal_name is not None:
        try:
            reciprocal = load_plot_artifacts(
                reciprocal_name,
                models=DATA.models,
                exclude_models=DATA.exclude_models,
                expected_target=task.target,
                include_bootstrap=False,
                apply_model_view=not csv_only,
            )
        except MissingExperimentError as missing:
            print(f"note: reciprocal full-data endpoint unavailable: {missing}", file=sys.stderr)
        else:
            artifacts = reuse_full_pool_runs(artifacts, reciprocal)
            del reciprocal

    try:
        _run_full_external(
            task,
            artifacts,
            str(task.evaluation_center),
            str(task.training_source),
            VISUAL,
            DATA.output_dir,
            csv_only=csv_only,
        )
    except IncompleteExperimentError as incomplete:
        warn_skipped(task, incomplete)


def _load_single_source_reference(task, source: str, *, apply_model_view: bool = True) -> PlotArtifacts | None:
    """Load the declared single-source sweep of one center, when it is registered.

    That experiment also supplies the center's learning curves, so its runs carry
    the training-side sample seeds and realized counts an augmentation reference
    has to match; the preparation keeps only the matched cells.
    """
    declared = tasks_for("sample_size", [task.target], training_sources=[source])
    if len(declared) != 1 or declared[0].experiment_name is None:
        print(f"note: no single-source {dataset_label(source)} sweep is registered for this task", file=sys.stderr)
        return None
    try:
        artifacts = load_plot_artifacts(
            declared[0].experiment_name,
            models=DATA.models,
            exclude_models=DATA.exclude_models,
            expected_target=task.target,
            expected_training_source=source,
            apply_model_view=apply_model_view,
        )
    except MissingExperimentError as missing:
        print(f"warning: {declared[0].experiment_name!r} reference unavailable: {missing}", file=sys.stderr)
        return None
    print(f"Reference sweep {declared[0].experiment_name!r}: {len(artifacts.run_ids)} pipeline runs")
    return artifacts


def _common_roster(*items: PlotArtifacts) -> tuple[PlotArtifacts, ...]:
    """Restrict every input to the models all of them evaluated.

    A single-source sweep and an augmentation sweep may have been run with
    different model sets. Comparing them requires one shared roster: the models
    missing anywhere are reported rather than silently compared over unequal
    panels, and an explicitly pinned roster (DATA.models) must cover them all.
    """
    selected = [item for item in items if item is not None]
    rosters = [set(item.metrics["model_instance"].astype(str)) for item in selected]
    common = set.intersection(*rosters)
    if not common:
        raise ValueError("The augmentation inputs share no evaluated model")
    excluded = {item.experiment_name: sorted(roster - common) for item, roster in zip(selected, rosters, strict=True)}
    if DATA.models is not None and any(excluded.values()):
        raise ValueError(
            "The pinned DATA.models roster is not covered by every input; missing: "
            + str({name: models for name, models in excluded.items() if models})
        )
    for name, models in excluded.items():
        if models:
            print(f"  note: {models} are not evaluated in {name!r} and are left out of this figure")
    return tuple(
        item
        if roster == common
        else PlotArtifacts(
            metrics=item.metrics.loc[item.metrics["model_instance"].astype(str).isin(common)].copy(),
            bootstrap_scores=item.bootstrap_scores.loc[
                item.bootstrap_scores["model_instance"].astype(str).isin(common)
            ].copy(),
            experiment_name=item.experiment_name,
            run_ids=item.run_ids,
            run_shards=item.run_shards,
        )
        for item, roster in zip(selected, rosters, strict=True)
    )


def _run_full_external(
    task, artifacts, local_center: str, external_source: str, visual, output_dir: Path, *, csv_only: bool = False
) -> None:
    export_csv = csv_only or MODEL_SET == "all"
    local_reference = _load_single_source_reference(task, local_center, apply_model_view=not csv_only)
    artifacts, local_reference = _common_roster(artifacts, local_reference)
    prepared = prepare_full_external_augmentation(
        artifacts,
        local_center=local_center,
        external_source=external_source,
        metrics=("roc_auc", "prc_auc") if export_csv else visual.metrics,
        ci_level=visual.ci_level,
        local_only_artifacts=local_reference,
    )
    print("Selected augmentation pipeline runs: " + ", ".join(artifacts.run_ids))
    if prepared.local_only_experiment is not None:
        print(f"Local-only reference experiment: {prepared.local_only_experiment!r}")
    if prepared.dropped_runs:
        print("Unmatched reference runs not drawn (different repeat seeds): " + ", ".join(prepared.dropped_runs))
    if export_csv:
        csv_path = DATA.csv_dir / prepared.target / f"{external_source}_to_{local_center}_full_external.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        augmentation_values(prepared).to_csv(csv_path, index=False)
        print("values: " + str(csv_path.relative_to(config.dir_root)))
    if csv_only:
        return
    output_root = output_dir / prepared.target
    for metric in visual.metrics:
        stem = output_root / f"{external_source}_to_{local_center}_full_external"
        outputs = save(make_full_external_figure(prepared, metric, visual), str(stem), formats=visual.output_formats)
        for output in outputs:
            print("figure: " + str(Path(output).relative_to(config.dir_root)))


if __name__ == "__main__":
    main()
