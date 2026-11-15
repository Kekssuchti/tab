import marimo

__generated_with = "0.24.2"
app = marimo.App()


@app.cell
def _():
    import sys

    import pandas as pd

    sys.path.append("/var/home/keks/projects/tab")

    import dtale

    from src.config import config
    from src.utils.dataset_utils import standard_preprocessing

    return config, dtale, pd, standard_preprocessing


@app.cell
def _(config, pd):
    df_tudd = pd.read_csv(config.dir_data / "extracted" / "tudd_mean_100_full.csv")

    df_mimic = pd.read_csv(config.dir_data / "extracted" / "mimic4_mean_100_full.csv")

    df_tudd_read = pd.read_csv(config.dir_data / "extracted" / "tudd_readmission.csv")

    df_mimic_read = pd.read_csv(config.dir_data / "extracted" / "mimic4_readmission.csv")
    return df_mimic, df_mimic_read, df_tudd, df_tudd_read


@app.cell
def _(df_tudd, dtale):
    dtale.show(df_tudd)
    return


@app.cell
def _(df_mimic_read, dtale):
    dtale.show(df_mimic_read)
    return


@app.cell
def _(df_tudd_read, dtale):
    dtale.show(df_tudd_read)
    return


@app.cell
def _(config, df_tudd, pd, standard_preprocessing):
    df_tudd_filter = standard_preprocessing(df_tudd, "tudd", readmission=False)

    df_tudd_filt = pd.read_csv(config.dir_data / "filtered" / "tudd_mean_100_full.csv")

    print("original:\t\t", len(df_tudd))
    print("filter paper:\t", len(df_tudd_filt))
    print("my filter:\t\t", len(df_tudd_filter))

    print(df_tudd_filt.shape)
    print(df_tudd_filter.shape)
    return df_tudd_filt, df_tudd_filter


@app.cell
def _(df_tudd):
    df_tudd["Urea+100%mean"].describe()
    return


@app.cell
def _(df_tudd_filt):
    df_tudd_filt["Urea+100%mean"].describe()
    return


@app.cell
def _(df_tudd_filter):
    df_tudd_filter["Urea+100%mean"].describe()
    return


@app.cell
def _(df_mimic):
    df_mimic["Urea+100%mean"].describe()
    return


@app.cell
def _(df_tudd_filt):
    df_tudd_filt.columns
    return


@app.cell
def _(config, df_tudd_read, pd, standard_preprocessing):
    df_tudd_read_filter = standard_preprocessing(df_tudd_read, "tudd", readmission=True)

    df_tudd_read_filt = pd.read_csv(config.dir_data / "filtered" / "tudd_readmission.csv")

    print("original: \t\t", len(df_tudd_read))
    print("filter paper: \t", len(df_tudd_read_filt))
    print("my filter: \t\t", len(df_tudd_read_filter))

    print(df_tudd_read_filt.shape)
    print(df_tudd_read_filter.shape)
    return (df_tudd_read_filter,)


@app.cell
def _(df_tudd_read_filter, dtale):
    dtale.show(df_tudd_read_filter)
    return


@app.cell
def _(df_tudd_filt, df_tudd_filter):
    missing_cols = df_tudd_filt.columns[~df_tudd_filt.columns.isin(df_tudd_filter.columns)]
    missing_cols
    return


@app.cell
def _(df_tudd_filt):
    df_tudd_filt["Sex"].unique()
    df_tudd_filt["Sex"] = (df_tudd_filt["Sex"] == "F").astype(int)
    return


@app.cell
def _(df_tudd_filt):
    df_tudd_filt.dtypes
    return


@app.cell
def _(df_tudd_filter):
    df_tudd_filter.isna()
    return


@app.cell
def _(df_mimic):
    df_mimic
    return


@app.cell
def _(config, np):
    from src.utils.dataset_utils import _convert_units, remove_impossible_values, _get_cols_from_json, _get_feature_cols, remove_unused_columns, _filter_reasonable_los, _filter_childs, _clip_max_age
    from pathlib import Path

    def preprocess_except_missingness(
        df,
        df_origin,
        readmission: bool,
        data_limit_config_path: Path = config.dir_configs / "data_limits.json",
        data_cols_config_path: Path = config.dir_configs / "data_cols.json",
    ):
        df.replace([np.inf, -np.inf], np.nan, inplace=True)

        df = _convert_units(df, df_origin)
        df, rm_count = remove_impossible_values(df, data_limit_config_path)

        all_cols = _get_cols_from_json(data_cols_config_path, readmission)
        feature_cols = _get_feature_cols(all_cols, readmission)

        df = remove_unused_columns(df, all_cols)

        df = _filter_reasonable_los(df, 24, 24 * 100)

        df = _filter_childs(df, min_age=18)

        df = _clip_max_age(df, max_age=91)

        if readmission:
            # drop dead patients -> cannot readmit
            df = df.loc[df["mortality"] == 0].copy()
            df = df.drop(columns=["mortality"])

        return df

    return (preprocess_except_missingness,)


@app.cell
def _():
    import seaborn as sns
    import numpy as np
    import matplotlib.pyplot as plt
    from src.plotting.defaults import PALETTE 
    from matplotlib.ticker import MaxNLocator

    return MaxNLocator, PALETTE, np, plt, sns


@app.cell
def _(
    MaxNLocator,
    PALETTE,
    df_mimic,
    np,
    plt,
    preprocess_except_missingness,
    sns,
):
    df_mimic_plot_preped = preprocess_except_missingness(df_mimic, "mimic", False)
    missing_per_row = df_mimic_plot_preped.isna().sum(axis=1)

    ax = sns.histplot(
        missing_per_row, 
        bins=np.arange(missing_per_row.max() + 2)-0.5,
        color=PALETTE["red"],
    )
    ax.set(xlabel="Number of missing features per patient",ylabel="Number of patients")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    plt.tight_layout()
    plt.axvline(x=15.5, color='red', linestyle=':', linewidth=2)
    plt.savefig("./plots/custom/feature_missingness_mimic.pdf")
    plt.show()
    return


@app.cell
def _(
    MaxNLocator,
    PALETTE,
    df_tudd,
    np,
    plt,
    preprocess_except_missingness,
    sns,
):
    df_tudd_plot_preped = preprocess_except_missingness(df_tudd, "tudd", False)
    missing_per_row_tudd = df_tudd_plot_preped.isna().sum(axis=1)

    ax2 = sns.histplot(
        missing_per_row_tudd,
        bins=np.arange(missing_per_row_tudd.max() + 2) - 0.5,
        color=PALETTE["blue"]
    )
    ax2.set(xlabel="Number of missing features per patient",ylabel="Number of patients")
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    plt.tight_layout()
    plt.axvline(x=15.5, color='red', linestyle=':', linewidth=2)
    plt.savefig("./plots/custom/feature_missingness_tudd.pdf")
    plt.show()
    return


@app.cell
def _(
    MaxNLocator,
    PALETTE,
    df_mimic_read,
    np,
    plt,
    preprocess_except_missingness,
    sns,
):
    df_mimic_plot_preped_read = preprocess_except_missingness(df_mimic_read, "mimic", True)
    missing_per_row_read = df_mimic_plot_preped_read.isna().sum(axis=1)

    ax_r = sns.histplot(
        missing_per_row_read, 
        bins=np.arange(missing_per_row_read.max() + 2) - 0.5,
        color=PALETTE["red"]

    )
    ax_r.set(xlabel="Number of missing features per patient",ylabel="Number of patients")
    ax_r.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    plt.tight_layout()
    plt.axvline(x=15.5, color='red', linestyle=':', linewidth=2)
    plt.savefig("./plots/custom/feature_missingness_read_mimic.pdf")
    plt.show()
    return


@app.cell
def _(
    MaxNLocator,
    PALETTE,
    df_tudd_read,
    np,
    plt,
    preprocess_except_missingness,
    sns,
):
    df_tudd_plot_preped_read = preprocess_except_missingness(df_tudd_read, "tudd", True)

    missing_per_row_read_tudd = df_tudd_plot_preped_read.isna().sum(axis=1)

    ax2_r = sns.histplot(
        missing_per_row_read_tudd,
        bins=np.arange(missing_per_row_read_tudd.max() + 2) - 0.5,
        color=PALETTE["blue"])

    ax2_r.set(xlabel="Number of missing features per patient",ylabel="Number of patients")
    ax2_r.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    plt.tight_layout()
    plt.axvline(x=15.5, color='red', linestyle=':', linewidth=2)
    plt.savefig("./plots/custom/feature_missingness_read_tudd.pdf")
    plt.show()
    return


if __name__ == "__main__":
    app.run()
