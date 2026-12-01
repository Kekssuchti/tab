# tab

## What is it

Training pipeline for selected Tabular foundation models utilizing data from MIMIC-IV and a custom dataset from EUH.



## How to setup

This was all tested on a linux system with an AMD GPU.
Nvidia GPU need different setup, probably just a change in dependencies.

#### Prerequisits

Install [uv](https://docs.astral.sh/uv/)

Install python 3.12.13

``` bash
uv python install 3.12.13
```

#### Step by step setup

1. Add TabFM repo

``` bash
cd external && git clone git@github.com:google-research/tabfm.git && cd ..
```

2. Sync Dependencies

``` bash
uv sync
```

The repo is ready to use!


To run the same experiments you need to add the extracted (not preprocessed) data of both datasets in './data/extracted/...'.
The resulting structure should look like this:

```text
data/
└── extracted/
    ├── mimic4_mean_100_full.csv
    ├── mimic4_readmission.csv
    ├── tudd_mean_100_full.csv
    └── tudd_readmission.csv
```

## First Pipeline Runs

After the dependencies are installed and the 4 datafiles are present the setup is complete.

Configs in the './configs' directory are the basis for all the experiments.
There are 2 types we use:
1. pipeline configs
  They define which models and settings are used.
  Think of them as a singular experimental setting you can test.

2. Suites
  To test many configurations with only small changes suites are used and have capabilities to adjust one or multiple values from their underlying pipeline config.
  This enables them to sweep large experiment setting grids and enables long running tasks without supervision

You can start pipeline configs and suite configs via the cli:

``` bash
# this runs the pipeline config named "baseline"
uv run python -m src.run_pipeline -c baseline


# this runs the suite named "sample_size"
# the underlying pipeline config is referenced by name within the suite yaml
uv run python -m src.run_pipeline --suite -c sample_size
```

### New Experiments
To see what all configurable parameters are you can look into the schemas. [pipeline_schemas.py](./src/schemas/pipeline_schemas.py) is probably the best starting point.
For more model tuning related changed examine: [training_schemas.py](./src/schemas/training_schemas.py) more closely. And related to that, the model hyperparameter grids are defined in [model_registry.py](./src/utils/model_registry.py). For tabular foundation models we use a trick to "tune" them on a grid with only 1 entry (their default setting) which effectively means they are not tuned at all.


From there on you can freely adjust the configs and run them.
During execution of experiments you can look into the log files to see if everything runs according to your expectation.
All runs are automatically logged to './logs/active.log'. And are copied to a more durable './logs/app.log' (up to 10 numbered files). Additionally the active.log is stored in mlflow as an artifact after the run.


### Result Tracking
Results are tracked in [mlflow](https://mlflow.org/). You can start the server with:

``` bash
uv run mlflow server
```

After that you can review results on [localhost:5000/](localhost:5000/).

Importantly, results for individual models are logged as soon as model training / testing is done. This means when the last of 3 models in the experiment crashes something the results from the first 2 models are saved regardless.

Its highly advisable to sort experiments via the mlflow experiment names as this is the basis for many plotting functions.


### Plotting
Plotting is very repeatable but not super intuative.

Most importantly you can always replot with:

```bash
# recreate all figures
./src/plotting/recreate_all_figs.sh

# when accumulating a LOT of experiments the /tmp dir can be filled
# to prevent this use a temporary dir in this repo to store downloaded artifacts (from mlflow)
TMPDIR="$PWD/.cache/figure-tmp" ./src/plotting/recreate_all_figs.sh

# recreate only sample_size figures
TMPDIR="$PWD/.cache/figure-tmp" ./src/plotting/recreate_all_figs.sh sample_size


# recreate all tables
./src/plotting/recreate_all_tables.sh
```
