# Distributional unit-cost benchmarks for solar EPC projects

Benchmarks the installed cost per watt of commercial and community solar projects as a predictive distribution,
for pre-award bid-price screening and overbid triage. The proposed method (TD-HCB) combines time-decayed hierarchical
estimates by contractor and project group with a conformal calibration of its intervals. It is compared with a practice
benchmark and seven econometric and machine-learning rivals on a chronological split by installation date, with three
sealed test parts and a seven-year rolling expanding-window evaluation.

## Scope of this repository

This repository holds the code of the method, the comparison methods and the evaluation, with the protocol and
settings files that the scripts read. It does not hold the input data, run outputs, figures or tables.

## Repository layout

| Path | Contents |
|---|---|
| `code/01_download_and_screen.py` | Download and screening of the NY-Sun non-residential dataset |
| `code/02_prepare_and_seal_splits.py` | Development and test parts by installation date, with a hash record of the test parts |
| `code/03_pipeline_lib.py`, `tdhcb_prob_lib.py`, `tdhcb_v4_lib.py` | Features, rivals and the proposed method |
| `code/04_dev_tune_and_validate.py` | Tuning and validation on development data |
| `colab_job_test/`, `colab_job_look2/`, `colab_job_look3/` | Scoring on the three sealed test parts |
| `colab_job_rolling_cv/` | Seven-year rolling expanding-window evaluation |
| `colab_job_r1_parity/` | Rival-parity and mixed-effects audit |

## Environment

The data preparation scripts in `code/` were run with Python 3.13 on Windows 11; the evaluation jobs ran on Google
Colab CPU runtimes. Install the packages with `python -m pip install -r requirements.txt`. The package versions of the
Colab runtimes were not recorded; `requirements.txt` gives the minimum versions the jobs installed.

## Input data

The input data are not redistributed here.

- NYSERDA NY-Sun non-residential solar projects (data.ny.gov dataset 3x8r-34rs), downloaded through the Socrata API by `code/01_download_and_screen.py`.

## Running the code

```
python code/01_download_and_screen.py
python code/02_prepare_and_seal_splits.py
python code/04_dev_tune_and_validate.py
cd colab_job_rolling_cv
python run.py
```

Each job folder holds copies of the library files, the tuned settings (`tuned_hyperparams.json`) and the study plan,
and reads the parquet files written by `02_prepare_and_seal_splits.py` (`dev.parquet`, `test_part1.parquet` to
`test_part3.parquet`, `pipeline_active.parquet`) from its own folder. The test parts were scored one at a time, in the
order of the job names. `02_prepare_and_seal_splits.py` records the hashes of the test parts with a separate script
(`seal_parts.py`, set by the environment variable `SEAL_SCRIPT`) that is not part of this repository. The paired comparisons of the methods (Wilcoxon signed-rank or Diebold-Mariano tests with Holm adjustment) were
computed from the score files these scripts write, with a separate statistics script (`win_table.py`) that is not
part of this repository. The scripts that call it do so with `check=False`, so the runs finish without it.
