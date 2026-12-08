# College Student Dropout Prediction

**Team BoyettEtzler** · Matthew Boyett and Memphis Etzler

Can information available at enrollment help academic advisers identify students who may need support? We predict whether a student will be recorded as **Dropout**, **Enrolled**, or **Graduate** at the end of the normal program duration. On 885 held-out students, logistic regression identified **153 of 284 students who later dropped out**, flagged 272 students for outreach, and achieved a **Dropout F2 of 0.543**. [Modeling notebook](notebooks/03_modeling.ipynb)

## Dataset

*Predict Students’ Dropout and Academic Success* contains 4,424 undergraduate records from the Polytechnic Institute of Portalegre in Portugal. Each row includes 36 original predictors and one outcome. The outcomes are 1,421 Dropout, 794 Enrolled, and 2,209 Graduate. Some numeric-looking fields encode categories, including explicit unknown values. The semicolon-delimited CSV is tracked in this repository. [UCI source](https://doi.org/10.24432/C5MC89) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/) · [Project CSV](data/raw/data.csv) · [Feature inventory](docs/feature_inventory_BoyettEtzler.xlsx)

## Approach

We used 18 enrollment inputs, including admission grade, prior qualifications, age, and attendance schedule. We excluded semester performance and fields whose availability at enrollment could not be verified. The pipeline derived three features, imputed missing inputs, encoded categories, and robust-scaled numeric values. We used a stratified 80/20 split with seed 42 and fit preprocessing inside each of five stratified training folds. [Preprocessing code](src/preprocessing.py)

We compared logistic regression, an RBF support vector machine, a decision tree, and a random forest using Dropout F2, which gives recall more weight than precision. Logistic regression with `C=1` led the trained models with a mean cross-validation F2 of 0.548. Tuned random forest scored 0.538. The flag-everyone baseline scored 0.703 while assigning outreach to every student.

## Held-out results

| Metric | Result |
| --- | ---: |
| Dropout precision | 56.2% |
| Dropout recall | 53.9% |
| Dropout F2 | 0.543 |
| Macro-F1 | 0.467 |
| Accuracy | 58.6% |
| Macro one-vs-rest ROC-AUC | 0.699 |
| Students flagged | 272 / 885 (30.7%) |

![Two holdout figures showing outreach outcomes and the three-class confusion matrix](reports/figures/holdout-results.svg)

**Figures 1 and 2.** Outreach outcomes and the confusion matrix for the same 885 holdout students. Of the 131 missed dropouts, 112 were predicted Graduate and 19 were predicted Enrolled. The model identified 16 of the 159 students whose actual outcome was Enrolled. [Final notebook output](notebooks/03_modeling.ipynb)

## Reproduce the headline result

Use **Python 3.14**. The original notebook records 3.14.2. Start in a terminal with Git and Python available. The data and preprocessing module are included, and model training requires no download beyond the listed Python dependencies.

```bash
git clone https://github.com/MemphisEtz/college-student-dropout-BoyettEtzler.git
cd college-student-dropout-BoyettEtzler
python --version
python -m venv .venv
```

Activate the environment using `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. On Windows, `py -3.14 -m venv .venv` also works if the Python launcher is available.

```bash
python -m pip install -r requirements.txt
python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=600 --output=main_notebook.executed.ipynb main_notebook.ipynb
```

Open `main_notebook.executed.ipynb` and inspect its final cell. It should show **Dropout F2 0.543**, **272 alerts**, and **131 missed dropouts**. The Dropout row in the confusion matrix should read **153, 19, 112**. The notebook runs the three milestone notebooks in order, then evaluates the configuration used in the final report on the holdout and writes `models/dropout_enrollment.joblib`. To run interactively, start `python -m jupyterlab`, select the Python kernel from the activated environment, and run all cells in [main_notebook.ipynb](main_notebook.ipynb).

## Repository map and extras

| Path | Contents |
| --- | --- |
| [data/raw/data.csv](data/raw/data.csv) | Source dataset |
| [main_notebook.ipynb](main_notebook.ipynb) | Run the complete analysis in order |
| [data/processed/cleaned.csv](data/processed/cleaned.csv) | Enrollment inputs and target with normalized column names. Imputation, encoding, and scaling are fitted during training. |
| [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) | Outcome distribution, feature review, and exploratory analysis |
| [notebooks/02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb) | Feature engineering and leakage checks |
| [notebooks/03_modeling.ipynb](notebooks/03_modeling.ipynb) | Model selection, holdout evaluation, and error analysis |
| [src/preprocessing.py](src/preprocessing.py) | Shared preprocessing pipeline |
| [models/dropout_enrollment.joblib](models/dropout_enrollment.joblib) | Fitted pipeline |
| [reports/report_BoyettEtzler.pdf](reports/report_BoyettEtzler.pdf) | Final report |
| [reports/figures/](reports/figures/) | Holdout figures |
| [slides/presentation.pdf](slides/presentation.pdf) | Final presentation |
| [docs/](docs/) | [Project proposal](docs/Proposal_BoyettEtzler.pdf), [team contract](docs/BoyettEtzler_Contract.pdf), and [feature inventory](docs/feature_inventory_BoyettEtzler.xlsx) |

## Ethics and risks

An alert could prompt a supportive conversation. Students should retain access to support regardless of their prediction, and alerts should have no role in admissions, aid, or discipline. False alerts use adviser time and may stigmatize students. Missed alerts can leave students without an invitation to seek help. In training-fold validation, recall was 52.3% for daytime students and 64.5% for evening students. Those differences warrant investigation before use. The records come from one institution, and exploratory analysis examined the full dataset before the holdout was reserved. Evaluate performance on a new cohort before considering deployment, and restrict access to any individual predictions.

## Team contributions

- **Matthew Boyett** was assigned the lead on problem framing, proposal writing, exploratory visualizations, initial modeling, and drafting the final report.
- **Memphis Etzler** contributed dataset verification, feature inventory, and the preprocessing notebook and module. The team contract also assigned Etzler the lead on model comparisons, final figures, and repository organization.
- **Both** were responsible for reviewing milestone work and the final submission. [Team contract](docs/BoyettEtzler_Contract.pdf)

## Works cited

Realinho, Valentim, et al. *Predict Students’ Dropout and Academic Success*. UCI Machine Learning Repository, 2021. [Dataset DOI](https://doi.org/10.24432/C5MC89) · [Data descriptor](https://doi.org/10.3390/data7110146)