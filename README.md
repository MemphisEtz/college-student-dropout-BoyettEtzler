# College Student Dropout Prediction

**Boyett and Etzler · Semester machine learning project**

Can enrollment records help an academic adviser identify students who may need support? We trained a three-class model to predict whether a student would be recorded as **Dropout**, **Enrolled**, or **Graduate** at the end of the normal program duration. On 885 held-out students, the final logistic regression flagged 272 for outreach. It identified **153 of 284 students who later dropped out** and missed 131. [Executed modeling notebook](notebooks/03_modeling.ipynb)

## Data and prediction timing

The dataset contains 4,424 undergraduate records from the Polytechnic Institute of Portalegre in Portugal. Each row represents one student, with 36 original predictors and one outcome. There are 1,421 Dropout, 794 Enrolled, and 2,209 Graduate records. Some numeric-looking fields represent categories, including explicit codes for unknown qualifications or occupations. [Project CSV](data/raw/data.csv) · [Feature inventory](docs/feature_inventory_BoyettEtzler.xlsx)

We used 18 enrollment inputs, including admission grade, previous qualification, course, age, and attendance schedule. We excluded all first- and second-semester performance fields because an adviser would see those results only later. We also excluded financial-status and macroeconomic fields whose availability at enrollment we could not verify. The pipeline derived three additional features from the eligible inputs, one-hot encoded categories, and scaled numeric values. [Preprocessing code](src/preprocessing.py)

## Model selection

We reserved a stratified 20% test set and used five-fold stratified cross-validation on the remaining 3,539 students. Preprocessing was fitted inside each training fold. We compared logistic regression, an RBF support vector machine, a decision tree, and a random forest. We ranked the models by **Dropout F2**, which gives recall more weight than precision because a missed dropout represents a missed opportunity for outreach.

| Training comparison | Mean Dropout F2 ± fold SD | Students flagged, on average |
| --- | ---: | ---: |
| Always predict Graduate | 0.000 ± 0.000 | 0.0% |
| Flag everyone | 0.703 ± 0.001 | 100.0% |
| Tuned random forest | 0.538 ± 0.028 | 30.3% |
| Tuned logistic regression | 0.548 ± 0.026 | 30.1% |

Logistic regression with `C=1` had the highest F2 among the trained models. Flagging everyone scored higher on F2, illustrating why adviser workload matters alongside recall. In a separate class-weighting experiment, balanced logistic regression raised Enrolled recall from 15.4% to 44.6%, while Dropout recall stayed near 54% and Dropout precision fell from 57.8% to 55.3%.

## Final test results

| Metric | Result |
| --- | ---: |
| Dropout precision | 56.2% |
| Dropout recall | 53.9% |
| Dropout F2 | 0.543 |
| Macro-F1 across all three outcomes | 0.467 |
| Accuracy | 58.6% |
| Macro one-vs-rest ROC-AUC | 0.699 |

**Where the model struggled.** Of the 131 missed dropouts, 112 were predicted Graduate and 19 Enrolled. The model also identified only 16 of 159 students whose actual outcome was Enrolled. In training-fold validation, missed dropouts had a median age of 20, compared with 27 for detected dropouts. Dropout recall was 52.3% for daytime students and 64.5% for evening students. Those patterns describe prediction errors and cannot establish why an individual left.

These results support a limited use case: an alert could prompt a supportive conversation, while students who receive no alert should still have access to help. The data come from one institution, and the initial exploratory analysis examined the full dataset before the holdout was reserved. A new cohort would give a stronger estimate of performance in practice.

## Reproduce the analysis

From the repository root, install the dependencies in a Python environment and start JupyterLab. The semicolon-delimited CSV is included in the repository. The saved model was created with scikit-learn 1.9.1.

```bash
python -m pip install -r requirements.txt "scikit-learn==1.9.1"
python -m jupyterlab
```

| Notebook | What to look for |
| --- | --- |
| [01 · Exploratory analysis](notebooks/01_eda.ipynb) | Outcome frequencies, coded unknowns, correlations, and the choice of Dropout F2 |
| [02 · Preprocessing](notebooks/02_preprocessing.ipynb) | Enrollment feature list, engineered features, and checks for leakage |
| [03 · Modeling and evaluation](notebooks/03_modeling.ipynb) | Baselines, model comparison, tuning, individual errors, subgroup results, and final evaluation |

To reproduce the final model, run the modeling notebook from top to bottom. It imports the shared preprocessing module and saves the fitted pipeline. To inspect the existing [saved pipeline](models/dropout_enrollment.joblib) without retraining, run this Python code from the repository root:

```python
import joblib

model = joblib.load("models/dropout_enrollment.joblib")
print(model)
```

## Project documents and attribution

- [Project proposal](docs/Proposal_BoyettEtzler.pdf) and [team contract](docs/BoyettEtzler_Contract.pdf). The verified Dropout count is 1,421, correcting the proposal's count of 1,412.
- Realinho, V., Vieira Martins, M., Machado, J., and Baptista, L. (2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository. [Dataset](https://doi.org/10.24432/C5MC89) · [Data descriptor](https://doi.org/10.3390/data7110146) · [Dataset license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
