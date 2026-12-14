# ADHD Classification and Risk Factor Analysis
## External review handoff notes

### Project status

The supplied archive contains a 6,500-row, 32-column CSV; scripts for preprocessing, exploratory analysis, multinomial logistic regression, multiclass XGBoost, and SHAP; saved model evaluation objects; and an initial Shiny app. The original scripts were left unchanged. The review additions are `07_external_review_evaluation.R`, `app_review.R`, and the `review_results/` folder.

### Rechecked multiclass XGBoost result

The saved 1,300-row test labels, predictions, and probability matrix were independently loaded and checked. The reported result reproduces:

- Accuracy: **63.31%**
- Macro-F1: **46.66%**
- Class 2 (Hyperactive-Impulsive): **0 of 210** test cases predicted; recall and F1 are 0 under the zero-score convention used for macro-F1.
- Class 3 (Combined): 541 of 560 correctly predicted; recall 96.61%.

The confusion matrix and per-class precision, recall, F1, support, and predicted counts are in `review_results/`.

### What the Class 2 result means

This is not explained by a prediction-probability reshaping bug: the saved four-class probabilities have rows summing to one, and the saved class predictions agree with the maximum-probability calculation. Class 2 cases mostly receive a high probability for Class 3 and are assigned to that class.

The project's preprocessing code deliberately excludes the 18 questionnaire items and their derived Hyperactivity and Inattention scores from predictors to reduce direct target leakage. In the CSV, those questionnaire scores show the expected subtype pattern: Class 2 has high Hyperactivity and low Inattention scores; Class 3 has both high. The selected non-questionnaire predictors are much less able to separate those two subtypes. For example, `Difficulty_Organizing_Tasks` averages 1.00 in both classes, and `Learning_Difficulties` averages about 0.77 in both. This supports a feature-information limitation as a plausible explanation; it does not prove how labels were created.

Do not add questionnaire items back into the same model and present the result as an independent diagnostic model. If those items define or strongly determine the target, that would create target leakage. Class weighting or resampling can be explored later using training data only, but cannot guarantee useful Class 2 recognition when the available predictors contain little subtype information. Any model selection must use a validation split inside the training data; keep the held-out test set for one final report.

### Data provenance and validity

The dataset source is the Kaggle page [ADHD dataset 4 classes u2](https://www.kaggle.com/datasets/a7md19/adhd-dataset-4-classes-u2), supplied by the project owner. The supplied CSV includes columns named Q1_1–Q1_9 and Q2_1–Q2_9, but the Kaggle page does not provide the questionnaire instrument or explain how the four diagnosis labels were assigned. No collection protocol, codebook, diagnostic reference standard, or original upstream source was found in the supplied archive. Score patterns in the CSV are observations only; they do not prove that these questions generated the labels or that the records are clinical. In the review, identify Kaggle as the download source and state that instrument and label provenance are undocumented. Describe this as analysis of the supplied dataset's coded classes, not clinical diagnosis prediction. Do not claim clinical validity.

A switch to ADHD-200 is possible if the current dataset's provenance cannot be established. That dataset has documented research provenance, but the project would need a new design and reanalysis: its established phenotype codes are typically developing, ADHD-Combined, ADHD-Hyperactive/Impulsive, and ADHD-Inattentive in the phenotype key; however, local availability, eligible labeled participants, and allowed use must be checked before committing. It is not a drop-in replacement for the current 6,500-row table, and it includes multi-site neuroimaging and phenotype data with study-specific limitations. [Official ADHD-200 overview](https://cmn.nimh.nih.gov/dsst/datasets/adhd200/) · [Phenotypic key](https://fcon_1000.projects.nitrc.org/indi/adhd200/general/ADHD-200_PhenotypicKey.pdf).

### SHAP interpretation

The SHAP artifacts explain a **separate binary XGBoost model**, trained to distinguish Class 3 from Classes 0, 1, and 2, using 200 sampled test records. They do not explain the multiclass XGBoost model. Mean absolute SHAP importance is a model-behavior summary, not a causal risk-factor estimate. The supplied top feature is `Difficulty_Organizing_Tasks`; this should not be described as a clinical risk factor without suitable study design and validation.

### Reproducibility and dashboard

Run the independent evaluation from the project directory with `Rscript 07_external_review_evaluation.R`. It writes four CSVs to `review_results/`. The dashboard copy uses these fixed artifacts and does not refit a model. After installing the R package `shiny`, run `shiny::runApp("app_review.R")` from the project folder.

The current environment did not have `shiny`, `bslib`, `caret`, or `xgboost` installed, so the dashboard could not be launched here and model refitting was not possible. The saved evaluation arrays were recoverable. The serialized XGBoost booster itself could not be restored by this environment's R setup (XGBoost ALTREP pointer compatibility warning); therefore the saved booster needs to be re-saved in a compatible R/XGBoost installation if model refitting or independent predictions are required. The baseline predictions are also not included in the saved model object file, so no baseline comparison is re-stated here.

### Suggested final review order

1. Confirm and cite the CSV source and diagnosis-label provenance; if unavailable, state that uncertainty prominently or plan a new ADHD-200 analysis.
2. Present the corrected class-wise XGBoost results and confusion matrix; explicitly report zero Class 2 predictions.
3. Explain the omitted symptom items and the resulting subtype-information limitation; do not call rebalancing a fix until it improves Class 2 recall on validation data without undermining other classes.
4. Present SHAP only as a separate binary-model explanation, with the 200-record sample and non-causal limitation.
5. Launch the review dashboard locally after installing `shiny`; check the displayed metrics against the CSVs before presenting.
6. Keep all conclusions descriptive and avoid clinical claims.

