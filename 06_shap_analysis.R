# ============================================
# STEP 39: SET PROJECT DIRECTORY & CHECK FILES
# ============================================

project_dir <- "C:/Users/sreen/OneDrive/Documents/ADHD_Explainable_ML"
if (dir.exists(project_dir)) {
  setwd(project_dir)
}

cat("Current working directory:\n")
print(getwd())

cat("\nFiles in current directory:\n")
print(list.files())


# ============================================
# STEP 40: SAVE MODEL OBJECTS (IF IN MEMORY)
# ============================================

model_objects <- c(
  "xgb_model", "x_train", "x_test", "y_train", "y_test",
  "xgb_probability_matrix", "xgb_predictions", "importance_table"
)

if (all(vapply(model_objects, exists, logical(1)))) {
  save(
    list = model_objects,
    file = "adhd_model_objects.RData"
  )
  cat("\nSaved adhd_model_objects.RData successfully.\n")
} else if (!file.exists("adhd_model_objects.RData")) {
  stop(
    "adhd_model_objects.RData not found and model objects are not in memory. ",
    "Run 05_xgboost_model.R first."
  )
}


# ============================================
# STEP 41: LOAD AND VERIFY MODEL OBJECTS
# ============================================

load("adhd_model_objects.RData")

stopifnot(exists("xgb_model"))
stopifnot(exists("x_train"))
stopifnot(exists("x_test"))

cat("\nModel objects loaded successfully.\n")
cat("Training features:", ncol(x_train), "\n")
cat("Testing samples:", nrow(x_test), "\n")


# ============================================
# STEP 42: INSTALL & LOAD SHAP PACKAGE
# ============================================

if (!requireNamespace("SHAPforxgboost", quietly = TRUE)) {
  install.packages(
    "SHAPforxgboost",
    repos = "https://cloud.r-project.org"
  )
}

library(xgboost)
library(SHAPforxgboost)

cat("XGBoost version:", as.character(packageVersion("xgboost")), "\n")
cat("SHAPforxgboost version:", as.character(packageVersion("SHAPforxgboost")), "\n")


# ============================================
# STEP 43: CALCULATE SHAP VALUES FOR CLASS 3
# ============================================

# Select test samples for SHAP explanation
shap_sample_size <- min(200, nrow(x_test))

set.seed(123)
shap_sample_index <- sample(
  seq_len(nrow(x_test)),
  size = shap_sample_size
)

shap_x <- x_test[shap_sample_index, , drop = FALSE]

# Create a binary target for Class 3 vs. all other classes (0, 1, 2)
y_train_class3 <- as.integer(y_train == 3)

dtrain_class3 <- xgb.DMatrix(
  data = x_train,
  label = y_train_class3
)

# Train an auxiliary binary XGBoost model for SHAP explanation
set.seed(123)
xgb_class3_model <- xgb.train(
  params = list(
    objective = "binary:logistic",
    eval_metric = "logloss",
    max_depth = 4,
    eta = 0.1,
    subsample = 0.8,
    colsample_bytree = 0.8
  ),
  data = dtrain_class3,
  nrounds = 100,
  verbose = 0
)

# Calculate SHAP values using the auxiliary binary model
shap_values <- predict(
  xgb_class3_model,
  newdata = shap_x,
  predcontrib = TRUE
)

cat("\nSHAP calculation completed.\n")
cat("Number of samples:", nrow(shap_x), "\n")
cat("Number of features:", ncol(shap_x), "\n")
cat("SHAP output dimensions:", paste(dim(shap_values), collapse = " x "), "\n")

# Verify output has 1 column per feature plus 1 baseline bias column
stopifnot(ncol(shap_values) == ncol(shap_x) + 1)


# ============================================
# STEP 44: PREPARE SHAP SUMMARY DATA
# ============================================

shap_matrix <- as.matrix(shap_values)

# Extract feature contributions (exclude baseline column)
shap_contributions <- shap_matrix[, -ncol(shap_matrix), drop = FALSE]
colnames(shap_contributions) <- colnames(shap_x)

# Calculate mean absolute SHAP value per feature
mean_abs_shap <- sort(
  colMeans(abs(shap_contributions)),
  decreasing = TRUE
)

shap_importance <- data.frame(
  Feature = names(mean_abs_shap),
  Mean_Absolute_SHAP = round(as.numeric(mean_abs_shap), 4),
  row.names = NULL
)

cat("\nTOP 15 SHAP FEATURES — CLASS 3 VS OTHERS\n")
print(head(shap_importance, 15))

write.csv(
  shap_importance,
  "shap_class3_importance.csv",
  row.names = FALSE
)


# ============================================
# STEP 45: PREPARE SHAP DATA FOR VISUALIZATION
# ============================================

storage.mode(shap_contributions) <- "double"
shap_contrib_df <- as.data.frame(shap_contributions)
colnames(shap_contrib_df) <- colnames(shap_x)

shap_feature_df <- as.data.frame(shap_x)

stopifnot(identical(colnames(shap_contrib_df), colnames(shap_feature_df)))

shap_long <- SHAPforxgboost::shap.prep(
  shap_contrib = shap_contrib_df,
  X_train = shap_feature_df
)

cat("\nSHAP long-format data prepared.\n")
print(head(shap_long))


# ============================================
# STEP 46: GENERATE & SAVE SHAP SUMMARY PLOT
# ============================================

# Display in RStudio Plots pane
SHAPforxgboost::shap.plot.summary(
  shap_long,
  scientific = FALSE
)

# Save high-resolution PNG
png(
  filename = "shap_class3_summary.png",
  width = 1350,
  height = 900,
  res = 150
)
print(
  SHAPforxgboost::shap.plot.summary(
    shap_long,
    scientific = FALSE
  )
)
dev.off()

cat("\nSHAP summary plot saved successfully: shap_class3_summary.png\n")


# ============================================
# STEP 47: SAVE SHAP ANALYSIS SUMMARY
# ============================================

top_shap_features <- head(shap_importance, 10)

write.csv(
  top_shap_features,
  "shap_top10_summary.csv",
  row.names = FALSE
)

summary_lines <- c(
  "SHAP ANALYSIS SUMMARY",
  "=====================",
  "",
  "Model: Auxiliary Binary XGBoost",
  "Target: Class 3 (Combined) versus Classes 0, 1, and 2",
  paste("Samples explained:", nrow(shap_x)),
  paste("Features:", ncol(shap_x)),
  "",
  "Top features by mean absolute SHAP value:",
  capture.output(print(top_shap_features, row.names = FALSE)),
  "",
  "Interpretation limitation:",
  "SHAP values explain this auxiliary binary model's predictions.",
  "They do not establish causality or clinical validity."
)

writeLines(summary_lines, "shap_analysis_notes.txt")

cat("Saved shap_top10_summary.csv\n")
cat("Saved shap_analysis_notes.txt\n")