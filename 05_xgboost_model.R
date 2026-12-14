# ============================================
# STEP 25A: INSTALL & VERIFY PREREQUISITES
# ============================================

# Install once manually only if needed:
# install.packages("xgboost", repos = "https://cloud.r-project.org")
if (!requireNamespace("xgboost", quietly = TRUE)) {
  stop("Package xgboost is required. Install it once, then rerun this script.")
}

required_objects <- c("train_data", "test_data", "adhd_model_data", "baseline_predictions")
missing_objects <- required_objects[!vapply(required_objects, exists, logical(1))]
if (length(missing_objects) > 0) {
  stop(
    "Missing prerequisite objects: ",
    paste(missing_objects, collapse = ", "),
    ". Run data preparation and baseline scripts first."
  )
}

# ============================================
# STEP 25B: LOAD AND VERIFY XGBOOST
# ============================================

library(xgboost)
packageVersion("xgboost")

# ============================================
# STEP 26: PREPARE DATA FOR XGBOOST
# ============================================

# Convert predictors into a numeric model matrix (excluding intercept)
x_train <- model.matrix(
  Diagnosis_Class ~ .,
  data = train_data
)[, -1, drop = FALSE]

x_test <- model.matrix(
  Diagnosis_Class ~ .,
  data = test_data
)[, -1, drop = FALSE]

# Convert target classes to zero-indexed numeric labels: 0, 1, 2, 3
y_train <- as.integer(as.character(train_data$Diagnosis_Class))
y_test <- as.integer(as.character(test_data$Diagnosis_Class))

# Check dimensions and target labels
dim(x_train)
dim(x_test)
table(y_train)
table(y_test)

# Confirm that train and test feature columns match identically
stopifnot(identical(colnames(x_train), colnames(x_test)))

# ============================================
# STEP 27: TRAIN MULTICLASS XGBOOST MODEL
# ============================================

set.seed(123)

dtrain <- xgb.DMatrix(data = x_train, label = y_train)
dtest <- xgb.DMatrix(data = x_test, label = y_test)

# Hyperparameters selected via 5-fold CV on the training partition
xgb_params <- list(
  objective = "multi:softprob",
  num_class = 4,
  eval_metric = "mlogloss",
  max_depth = 3,
  eta = 0.1,
  subsample = 0.8,
  colsample_bytree = 0.8
)

xgb_model <- xgb.train(
  params = xgb_params,
  data = dtrain,
  nrounds = 45,
  verbose = 1
)

print(xgb_model)

# ============================================
# STEP 28: XGBOOST PREDICTIONS & PROBABILITIES
# ============================================

xgb_probabilities <- predict(xgb_model, newdata = dtest)

# Handle both matrix (newer xgboost) and vector (older xgboost) outputs safely
if (!is.null(dim(xgb_probabilities))) {
  xgb_probability_matrix <- as.matrix(xgb_probabilities)
} else {
  xgb_probability_matrix <- matrix(
    xgb_probabilities,
    ncol = 4,
    byrow = TRUE
  )
}

# Verify probability matrix dimensions and row sums
dim(xgb_probability_matrix)
round(xgb_probability_matrix[1:5, ], 4)
round(rowSums(xgb_probability_matrix[1:10, ]), 4)

# Assign class labels based on highest posterior probability
xgb_predictions <- factor(
  max.col(xgb_probability_matrix) - 1,
  levels = 0:3
)

# Display 4x4 confusion matrix
xgb_confusion_matrix <- table(
  Actual = factor(y_test, levels = 0:3),
  Predicted = xgb_predictions
)

cat("\nXGBOOST CONFUSION MATRIX (TEST SET)\n")
print(xgb_confusion_matrix)

# ============================================
# STEP 29: EVALUATE & COMPARE MODELS
# ============================================

evaluate_model <- function(actual, predicted, model_name) {
  classes <- c("0", "1", "2", "3")
  
  cm <- table(
    Actual = factor(actual, levels = classes),
    Predicted = factor(predicted, levels = classes)
  )
  
  tp <- diag(cm)
  precision <- ifelse(colSums(cm) > 0, tp / colSums(cm), 0)
  recall <- ifelse(rowSums(cm) > 0, tp / rowSums(cm), 0)
  f1 <- ifelse(
    precision + recall == 0,
    0,
    2 * precision * recall / (precision + recall)
  )
  
  cat("\nModel:", model_name, "\n")
  cat("Accuracy:", round(sum(tp) / sum(cm), 4), "\n")
  cat("Macro-F1:", round(mean(f1), 4), "\n")
  
  class_results <- data.frame(
    Class = classes,
    Support = as.integer(rowSums(cm)),
    Predicted = as.integer(colSums(cm)),
    Precision = round(precision, 4),
    Recall = round(recall, 4),
    F1_Score = round(f1, 4)
  )
  
  print(class_results)
  
  return(c(
    Accuracy = sum(tp) / sum(cm),
    Macro_F1 = mean(f1)
  ))
}

# Evaluate baseline Multinomial Logistic Regression
baseline_results <- evaluate_model(
  actual = test_data$Diagnosis_Class,
  predicted = baseline_predictions,
  model_name = "Multinomial Logistic Regression"
)

# Evaluate Multiclass XGBoost
xgb_results <- evaluate_model(
  actual = y_test,
  predicted = xgb_predictions,
  model_name = "Multiclass XGBoost"
)

# Build and save final comparison table
model_comparison <- data.frame(
  Model = c(
    "Multinomial Logistic Regression",
    "Multiclass XGBoost"
  ),
  Accuracy = round(c(baseline_results["Accuracy"], xgb_results["Accuracy"]), 4),
  Macro_F1 = round(c(baseline_results["Macro_F1"], xgb_results["Macro_F1"]), 4)
)

cat("\nFINAL MODEL COMPARISON\n")
print(model_comparison)

write.csv(
  model_comparison,
  "model_comparison.csv",
  row.names = FALSE
)

# ============================================
# STEP 30: CHECK CLASS DISTRIBUTIONS & POSTERIORS
# ============================================

cat("\nACTUAL CLASS DISTRIBUTION IN TEST DATA\n")
print(table(factor(y_test, levels = 0:3)))

cat("\nPREDICTED CLASS DISTRIBUTION\n")
print(table(xgb_predictions))

cat("\nAVERAGE PREDICTED PROBABILITY BY ACTUAL CLASS\n")
for (class_label in 0:3) {
  class_rows <- y_test == class_label
  cat("\nActual Class", class_label, "- Average probabilities:\n")
  print(round(colMeans(xgb_probability_matrix[class_rows, , drop = FALSE]), 4))
}

# ============================================
# STEP 31: COMPARE FEATURES ACROSS CLASSES
# ============================================

cat("\nLEARNING DIFFICULTIES BY CLASS (%)\n")
print(round(
  prop.table(
    table(adhd_model_data$Diagnosis_Class, adhd_model_data$Learning_Difficulties),
    margin = 1
  ) * 100,
  2
))

cat("\nFAMILY HISTORY BY CLASS (%)\n")
print(round(
  prop.table(
    table(adhd_model_data$Diagnosis_Class, adhd_model_data$Family_History),
    margin = 1
  ) * 100,
  2
))

numeric_features <- c(
  "Age",
  "Sleep_Hours",
  "Daily_Activity_Hours",
  "Daily_Phone_Usage_Hours",
  "Daily_Walking_Running_Hours",
  "Daily_Coffee_Tea_Consumption",
  "Focus_Score_Video"
)

class_means <- aggregate(
  adhd_model_data[, numeric_features],
  by = list(Class = adhd_model_data$Diagnosis_Class),
  FUN = mean,
  na.rm = TRUE
)

class_means[, -1] <- round(class_means[, -1], 2)

cat("\nNUMERIC FEATURE MEANS BY CLASS\n")
print(class_means)

# ============================================
# STEP 32: XGBOOST FEATURE IMPORTANCE
# ============================================

importance_table <- xgboost::xgb.importance(
  feature_names = colnames(x_train),
  model = xgb_model
)

cat("\nTOP 15 XGBOOST FEATURES\n")
print(head(importance_table, 15))

# Styled plot ready to export as xgb_feature_importance.png
par(mar = c(5, 13, 4, 2) + 0.1)

xgboost::xgb.plot.importance(
  importance_matrix = head(importance_table, 15),
  main = "Top 15 XGBoost Feature Importances (Gain)",
  xlab = "Relative Importance (Gain)",
  col = "#2B5C8F",
  cex = 0.9,
  las = 1
)

par(mar = c(5, 4, 4, 2) + 0.1)

# ============================================
# STEP 33: SAVE FINAL DASHBOARD RESULTS
# ============================================

final_output_dir <- "review_results"
dir.create(final_output_dir, showWarnings = FALSE)

final_confusion_matrix <- table(
  Actual = factor(y_test, levels = 0:3),
  Predicted = xgb_predictions
)

final_true_positive <- diag(final_confusion_matrix)
final_support <- rowSums(final_confusion_matrix)
final_predicted_count <- colSums(final_confusion_matrix)
final_precision <- ifelse(final_predicted_count > 0,
                          final_true_positive / final_predicted_count, 0)
final_recall <- ifelse(final_support > 0,
                       final_true_positive / final_support, 0)
final_f1 <- ifelse(final_precision + final_recall > 0,
                   2 * final_precision * final_recall /
                     (final_precision + final_recall), 0)

final_summary <- data.frame(
  Model = "Multiclass XGBoost using non-questionnaire features",
  Test_N = length(y_test),
  Accuracy = sum(final_true_positive) / sum(final_confusion_matrix),
  Macro_F1 = mean(final_f1),
  Max_Depth = 3,
  Boosting_Rounds = 45
)

final_class_metrics <- data.frame(
  Class = 0:3,
  Support = as.integer(final_support),
  Predicted_Count = as.integer(final_predicted_count),
  Precision = as.numeric(final_precision),
  Recall = as.numeric(final_recall),
  F1 = as.numeric(final_f1)
)

write.csv(final_summary,
          file.path(final_output_dir, "final_xgb_summary.csv"),
          row.names = FALSE)
write.csv(final_class_metrics,
          file.path(final_output_dir, "final_xgb_class_metrics.csv"),
          row.names = FALSE)
write.csv(as.data.frame.matrix(final_confusion_matrix),
          file.path(final_output_dir, "final_xgb_confusion_matrix.csv"),
          row.names = TRUE)

cat("\nSaved final dashboard results to ", final_output_dir, ".\n", sep = "")