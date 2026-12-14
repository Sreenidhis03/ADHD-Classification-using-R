# Independent check of saved multiclass XGBoost test predictions.
# Run from the project folder: Rscript 07_external_review_evaluation.R

model_file <- "adhd_model_objects.RData"
output_dir <- "review_results"
dir.create(output_dir, showWarnings = FALSE)

if (!file.exists(model_file)) stop("Missing ", model_file)
model_env <- new.env(parent = emptyenv())
load_warnings <- character()
loaded <- withCallingHandlers(
  load(model_file, envir = model_env),
  warning = function(w) {
    load_warnings <<- c(load_warnings, conditionMessage(w))
    invokeRestart("muffleWarning")
  }
)
required <- c("y_test", "xgb_predictions", "xgb_probability_matrix")
missing <- setdiff(required, loaded)
if (length(missing)) stop("Missing saved evaluation object(s): ", paste(missing, collapse = ", "))

class_ids <- 0:3
class_names <- c("No ADHD", "Inattentive", "Hyperactive-Impulsive", "Combined")
actual <- as.integer(model_env$y_test)
predicted <- as.integer(as.character(model_env$xgb_predictions))
probabilities <- as.matrix(model_env$xgb_probability_matrix)

if (length(actual) != length(predicted)) stop("Test labels and predictions have different lengths.")
if (nrow(probabilities) != length(actual) || ncol(probabilities) != 4L) stop("Saved probability matrix dimensions do not match 4 classes and test rows.")
if (!all(actual %in% class_ids) || !all(predicted %in% class_ids)) stop("Unexpected class codes in saved objects.")
if (any(!is.finite(probabilities))) stop("Non-finite probability values found.")
if (max(abs(rowSums(probabilities) - 1)) > 1e-4) stop("Probability rows do not sum to one.")

confusion <- table(
  Actual = factor(actual, levels = class_ids, labels = class_names),
  Predicted = factor(predicted, levels = class_ids, labels = class_names)
)
tp <- diag(confusion)
support <- rowSums(confusion)
predicted_count <- colSums(confusion)
precision <- ifelse(predicted_count > 0, tp / pmax(predicted_count, 1), 0)
recall <- ifelse(support > 0, tp / pmax(support, 1), 0)
f1 <- ifelse(precision + recall > 0, 2 * precision * recall / (precision + recall), 0)

metrics <- data.frame(
  Class_ID = class_ids,
  Class = class_names,
  Support = as.integer(support),
  Predicted_Count = as.integer(predicted_count),
  Precision = as.numeric(precision),
  Recall = as.numeric(recall),
  F1 = as.numeric(f1),
  row.names = NULL
)
summary <- data.frame(
  Model = "Saved multiclass XGBoost",
  Test_N = length(actual),
  Accuracy = sum(tp) / sum(confusion),
  Macro_Precision = mean(precision),
  Macro_Recall = mean(recall),
  Macro_F1 = mean(f1)
)

write.csv(metrics, file.path(output_dir, "xgboost_class_metrics.csv"), row.names = FALSE)
write.csv(as.data.frame.matrix(confusion), file.path(output_dir, "xgboost_confusion_matrix.csv"), row.names = TRUE)
write.csv(summary, file.path(output_dir, "xgboost_summary_metrics.csv"), row.names = FALSE)
write.csv(data.frame(Class_ID = class_ids, Class = class_names,
                     Actual = as.integer(table(factor(actual, levels = class_ids))),
                     Predicted = as.integer(table(factor(predicted, levels = class_ids)))),
          file.path(output_dir, "xgboost_class_counts.csv"), row.names = FALSE)

cat("Saved evaluation artifacts to ", output_dir, "\n", sep = "")
print(summary)
print(metrics)
cat("\nConfusion matrix (rows=actual, columns=predicted):\n")
print(confusion)
if (length(load_warnings)) {
  cat("\nSaved-model compatibility warning:\n", paste(unique(load_warnings), collapse = "\n"), "\n", sep = "")
  cat("The test labels, predictions, probability matrix, and metrics were restored and checked; the serialized booster itself could not be restored by this R/XGBoost installation.\n")
}
