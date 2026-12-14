
# ============================================
# STEP 23: BASELINE MULTINOMIAL LOGISTIC REGRESSION
# ============================================

# Install nnet only if it is not already installed
# install.packages("nnet")

library(nnet)

# Train the baseline model using training data only
baseline_model <- multinom(
  Diagnosis_Class ~ .,
  data = train_data,
  trace = FALSE,
  MaxNWts = 5000
)

# Display model summary
summary(baseline_model)

# Generate predictions on the test data
baseline_predictions <- predict(
  baseline_model,
  newdata = test_data
)

# Compare predicted and actual classes
baseline_confusion_matrix <- table(
  Actual = test_data$Diagnosis_Class,
  Predicted = baseline_predictions
)

print(baseline_confusion_matrix)



# ============================================
# STEP 24: BASELINE MODEL EVALUATION
# ============================================

# Create confusion matrix with consistent class order
evaluation_matrix <- table(
  Actual = factor(
    test_data$Diagnosis_Class,
    levels = levels(test_data$Diagnosis_Class)
  ),
  Predicted = factor(
    baseline_predictions,
    levels = levels(test_data$Diagnosis_Class)
  )
)

print(evaluation_matrix)

# Calculate accuracy
accuracy <- sum(diag(evaluation_matrix)) /
  sum(evaluation_matrix)

cat("Accuracy:", round(accuracy, 4), "\n")

# Calculate per-class precision and recall
true_positive <- diag(evaluation_matrix)

precision <- true_positive /
  pmax(colSums(evaluation_matrix), 1)

recall <- true_positive /
  pmax(rowSums(evaluation_matrix), 1)

# Calculate per-class F1-score
f1_score <- ifelse(
  precision + recall == 0,
  0,
  2 * precision * recall / (precision + recall)
)

# Display metrics for each class
class_metrics <- data.frame(
  Class = rownames(evaluation_matrix),
  Precision = round(precision, 4),
  Recall = round(recall, 4),
  F1_Score = round(f1_score, 4)
)

print(class_metrics)

# Calculate macro-F1
macro_f1 <- mean(f1_score)

cat("Macro-F1 Score:", round(macro_f1, 4), "\n")