# ============================================
# STEP 21: PREPARE MODELLING DATASET
# ============================================

adhd_data$Diagnosis_Class <- as.factor(adhd_data$Diagnosis_Class)

non_questionnaire_features <- c(
  "Age",
  "Gender",
  "Educational_Level",
  "Family_History",
  "Sleep_Hours",
  "Daily_Activity_Hours",
  "Daily_Phone_Usage_Hours",
  "Daily_Walking_Running_Hours",
  "Difficulty_Organizing_Tasks",
  "Focus_Score_Video",
  "Daily_Coffee_Tea_Consumption",
  "Learning_Difficulties",
  "Anxiety_Depression_Levels"
)

stopifnot(all(c(non_questionnaire_features, "Diagnosis_Class") %in% names(adhd_data)))

adhd_model_data <- adhd_data[
  , c(non_questionnaire_features, "Diagnosis_Class")
]

dim(adhd_model_data)
str(adhd_model_data)
table(adhd_model_data$Diagnosis_Class)


# ============================================
# STEP 22: TRAIN-TEST SPLIT (STRATIFIED 80:20)
# ============================================

set.seed(123)

# Stratified 80:20 sampling within each Diagnosis_Class (no extra packages needed)
train_index <- unlist(
  lapply(
    split(seq_len(nrow(adhd_model_data)), adhd_model_data$Diagnosis_Class),
    function(idx) sample(idx, size = round(0.80 * length(idx)))
  ),
  use.names = FALSE
)

train_data <- adhd_model_data[train_index, ]
test_data  <- adhd_model_data[-train_index, ]

# Check dimensions
dim(train_data)
dim(test_data)

# Check class distribution in training and testing data
table(train_data$Diagnosis_Class)
table(test_data$Diagnosis_Class)

# Compare class proportions
round(prop.table(table(train_data$Diagnosis_Class)) * 100, 2)
round(prop.table(table(test_data$Diagnosis_Class)) * 100, 2)