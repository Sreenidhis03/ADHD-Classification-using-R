# ============================================
# STEP 9: FEATURE ENGINEERING
# Calculate questionnaire scores
# ============================================

# Calculate total hyperactivity score
adhd_data$Hyperactivity_Score <- rowSums(
  adhd_data[, paste0("Q1_", 1:9)]
)

# Calculate total inattention score
adhd_data$Inattention_Score <- rowSums(
  adhd_data[, paste0("Q2_", 1:9)]
)

# Display the new scores
head(
  adhd_data[, c(
    "Hyperactivity_Score",
    "Inattention_Score"
  )]
)

# Check the score ranges
summary(adhd_data$Hyperactivity_Score)
summary(adhd_data$Inattention_Score)

# ============================================
# STEP 10: QUESTIONNAIRE SCORE ANALYSIS
# ============================================

# Calculate average scores for each diagnosis class
aggregate(
  cbind(
    Hyperactivity_Score,
    Inattention_Score
  ) ~ Diagnosis_Class,
  data = adhd_data,
  FUN = mean
)

# ============================================
# STEP 11: CHECK SCORE PATTERNS BY CLASS
# ============================================

# Display score ranges for each class
aggregate(
  cbind(
    Hyperactivity_Score,
    Inattention_Score
  ) ~ Diagnosis_Class,
  data = adhd_data,
  FUN = min
)

aggregate(
  cbind(
    Hyperactivity_Score,
    Inattention_Score
  ) ~ Diagnosis_Class,
  data = adhd_data,
  FUN = max
)

# ============================================
# STEP 12: QUESTIONNAIRE SCORE RELATIONSHIP
# ============================================

class_labels <- c(
  "0: No ADHD",
  "1: Inattentive",
  "2: Hyperactive-Impulsive",
  "3: Combined"
)
class_colors <- c("#2B5C8F", "#2E8B57", "#D97724", "#C0392B")

par(mar = c(5, 4.5, 5.5, 2) + 0.1, xpd = TRUE)

plot(
  adhd_data$Hyperactivity_Score,
  adhd_data$Inattention_Score,
  col = adjustcolor(class_colors[as.integer(adhd_data$Diagnosis_Class)], alpha.f = 0.65),
  pch = 19,
  cex = 0.85,
  xlab = "Hyperactivity Score (Sum of Q1_1 to Q1_9)",
  ylab = "Inattention Score (Sum of Q2_1 to Q2_9)",
  main = "Questionnaire Scores by Diagnosis Class",
  cex.main = 1.25,
  cex.lab = 1.05,
  las = 1,
  bty = "l"
)

grid(col = "gray85", lty = "dotted")

legend(
  "top",
  inset = c(0, -0.15),
  legend = class_labels,
  col = class_colors,
  pch = 19,
  horiz = TRUE,
  bty = "n",
  cex = 0.85
)

par(mar = c(5, 4, 4, 2) + 0.1, xpd = FALSE)

# ============================================
# STEP 13: SLEEP HOURS BY DIAGNOSIS CLASS
# ============================================

par(mar = c(5, 4.5, 4, 2) + 0.1)

boxplot(
  Sleep_Hours ~ Diagnosis_Class,
  data = adhd_data,
  names = class_labels,
  main = "Sleep Hours Across Diagnosis Classes",
  xlab = "Diagnosis Class",
  ylab = "Daily Sleep Duration (Hours)",
  col = c("#A9CCE3", "#A9DFBF", "#F5CBA7", "#F5B7B1"),
  border = c("#1F618D", "#1E8449", "#AF601A", "#922B21"),
  notch = FALSE,
  las = 1,
  cex.main = 1.25,
  cex.lab = 1.05,
  cex.axis = 0.9,
  frame.plot = FALSE
)

grid(nx = NA, ny = NULL, col = "gray85", lty = "dotted")

par(mar = c(5, 4, 4, 2) + 0.1)

# ============================================
# STEP 14: ANALYSIS OF ASSOCIATED FACTORS
# ============================================

# Family history across diagnosis classes
family_table <- table(
  adhd_data$Diagnosis_Class,
  adhd_data$Family_History
)

print(family_table)

# Learning difficulties across diagnosis classes
learning_table <- table(
  adhd_data$Diagnosis_Class,
  adhd_data$Learning_Difficulties
)

print(learning_table)

# Anxiety/depression levels across diagnosis classes
anxiety_table <- table(
  adhd_data$Diagnosis_Class,
  adhd_data$Anxiety_Depression_Levels
)

print(anxiety_table)

# ============================================
# STEP 15: LEARNING DIFFICULTIES VISUALIZATION
# ============================================

# Create a contingency table
learning_table <- table(
  adhd_data$Diagnosis_Class,
  adhd_data$Learning_Difficulties
)

# Convert counts into percentages within each class
learning_percent <- prop.table(
  learning_table,
  margin = 1
) * 100

par(mar = c(5, 4.5, 5.5, 2) + 0.1, xpd = TRUE)

# Draw a stacked percentage bar chart
barplot(
  t(learning_percent),
  beside = FALSE,
  names.arg = class_labels,
  col = c("#5DADE2", "#E74C3C"),
  border = "white",
  main = "Learning Difficulties Across Diagnosis Classes",
  xlab = "Diagnosis Class",
  ylab = "Percentage (%)",
  ylim = c(0, 100),
  las = 1,
  cex.main = 1.25,
  cex.lab = 1.05,
  cex.names = 0.9
)

legend(
  "top",
  inset = c(0, -0.15),
  legend = c("No Learning Difficulties (0)", "Learning Difficulties Present (1)"),
  fill = c("#5DADE2", "#E74C3C"),
  border = "white",
  horiz = TRUE,
  bty = "n",
  cex = 0.9
)

par(mar = c(5, 4, 4, 2) + 0.1, xpd = FALSE)

# ============================================
# STEP 16: ANXIETY/DEPRESSION ANALYSIS
# ============================================

# Create frequency table
anxiety_table <- table(
  adhd_data$Diagnosis_Class,
  adhd_data$Anxiety_Depression_Levels
)

# Calculate percentages within each class
anxiety_percent <- prop.table(
  anxiety_table,
  margin = 1
) * 100

# Display the percentages
print(round(anxiety_percent, 2))

par(mar = c(5, 4.5, 5.5, 2) + 0.1, xpd = TRUE)

# Create graph
barplot(
  t(anxiety_percent),
  beside = FALSE,
  names.arg = class_labels,
  col = c("#2C3E50", "#3498DB", "#F39C12", "#C0392B"),
  border = "white",
  main = "Anxiety/Depression Levels Across Diagnosis Classes",
  xlab = "Diagnosis Class",
  ylab = "Percentage (%)",
  ylim = c(0, 100),
  las = 1,
  cex.main = 1.25,
  cex.lab = 1.05,
  cex.names = 0.9
)

legend(
  "top",
  inset = c(0, -0.15),
  legend = c("Level 0", "Level 1", "Level 2", "Level 3"),
  fill = c("#2C3E50", "#3498DB", "#F39C12", "#C0392B"),
  border = "white",
  horiz = TRUE,
  bty = "n",
  cex = 0.9
)

par(mar = c(5, 4, 4, 2) + 0.1, xpd = FALSE)

# ============================================
# STEP 17: CHI-SQUARE TEST
# ============================================

# Create contingency table
anxiety_table <- table(
  adhd_data$Diagnosis_Class,
  adhd_data$Anxiety_Depression_Levels
)

# Perform Chi-square test
anxiety_test <- chisq.test(anxiety_table)

# Display results
print(anxiety_test)

# ============================================
# STEP 18: CRAMER'S V
# ============================================

# Calculate chi-square statistic
chi_value <- as.numeric(anxiety_test$statistic)

# Total number of observations
n <- sum(anxiety_table)

# Minimum dimension of the contingency table
min_dimension <- min(
  nrow(anxiety_table) - 1,
  ncol(anxiety_table) - 1
)

# Calculate Cramer's V
cramers_v <- sqrt(
  chi_value / (n * min_dimension)
)

# Display result
print(cramers_v)

# ============================================
# STEP 19: COMPARE CATEGORICAL ASSOCIATIONS
# ============================================

# Function to calculate Cramer's V
calculate_cramers_v <- function(data, variable) {
  
  tab <- table(
    data$Diagnosis_Class,
    data[[variable]]
  )
  
  test <- chisq.test(tab, correct = FALSE)
  
  chi_value <- as.numeric(test$statistic)
  n <- sum(tab)
  
  min_dimension <- min(
    nrow(tab) - 1,
    ncol(tab) - 1
  )
  
  sqrt(chi_value / (n * min_dimension))
}

# Calculate association strengths
family_v <- calculate_cramers_v(
  adhd_data, "Family_History"
)

learning_v <- calculate_cramers_v(
  adhd_data, "Learning_Difficulties"
)

anxiety_v <- calculate_cramers_v(
  adhd_data, "Anxiety_Depression_Levels"
)

# Display comparison
association_results <- data.frame(
  Variable = c(
    "Family History",
    "Learning Difficulties",
    "Anxiety/Depression Levels"
  ),
  Cramers_V = c(
    family_v,
    learning_v,
    anxiety_v
  )
)

print(association_results)

# ============================================
# STEP 20: LEARNING DIFFICULTIES BY CLASS
# ============================================

# Calculate the proportion with learning difficulties
learning_percent <- prop.table(
  table(
    adhd_data$Diagnosis_Class,
    adhd_data$Learning_Difficulties
  ),
  margin = 1
) * 100

# Display percentages
print(round(learning_percent, 2))

# Check whether this variable is associated with class
learning_test <- chisq.test(
  table(
    adhd_data$Diagnosis_Class,
    adhd_data$Learning_Difficulties
  )
)

print(learning_test)

with(adhd_data, table(
  Diagnosis_Class,
  Hyperactivity_Score >= 18
))

with(adhd_data, table(
  Diagnosis_Class,
  Inattention_Score >= 18
))

# Check how Learning_Difficulties is distributed
# across the four diagnosis classes

learning_table <- table(
  adhd_data$Diagnosis_Class,
  adhd_data$Learning_Difficulties
)

learning_table

# Convert counts into percentages within each class
round(
  prop.table(learning_table, margin = 1) * 100,
  2
)

# Display all dataset column names
names(adhd_data)

# Show the current structure and data types
str(adhd_data)

# Check whether the target is a factor
is.factor(adhd_data$Diagnosis_Class)