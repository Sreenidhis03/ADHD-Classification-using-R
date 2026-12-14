# ============================================
# STEP 1–4: DATA IMPORT & INITIAL INSPECTION
# ============================================

# Import ADHD dataset
adhd_data <- read.csv("adhd_data.csv")

# View first 6 rows
head(adhd_data)

# Check number of rows and columns
dim(adhd_data)

# Check structure of the dataset
str(adhd_data)

# Display column names
names(adhd_data)

# Display summary statistics
summary(adhd_data)

# Check for missing values in each column
colSums(is.na(adhd_data))

# Check for duplicate rows
sum(duplicated(adhd_data))

# Check Gender values
table(adhd_data$Gender)

# Check Educational Level values
table(adhd_data$Educational_Level)

# Check Family History values
table(adhd_data$Family_History)

# Check Diagnosis Class distribution
table(adhd_data$Diagnosis_Class)

# Percentage distribution of diagnosis classes
prop.table(table(adhd_data$Diagnosis_Class)) * 100

# ============================================
# STEP 5: VARIABLE TYPES
# ============================================

# Check the data type of every variable
sapply(adhd_data, class)
table(sapply(adhd_data, class))

# ============================================
# STEP 6: CONVERT CATEGORICAL VARIABLES
# ============================================

# Convert categorical columns into factors
adhd_data$Gender <- as.factor(adhd_data$Gender)

adhd_data$Educational_Level <-
  as.factor(adhd_data$Educational_Level)

adhd_data$Family_History <-
  as.factor(adhd_data$Family_History)

adhd_data$Diagnosis_Class <-
  as.factor(adhd_data$Diagnosis_Class)

# Check the updated data types
sapply(adhd_data, class)

# ============================================
# STEP 7: DATA QUALITY CHECK
# ============================================

# Check dataset dimensions
dim(adhd_data)

# Check missing values
sum(is.na(adhd_data))

# Check duplicate records
sum(duplicated(adhd_data))

# Check age distribution
summary(adhd_data$Age)

# Check values in binary variables
table(adhd_data$Difficulty_Organizing_Tasks)
table(adhd_data$Learning_Difficulties)

# Check anxiety/depression levels
table(adhd_data$Anxiety_Depression_Levels)

# Check educational level against age
table(adhd_data$Age, adhd_data$Educational_Level)

# ============================================
# STEP 8: EXPLORATORY DATA ANALYSIS
# Diagnosis Class Distribution
# ============================================

# Count records in each diagnosis class
class_counts <- table(adhd_data$Diagnosis_Class)
class_pct <- round(prop.table(class_counts) * 100, 2)

# Print the counts
print(class_counts)

# Set clean labels and cohesive 4-class colors
class_labels <- c(
  "0: No ADHD",
  "1: Inattentive",
  "2: Hyperactive-Impulsive",
  "3: Combined"
)
class_colors <- c("#2B5C8F", "#2E8B57", "#D97724", "#C0392B")

par(mar = c(5, 5, 4.5, 2) + 0.1)

# Create bar plot with extra headroom for labels
bar_positions <- barplot(
  class_counts,
  names.arg = class_labels,
  main = "Distribution of Stored ADHD Diagnosis Classes (N = 6,500)",
  xlab = "Diagnosis Class",
  ylab = "Number of Records",
  col = class_colors,
  border = "white",
  ylim = c(0, max(class_counts) * 1.18),
  las = 1,
  cex.main = 1.25,
  cex.lab = 1.05,
  cex.names = 0.9
)

# Add subtle horizontal gridlines
grid(nx = NA, ny = NULL, col = "gray85", lty = "dotted")

# Re-draw bars cleanly over gridlines
barplot(
  class_counts,
  names.arg = class_labels,
  col = class_colors,
  border = "white",
  ylim = c(0, max(class_counts) * 1.18),
  axes = FALSE,
  axisnames = FALSE,
  add = TRUE
)

# Add exact count and percentage labels above each bar
text(
  x = bar_positions,
  y = class_counts + (max(class_counts) * 0.04),
  labels = paste0(format(class_counts, big.mark = ","), " (", class_pct, "%)"),
  cex = 0.9,
  font = 2,
  col = "#222222"
)

# Reset margins
par(mar = c(5, 4, 4, 2) + 0.1)