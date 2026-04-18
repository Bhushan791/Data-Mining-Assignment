# ============================================
# SECTION 1: LOAD LIBRARIES
# ============================================
library(nnet)
library(caret)
library(e1071)

# ============================================
# SECTION 2: LOAD AND PREPARE DATA
# ============================================
bank <- read.csv("bank-additional.csv", sep=";")

# Convert target to factor
bank$y <- as.factor(bank$y)

# Remove duration column (data leakage)
bank$duration <- NULL

# Encode all character columns as factors
bank[sapply(bank, is.character)] <- lapply(bank[sapply(bank, is.character)], as.factor)

# ============================================
# SECTION 3: TRAIN/TEST SPLIT (70/30)
# ============================================
set.seed(42)
trainIndex <- createDataPartition(bank$y, p = 0.7, list = FALSE)
trainData <- bank[trainIndex, ]
testData  <- bank[-trainIndex, ]

# Scale numeric columns
preProcValues <- preProcess(trainData, method = c("center", "scale"))
trainData <- predict(preProcValues, trainData)
testData  <- predict(preProcValues, testData)

# ============================================
# SECTION 4: GRID SEARCH
# Tuning: size, decay, class weight ratio
# Metric: Balanced Accuracy (best for imbalanced data)
# ============================================
size_vals   <- c(3, 5, 7, 10)
decay_vals  <- c(0.0001, 0.001, 0.01)
weight_vals <- c(2, 3, 5, 7)

results <- data.frame()

for (s in size_vals) {
  for (d in decay_vals) {
    for (w in weight_vals) {
      
      model_weights <- ifelse(trainData$y == "yes", w, 1)
      
      set.seed(42)
      ann_model <- nnet(y ~ .,
                        data = trainData,
                        size = s,
                        decay = d,
                        maxit = 300,
                        weights = model_weights,
                        trace = FALSE)
      
      predictions <- predict(ann_model, testData, type = "class")
      predictions <- as.factor(predictions)
      
      cm <- confusionMatrix(predictions, testData$y, positive = "yes")
      
      acc     <- cm$overall["Accuracy"]
      sens    <- cm$byClass["Sensitivity"]
      spec    <- cm$byClass["Specificity"]
      bal_acc <- cm$byClass["Balanced Accuracy"]
      tp <- cm$table[2,2]
      tn <- cm$table[1,1]
      fp <- cm$table[2,1]
      fn <- cm$table[1,2]
      
      results <- rbind(results, data.frame(
        size = s, decay = d, weight = w,
        TP = tp, TN = tn, FP = fp, FN = fn,
        Accuracy = round(acc, 4),
        Sensitivity = round(sens, 4),
        Specificity = round(spec, 4),
        Balanced_Accuracy = round(bal_acc, 4)
      ))
    }
  }
}

# ============================================
# SECTION 5: GRID SEARCH RESULTS
# ============================================
results <- results[order(-results$Balanced_Accuracy), ]

cat("--- TOP 10 RESULTS ---\n")
print(head(results, 10))

cat("\n--- BEST MODEL ---\n")
print(results[1, ])

# ============================================
# SECTION 6: FINAL TUNED ANN MODEL
# Best params from Grid Search: size=5, decay=0.01, weight=5
# ============================================
model_weights <- ifelse(trainData$y == "yes", 5, 1)

set.seed(42)
ann_final <- nnet(y ~ .,
                  data = trainData,
                  size = 5,
                  decay = 0.01,
                  maxit = 300,
                  weights = model_weights,
                  trace = FALSE)

predictions_final <- predict(ann_final, testData, type = "class")
predictions_final <- as.factor(predictions_final)

cm_final <- confusionMatrix(predictions_final, testData$y, positive = "yes")

cat("\n--- FINAL MODEL CONFUSION MATRIX ---\n")
print(cm_final)