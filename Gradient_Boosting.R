# ============================================
# SECTION 1: LOAD LIBRARIES
# ============================================
library(caret)
library(e1071)
library(gbm)

# ============================================
# SECTION 2: LOAD AND PREPARE DATA
# ============================================
bank <- read.csv("bank-additional.csv", sep=";")
bank$y <- as.factor(bank$y)
bank$duration <- NULL
bank[sapply(bank, is.character)] <- lapply(bank[sapply(bank, is.character)], as.factor)

# ============================================
# SECTION 3: TRAIN/TEST SPLIT (70/30)
# ============================================
set.seed(42)
trainIndex <- createDataPartition(bank$y, p = 0.7, list = FALSE)
trainData <- bank[trainIndex, ]
testData  <- bank[-trainIndex, ]

preProcValues <- preProcess(trainData, method = c("center", "scale"))
trainData <- predict(preProcValues, trainData)
testData  <- predict(preProcValues, testData)

# GBM needs y as 0/1 numeric
trainData_gbm <- trainData
testData_gbm  <- testData
trainData_gbm$y <- ifelse(trainData$y == "yes", 1, 0)

gbm_weights <- ifelse(trainData_gbm$y == 1, 5, 1)

set.seed(42)
gbm_model <- gbm(y ~ .,
                 data = trainData_gbm,
                 distribution = "bernoulli",
                 n.trees = 100,
                 interaction.depth = 3,
                 shrinkage = 0.1,
                 n.minobsinnode = 10,
                 weights = gbm_weights,
                 verbose = FALSE)

gbm_probs <- predict(gbm_model, testData_gbm,
                     n.trees = 100,
                     type = "response")

gbm_predictions <- as.factor(ifelse(gbm_probs > 0.5, "yes", "no"))

cm_gbm <- confusionMatrix(gbm_predictions, testData$y, positive = "yes")
cat("\n--- GBM BASELINE ---\n")
print(cm_gbm)

# ============================================
# SECTION 5: GBM EXPERIMENT 2
# n.trees           : 300
# interaction.depth : 5
# shrinkage         : 0.05
# weights           : 5:1
# ============================================
gbm_weights2 <- ifelse(trainData_gbm$y == 1, 5, 1)

set.seed(42)
gbm_model2 <- gbm(y ~ .,
                  data = trainData_gbm,
                  distribution = "bernoulli",
                  n.trees = 300,
                  interaction.depth = 5,
                  shrinkage = 0.05,
                  n.minobsinnode = 10,
                  weights = gbm_weights2,
                  verbose = FALSE)

gbm_probs2 <- predict(gbm_model2, testData_gbm,
                      n.trees = 300,
                      type = "response")

gbm_predictions2 <- as.factor(ifelse(gbm_probs2 > 0.5, "yes", "no"))

cm_gbm2 <- confusionMatrix(gbm_predictions2, testData$y, positive = "yes")
cat("\n--- GBM EXPERIMENT 2 ---\n")
print(cm_gbm2)

# ============================================
# SECTION 6: GBM EXPERIMENT 3
# n.trees           : 300
# interaction.depth : 3
# shrinkage         : 0.1
# weights           : 7:1
# ============================================
gbm_weights3 <- ifelse(trainData_gbm$y == 1, 7, 1)

set.seed(42)
gbm_model3 <- gbm(y ~ .,
                  data = trainData_gbm,
                  distribution = "bernoulli",
                  n.trees = 300,
                  interaction.depth = 3,
                  shrinkage = 0.1,
                  n.minobsinnode = 10,
                  weights = gbm_weights3,
                  verbose = FALSE)

gbm_probs3 <- predict(gbm_model3, testData_gbm,
                      n.trees = 300,
                      type = "response")

gbm_predictions3 <- as.factor(ifelse(gbm_probs3 > 0.5, "yes", "no"))

cm_gbm3 <- confusionMatrix(gbm_predictions3, testData$y, positive = "yes")
cat("\n--- GBM EXPERIMENT 3 ---\n")
print(cm_gbm3)

# ============================================
# SECTION 7: GBM EXPERIMENT 4
# ============================================
gbm_predictions4 <- as.factor(ifelse(gbm_probs3 > 0.4, "yes", "no"))

cm_gbm4 <- confusionMatrix(gbm_predictions4, testData$y, positive = "yes")
cat("\n--- GBM EXPERIMENT 4 (Threshold 0.4) ---\n")
print(cm_gbm4)