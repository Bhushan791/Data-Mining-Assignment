# ============================================
# SECTION 1: LOAD LIBRARIES
# ============================================
library(caret)
library(nnet)
library(gbm)
library(pROC)

# ============================================
# SECTION 2: LOAD AND PREPARE DATA
# ============================================
bank <- read.csv("bank-additional.csv", sep=";")
bank$y <- as.factor(bank$y)
bank$duration <- NULL
bank[sapply(bank, is.character)] <- lapply(bank[sapply(bank, is.character)], as.factor)

# ============================================
# SECTION 3: TRAIN/TEST SPLIT
# ============================================
set.seed(42)
trainIndex <- createDataPartition(bank$y, p = 0.7, list = FALSE)
trainData <- bank[trainIndex, ]
testData  <- bank[-trainIndex, ]

preProcValues <- preProcess(trainData, method = c("center", "scale"))
trainData <- predict(preProcValues, trainData)
testData  <- predict(preProcValues, testData)

# ============================================
# SECTION 4: FINAL ANN MODEL
# ============================================
ann_weights <- ifelse(trainData$y == "yes", 5, 1)

ann_final <- nnet(y ~ ., data = trainData,
                  size = 5,
                  decay = 0.01,
                  maxit = 300,
                  weights = ann_weights,
                  trace = FALSE)

ann_pred <- predict(ann_final, testData, type = "class")

# ✅ FIX: ensure same factor levels
ann_pred <- factor(ann_pred, levels = levels(testData$y))

# ============================================
# SECTION 5: FINAL GBM MODEL
# ============================================
trainData_gbm <- trainData
testData_gbm  <- testData
trainData_gbm$y <- ifelse(trainData$y == "yes", 1, 0)

gbm_weights <- ifelse(trainData_gbm$y == 1, 7, 1)

gbm_final <- gbm(y ~ ., data = trainData_gbm,
                 distribution = "bernoulli",
                 n.trees = 300,
                 interaction.depth = 3,
                 shrinkage = 0.1,
                 weights = gbm_weights,
                 verbose = FALSE)

gbm_probs <- predict(gbm_final, testData_gbm,
                     n.trees = 300,
                     type = "response")

gbm_pred <- ifelse(gbm_probs > 0.5, "yes", "no")

# FIX: ensure same factor levels
gbm_pred <- factor(gbm_pred, levels = levels(testData$y))

# ============================================
# SECTION 6: CONFUSION MATRICES
# ============================================
cm_ann <- confusionMatrix(ann_pred, testData$y, positive = "yes")
cm_gbm <- confusionMatrix(gbm_pred, testData$y, positive = "yes")

print(cm_ann)
print(cm_gbm)

# ============================================
# SAVE PATHS
# ============================================
save_path  <- "D:/sem_4/Finaldtm/Resources/ss/updated/"
extra_path <- "D:/sem_4/Finaldtm/Resources/ss/extras/"

# ============================================
# PLOT 1 — PERFORMANCE COMPARISON
# ============================================
png(paste0(save_path, "Performance_Comparison.png"), width=1200, height=800)

model_names <- c("ANN", "GBM")
bal_acc <- c(0.7413, 0.7496)
sens    <- c(0.5855, 0.6272)
spec    <- c(0.8972, 0.8719)

x <- 1:2
plot(x, bal_acc, type="b", col="blue", pch=19, lwd=3,
     ylim=c(0.3,1.0), xaxt="n",
     xlab="Model", ylab="Score",
     main="Model Performance Comparison")

lines(x, sens, type="b", col="red", pch=17, lwd=3)
lines(x, spec, type="b", col="green", pch=15, lwd=3)

axis(1, at=x, labels=model_names)
legend("bottomright",
       legend=c("Balanced Accuracy","Sensitivity","Specificity"),
       col=c("blue","red","green"), pch=c(19,17,15), lwd=3)

grid()
dev.off()

# ============================================
# PLOT 2 — FP vs FN
# ============================================
png(paste0(save_path, "FP_FN_Comparison.png"), width=1200, height=800)

fp_vals <- c(1127, 1404)
fn_vals <- c(577, 519)
bar_data <- rbind(fp_vals, fn_vals)
colnames(bar_data) <- model_names

barplot(bar_data, beside=TRUE,
        col=c("orange","purple"),
        main="False Positives vs False Negatives",
        ylab="Count")

legend("topright", legend=c("FP","FN"),
       fill=c("orange","purple"))

grid()
dev.off()

# ============================================
# PLOT 3 — BALANCED ACCURACY
# ============================================
png(paste0(save_path, "Balanced_Accuracy.png"), width=1200, height=800)

barplot(bal_acc, names.arg=model_names,
        col=c("#4E79A7","#59A14F"),
        main="Balanced Accuracy Comparison",
        ylab="Balanced Accuracy")

dev.off()

# ============================================
# PLOT 4 — ANN PROGRESS
# ============================================
png(paste0(save_path, "ANN_Progress.png"), width=1400, height=800)

exp_names <- c("Exp1","Exp2","Exp3","Exp4","Exp5","Exp6","Final")
ann_bal_acc <- c(0.6110,0.7327,0.7118,0.7324,0.7029,0.7065,0.7413)
ann_sens <- c(0.2407,0.6257,0.7019,0.6257,0.4864,0.5661,0.5855)
ann_spec <- c(0.9814,0.8397,0.7216,0.8391,0.9195,0.8470,0.8972)

plot(1:7, ann_bal_acc, type="b", col="blue", pch=19, lwd=3,
     ylim=c(0.2,1.0),
     main="ANN Training Progress")

lines(1:7, ann_sens, col="red", pch=17, lwd=3)
lines(1:7, ann_spec, col="green", pch=15, lwd=3)

legend("bottomright",
       legend=c("Balanced Accuracy","Sensitivity","Specificity"),
       col=c("blue","red","green"), pch=c(19,17,15), lwd=3)

dev.off()

# ============================================
# PLOT 5 — TP COMPARISON
# ============================================
png(paste0(save_path, "TP_Comparison.png"), width=1200, height=800)

tp_vals <- c(815, 873)

barplot(tp_vals, names.arg=model_names,
        col=c("#4E79A7","#59A14F"),
        main="True Positives Comparison",
        ylab="TP")

dev.off()

# ============================================
# EXTRA — ROC CURVE
# ============================================
png(paste0(extra_path, "ROC_Curve.png"), width=1200, height=800)

roc_ann <- roc(testData$y, as.numeric(ann_pred))
roc_gbm <- roc(testData$y, gbm_probs)

plot(roc_ann, col="blue", main="ROC Curve Comparison")
lines(roc_gbm, col="red")

legend("bottomright", legend=c("ANN","GBM"),
       col=c("blue","red"), lwd=2)

dev.off()

cat("ALL DONE — plots saved successfully\n")