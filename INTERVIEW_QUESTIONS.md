# Task 4 - Interview Questions and Answers

1. **How does logistic regression differ from linear regression?**  
   Linear regression predicts a continuous numeric value. Logistic regression estimates the probability of a class and uses a threshold to classify observations.

2. **What is the sigmoid function?**  
   The sigmoid function is `1 / (1 + e^(-z))`. It maps any real-valued score to a value between 0 and 1, which can be interpreted as a probability.

3. **What is precision vs. recall?**  
   Precision = TP / (TP + FP): of the cases predicted positive, how many were actually positive?  
   Recall = TP / (TP + FN): of all actual positive cases, how many did the model identify?

4. **What is the ROC-AUC curve?**  
   The ROC curve plots true positive rate against false positive rate at different thresholds. AUC summarizes the model's ability to rank positive examples above negative examples; 1 is perfect and 0.5 is roughly random.

5. **What is a confusion matrix?**  
   It is a table comparing actual and predicted classes. For binary classification it contains true positives, true negatives, false positives, and false negatives.

6. **What happens if classes are imbalanced?**  
   A model may favor the majority class, and accuracy can be misleading. Use stratified splitting, class weights or resampling where appropriate, and metrics such as precision, recall, F1, PR-AUC, and ROC-AUC.

7. **How do you choose the threshold?**  
   Choose it based on the cost of false positives and false negatives and the required precision/recall trade-off. Tune it on validation data, not on the final test set.

8. **Can logistic regression be used for multi-class problems?**  
   Yes. Common approaches include one-vs-rest and multinomial (softmax) logistic regression.
