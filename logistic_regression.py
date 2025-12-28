# Logistic Regression Practice Case Study

# Import libraries
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import confusion_matrix, accuracy_score
import os
dirname = os.path.dirname(__file__)

# Import the dataset
dataset = pd.read_csv(dirname+"\\dataset\\breast_cancer.csv")

# Independent Variables
X = dataset.iloc[:, :-1].values
# Dependent Variables
Y = dataset.iloc[:, -1].values

# Splitting the dataset into the Training set and Test set
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

# Feature Scaling, transforming variables to a common scale
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Logistic Regression model, max_iter increased to avoid ConvergenceWarning
classifier = LogisticRegression(random_state=0)
classifier.fit(X_train, Y_train)

# Predicting the test set results
Y_pred = classifier.predict(X_test)

# Making the confusion matrix
# The confusion matrix is used to evaluate the accuracy of the classification
cm = confusion_matrix(Y_test, Y_pred)
accuracy = accuracy_score(Y_test, Y_pred)
print("Confusion Matrix:\n", cm)
print("\nTumor is Benign")
print("Correct predictions: ", cm[0][0], "\nIncorrect predictions: ", cm[0][1])
print("\nTumor is Malignant")
print("Correct predictions: ", cm[1][1], "\nIncorrect predictions: ", cm[1][0])
print("\nAccuracy: {:.2f} %".format(accuracy * 100))

# Evaluate model accuracy using K-Fold Cross Validation
cv_score = cross_val_score(estimator=classifier, X=X_train, y=Y_train, cv=10)
print("\nK-Fold Cross Validation Accuracy Score: {:.2f} %".format(cv_score.mean() * 100))
print("\nStandard Deviation: {:.2f} %".format(cv_score.std() * 100))
