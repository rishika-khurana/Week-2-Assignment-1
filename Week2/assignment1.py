# IMPORT LIBRARIES
import pandas as pd
pd.set_option('display.max_columns', None)
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression

from sklearn.model_selection import train_test_split

from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.preprocessing import LabelEncoder

# PART A

# load dataset

df = pd.read_csv("Dataset_2.csv")

# display the first five records
print(df.head())

# determine the number of rows and columns in the dataset
print("Shape:", df.shape)
print("\nNumber of rows:", df.shape[0])
print("\nNumber of columns:", df.shape[1])

# display all column names
print("\nColumn names:", df.columns)

# identify numerical and categorical features
print("\nData types of each column:", df.dtypes)
print("\nNumerical features:", df.select_dtypes(include=['int64', 'float64']).columns)
print("\nCategorical features:", df.select_dtypes(include=['object', 'category']).columns)

# check whether the dataset contains missing values
# .isnull() returns true for missing and false for not missing
# .sum() adds up all the true values (since true = 1 and false = 0)
print("\nMissing values per column:", df.isnull().sum())

# PART B

# calculate the average age of users
print("\nAverage age of users:", round(df['Age'].mean(), 2))

# determine the average watch hours per week
print("\nAverage watch hours per week:", round(df['WatchHoursPerWeek'].mean(), 2))

# find the average monthly spending of users
print("\nAverage monthly spending of users:", round(df['MonthlySpend'].mean(), 2))

# count the number of users in each subscription category
print("\nUsers in every subscription category:", df['SubscriptionType'].value_counts())

# determine the percentage of users who renewed their subscriptions
print("\nPercentage of users who renewed their susbscription:",
      df['SubscriptionRenewed'].value_counts(normalize=True) * 100)

# PART C

# convert categorical features into numerical form (because ML algorithms require numbers not text)
le_gender = LabelEncoder()
le_subscription = LabelEncoder()
le_genre = LabelEncoder()
le_renewed = LabelEncoder()

df['Gender'] = le_gender.fit_transform(df['Gender'])
df['SubscriptionType'] = le_subscription.fit_transform(df['SubscriptionType'])
df['FavoriteGenre'] = le_genre.fit_transform(df['FavoriteGenre'])
df['SubscriptionRenewed'] = le_renewed.fit_transform(df['SubscriptionRenewed'])

# define the feature set (X) and target variable (y) for subscription renewal prediction

X = df.drop(['UserID', 'SubscriptionRenewed', 'FavoriteGenre'], axis=1)
y = df['SubscriptionRenewed']

# split the dataset into training and testing sets (20% test data + 80% train data)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# PART D

# train a Decision Tree model to predict whether a user will renew their subscription
dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

pred = dt.predict(X_test)

print("\nPredictions:", pred)

# evaluate the model using accuracy
print("\nAccuracy:", accuracy_score(y_test, pred))

# generate and interpret the confusion matrix
print("\nConfusion Matrix:", confusion_matrix(y_test, pred))

# PART E

# train a KNN classifier with K = 5
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

knn_pred = knn.predict(X_test)
print("\nPredictions:", knn_pred)
print("\nAccuracy:", accuracy_score(y_test, knn_pred))
print("\nConfusion Matrix:", confusion_matrix(y_test, knn_pred))

# compare the accuracy of KNN with the Decision Tree model
print("\nAccuracy comparison:")
print("\nDecision Tree Accuracy:", accuracy_score(y_test, pred))
print("\nKNN Accuracy:", accuracy_score(y_test, knn_pred))
print("\nAbsolute difference:", abs(accuracy_score(y_test, pred) - accuracy_score(y_test, knn_pred)))

# PART F

# train a Linear Regression model to predict monthly spending
X_reg = df.drop(['UserID', 'SubscriptionRenewed', 'FavoriteGenre', 'MonthlySpend'], axis=1)
y_reg = df['MonthlySpend']

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

lr = LinearRegression()
lr.fit(X_reg_train, y_reg_train)

# predict the monthly spending for a new user and interpret the result
# (create a dataframe to display the predicted monthly spending)
# Include all features that X_reg was trained on:
# Age, Gender, SubscriptionType, WatchHoursPerWeek, DevicesUsed, AdClicks
new_user = pd.DataFrame(
    [[22, "Female", "Premium", 23, 5, 10]],
    columns=["Age", "Gender", "SubscriptionType", "WatchHoursPerWeek", "DevicesUsed", "AdClicks"]
)

# Encode each categorical column using the same encoders fitted on the training data
new_user['Gender'] = le_gender.transform(new_user['Gender'])
new_user['SubscriptionType'] = le_subscription.transform(new_user['SubscriptionType'])

predicted_amount = lr.predict(new_user)

print("\nPredicted Monthly Spending:", predicted_amount)