
# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv('retail_eda_dataset_20000.csv')

print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nStatistical Description:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


# ==========================================
# 3. DATA CLEANING
# ==========================================

# Remove duplicate rows
df = df.drop_duplicates()

# Remove rows where target value is missing
df = df.dropna(subset=['Total_Amount'])

# Fill missing Age with mean
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Fill missing City with mode
df['City'] = df['City'].fillna(df['City'].mode()[0])

# Fill missing Product_Category with mode
df['Product_Category'] = df['Product_Category'].fillna(
    df['Product_Category'].mode()[0]
)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Remove Customer_ID
df = df.drop('Customer_ID', axis=1)

print("\nCleaned Dataset:")
print(df.head())

# ==========================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

# Gender Distribution
plt.figure(figsize=(7,5))
sns.countplot(x='Gender', data=df)
plt.title('Customer Count by Gender')
plt.xlabel('Gender')
plt.ylabel('Number of Customers')
plt.show()


# Age Distribution
plt.figure(figsize=(10,5))
sns.histplot(data=df, x='Age', bins=20, kde=True)
plt.title('Customer Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()


# City Distribution
plt.figure(figsize=(10,5))
sns.countplot(x='City', data=df)
plt.title('Customer Count by City')
plt.xlabel('City')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()


# Quantity Distribution
plt.figure(figsize=(8,5))
sns.histplot(data=df, x='Quantity', bins=10, kde=True)
plt.title('Quantity Distribution')
plt.xlabel('Quantity')
plt.ylabel('Frequency')
plt.show()


# Unit Price Distribution
plt.figure(figsize=(8,5))
sns.histplot(data=df, x='Unit_Price', bins=20, kde=True)
plt.title('Unit Price Distribution')
plt.xlabel('Unit Price')
plt.ylabel('Frequency')
plt.show()


# Discount Distribution
plt.figure(figsize=(8,5))
sns.countplot(x='Discount_Percent', data=df)
plt.title('Discount Percentage Count')
plt.xlabel('Discount Percentage')
plt.ylabel('Count')
plt.show()


# Total Amount Distribution
plt.figure(figsize=(10,5))
sns.histplot(data=df, x='Total_Amount', bins=30, kde=True)
plt.title('Total Amount Distribution')
plt.xlabel('Total Amount')
plt.ylabel('Frequency')
plt.show()


# Average Sales by Product Category
plt.figure(figsize=(10,5))
sns.barplot(
    data=df,
    x='Product_Category',
    y='Total_Amount',
    errorbar=None
)
plt.title('Average Sales by Product Category')
plt.xlabel('Product Category')
plt.ylabel('Average Total Amount')
plt.xticks(rotation=45)
plt.show()


# Average Sales by Gender
plt.figure(figsize=(8,5))
sns.barplot(
    data=df,
    x='Gender',
    y='Total_Amount',
    errorbar=None
)
plt.title('Average Sales by Gender')
plt.xlabel('Gender')
plt.ylabel('Average Total Amount')
plt.show()


# Age vs Total Amount
plt.figure(figsize=(10,5))
sns.scatterplot(data=df, x='Age', y='Total_Amount')
plt.title('Age vs Total Amount')
plt.xlabel('Age')
plt.ylabel('Total Amount')
plt.show()


# Sales Distribution by Product Category
plt.figure(figsize=(10,5))
sns.boxplot(
    data=df,
    x='Product_Category',
    y='Total_Amount'
)
plt.title('Sales Distribution by Product Category')
plt.xlabel('Product Category')
plt.ylabel('Total Amount')
plt.xticks(rotation=45)
plt.show()


# Correlation Heatmap
numeric_df = df.select_dtypes(include='number')

plt.figure(figsize=(10,6))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)
plt.title('Retail Sales Correlation Heatmap')
plt.show()


# Pairplot
sns.pairplot(
    df[['Age', 'Quantity', 'Unit_Price', 'Total_Amount']],
    diag_kind='kde'
)
plt.show()


# ==========================================
# 5. DATE FEATURE EXTRACTION
# ==========================================

df['Purchase_Date'] = pd.to_datetime(
    df['Purchase_Date'],
    errors='coerce'
)

# Remove invalid dates
df = df.dropna(subset=['Purchase_Date'])

# Daily Sales Trend
daily_sales = (
    df.groupby('Purchase_Date')['Total_Amount']
    .sum()
    .reset_index()
)

plt.figure(figsize=(12,5))
sns.lineplot(
    data=daily_sales,
    x='Purchase_Date',
    y='Total_Amount'
)
plt.title('Daily Sales Trend')
plt.xlabel('Purchase Date')
plt.ylabel('Total Sales')
plt.xticks(rotation=45)
plt.show()


# Extract Year, Month and Day
df['Year'] = df['Purchase_Date'].dt.year
df['Month'] = df['Purchase_Date'].dt.month
df['Day'] = df['Purchase_Date'].dt.day

# Remove original date column
df = df.drop('Purchase_Date', axis=1)

print("\nDataset After Date Extraction:")
print(df.head())


# ==========================================
# 6. FEATURE SELECTION
# ==========================================

# Independent Variables
X = df.drop('Total_Amount', axis=1)

# Dependent Variable
y = df['Total_Amount']

print("\nIndependent Variables:")
print(X.head())

print("\nDependent Variable:")
print(y.head())


# ==========================================
# 7. ONE-HOT ENCODING
# ==========================================

X = pd.get_dummies(X, drop_first=True)

print("\nEncoded Dataset:")
print(X.head())

print("\nFeature Names:")
print(X.columns.tolist())


# ==========================================
# 8. TRAIN TEST SPLIT
# ==========================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# ==========================================
# 9. LINEAR REGRESSION MODEL
# ==========================================

from sklearn.linear_model import LinearRegression

model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("\nFirst 10 Predictions:")
print(y_pred[:10])


# ==========================================
# 10. ACTUAL VS PREDICTED
# ==========================================

comparison = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})

print("\nActual vs Predicted:")
print(comparison.head(10))


# ==========================================
# 11. MODEL EVALUATION
# ==========================================

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)


# ==========================================
# 12. SAVE MODEL AS PICKLE FILE
# ==========================================

with open('retail_eda_dataset_20000.pkl', 'wb') as file:
    pickle.dump(model, file)

print("\nModel Saved Successfully!")


# ==========================================
# 13. LOAD AND TEST SAVED MODEL
# ==========================================

with open('retail_eda_dataset_20000.pkl', 'rb') as file:
    load_model = pickle.load(file)

# Test loaded model
test_prediction = load_model.predict(X_test)

print("\nLoaded Model Prediction:")
print(test_prediction[:5])

print("\nModel Loaded and Tested Successfully!")

# Verify saved model features
print("\nNumber of Training Features:")
print(len(load_model.feature_names_in_))

print("\nSaved Model Feature Names:")
print(load_model.feature_names_in_)
