# ============================================================
# 🏠 Airbnb Data Cleaning and Exploratory Data Analysis
# Author: Vaibhav
# Description: This script performs data cleaning, preprocessing,
# and exploratory data analysis (EDA) on Airbnb dataset.
# ============================================================


# ===============================
# 1️⃣ Import Required Libraries
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ===============================
# 2️⃣ Load Dataset
# ===============================
# Reading dataset (ignoring encoding errors if any)
df = pd.read_csv("../data/datasets.csv", encoding_errors="ignore")

# Display basic preview of dataset
print("First 5 rows of dataset:")
print(df.head())

print("\nLast 5 rows of dataset:")
print(df.tail())

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())


# ===============================
# 3️⃣ Data Cleaning
# ===============================

# Check missing values
print("\nMissing values in each column:")
print(df.isnull().sum())

# Drop rows with missing values
df.dropna(inplace=True)

print("\nMissing values after dropping:")
print(df.isnull().sum())

# Check duplicate records
print("\nNumber of duplicate rows:")
print(df.duplicated().sum())

# Remove duplicate rows
df.drop_duplicates(inplace=True)

print("\nDuplicate rows after removal:")
print(df.duplicated().sum())

print("\nUpdated Dataset Info:")
print(df.info())


# ===============================
# 4️⃣ Data Type Conversion
# ===============================
# Converting ID columns to object (categorical type)
df['id'] = df['id'].astype(object)
df['host_id'] = df['host_id'].astype(object)

print("\nData types after conversion:")
print(df.info())


# ===============================
# 5️⃣ Price Analysis
# ===============================
print("\nPrice Summary:")
print(df['price'].describe())

# Removing extreme outliers (price < 1500)
filtered_data = df[df['price'] < 1500]

# Boxplot to visualize price distribution
sns.boxplot(x='price', data=filtered_data)
plt.title("Boxplot of Price")
plt.show()


# ===============================
# 6️⃣ Price Distribution
# ===============================
plt.figure(figsize=(8,5))
sns.histplot(x='price', data=filtered_data, bins=100, kde=True)
plt.ylabel('Frequency')
plt.title("Price vs Frequency Distribution")
plt.show()


# ===============================
# 7️⃣ Availability Distribution
# ===============================
plt.figure(figsize=(8,5))
sns.histplot(x='availability_365', data=filtered_data, bins=100, kde=True)
plt.ylabel('Frequency')
plt.title("Availability (365 days) vs Frequency")
plt.show()


# ===============================
# 8️⃣ Average Price by Neighbourhood
# ===============================
avg_price = df.groupby('neighbourhood_group')['price'].mean()
print("\nAverage Price by Neighbourhood:")
print(avg_price)


# ===============================
# 9️⃣ Feature Engineering
# ===============================
# Creating new feature: Price per Bed
df['price_per_bed'] = df['price'] / df['beds']

print("\nDataset with new feature (price_per_bed):")
print(df.head())


avg_price_per_bed = df.groupby('neighbourhood_group')['price_per_bed'].mean()
print("\nAverage Price per Bed by Neighbourhood:")
print(avg_price_per_bed)


# ===============================
# 🔟 Room Type vs Price
# ===============================
sns.barplot(x='neighbourhood_group', y='price', hue='room_type', data=df)
plt.title("Neighbourhood vs Price by Room Type")
plt.show()


# ===============================
# 1️⃣1️⃣ Reviews vs Price Relationship
# ===============================
plt.figure(figsize=(8,5))
sns.scatterplot(
    x='number_of_reviews',
    y='price',
    hue='neighbourhood_group',
    data=df
)
plt.title('Review Count vs Price')
plt.show()


# ===============================
# 1️⃣2️⃣ Pairwise Relationship
# ===============================
sns.pairplot(
    data=df,
    vars=['price','minimum_nights','number_of_reviews','availability_365'],
    hue='room_type'
)
plt.show()


# ===============================
# 1️⃣3️⃣ Geographical Distribution
# ===============================
plt.figure(figsize=(8,5))
sns.scatterplot(
    x='longitude',
    y='latitude',
    hue='room_type',
    data=df
)
plt.title("Geographical Distribution of Airbnb Listings")
plt.show()


# ===============================
# 1️⃣4️⃣ Correlation Analysis
# ===============================
correlation_matrix = df[
    ['latitude','longitude','price','minimum_nights',
     'number_of_reviews','reviews_per_month',
     'availability_365','beds']
].corr()

print("\nCorrelation Matrix:")
print(correlation_matrix)

plt.figure(figsize=(8,5))
sns.heatmap(correlation_matrix, annot=True)
plt.title("Correlation Heatmap")
plt.show()




