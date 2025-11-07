# ======================================================
# 📘 TASK 1: LOAD AND EXPLORE THE DATASET
# ======================================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Use a try-except block for error handling
try:
    # Load Iris dataset from sklearn
    iris_data = load_iris()
    
    # Convert it into a pandas DataFrame
    df = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)
    df['species'] = iris_data.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("✅ Dataset loaded successfully!\n")

except FileNotFoundError:
    print("❌ Error: The file was not found. Please check the file path.")
except Exception as e:
    print(f"❌ An unexpected error occurred: {e}")

# Display the first few rows
print("🔹 First 5 rows of the dataset:")
print(df.head(), "\n")

# Explore structure and missing values
print("🔹 Dataset Info:")
print(df.info(), "\n")

print("🔹 Missing Values:")
print(df.isnull().sum(), "\n")

# Clean dataset (in case of missing values)
df = df.dropna()
print("✅ Missing values handled (if any).\n")



# ======================================================
# 📊 TASK 2: BASIC DATA ANALYSIS
# ======================================================

# Descriptive statistics
print("🔹 Basic Statistics:")
print(df.describe(), "\n")

# Grouping by species and calculating mean of numerical features
grouped = df.groupby('species').mean()
print("🔹 Mean values by species:")
print(grouped, "\n")

# Identify patterns or insights
print("🔹 Insights:")
print("- Setosa tends to have smaller petal length and width.")
print("- Virginica generally has the largest petal and sepal measurements.")
print("- Versicolor values are between the other two species.\n")



# ======================================================
# 🎨 TASK 3: DATA VISUALIZATION
# ======================================================

# Set Seaborn style
sns.set(style="whitegrid")

# 1️⃣ Line Chart - (For illustration, we’ll pretend index is a time sequence)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df['sepal length (cm)'], color='blue', label='Sepal Length')
plt.title('Line Chart: Sepal Length Trend')
plt.xlabel('Index (Time)')
plt.ylabel('Sepal Length (cm)')
plt.legend()
plt.show()

# 2️⃣ Bar Chart - Average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(x='species', y='petal length (cm)', data=df, palette='viridis')
plt.title('Bar Chart: Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.show()

# 3️⃣ Histogram - Distribution of sepal width
plt.figure(figsize=(8, 5))
plt.hist(df['sepal width (cm)'], bins=15, color='orange', edgecolor='black')
plt.title('Histogram: Sepal Width Distribution')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.show()

# 4️⃣ Scatter Plot - Sepal Length vs Petal Length
plt.figure(figsize=(8, 5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, palette='deep')
plt.title('Scatter Plot: Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()

print("✅ All visualizations generated successfully!")