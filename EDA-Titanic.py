import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("train_and_test2.csv")

# 🔧 Fix column names and clean data
df.rename(columns={"2urvived": "Survived"}, inplace=True)

# Convert Sex from 0/1 to Male/Female
df["Sex"] = df["Sex"].map({0: "Male", 1: "Female"})

# Remove useless columns (zero, zero.1, etc.)
df = df.loc[:, ~df.columns.str.contains("zero")]

# -----------------------------
# BASIC INFO
# -----------------------------
print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# VISUALIZATIONS
# -----------------------------

# Survival count
plt.figure()
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.show()

# Survival by gender
plt.figure()
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.show()

# Age distribution
plt.figure()
sns.histplot(df["Age"].dropna(), kde=True)
plt.title("Age Distribution")
plt.show()

# Survival by class
plt.figure()
sns.countplot(x="Pclass", hue="Survived", data=df)
plt.title("Survival by Passenger Class")
plt.show()

# Fare distribution
plt.figure()
sns.histplot(df["Fare"], kde=True)
plt.title("Fare Distribution")
plt.show()