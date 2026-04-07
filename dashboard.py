import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.title("🚢 Titanic Dashboard")

# Load data
df = pd.read_csv("train_and_test2.csv")

# Fix data
df.rename(columns={"2urvived": "Survived"}, inplace=True)
df["Sex"] = df["Sex"].map({0: "Male", 1: "Female"})
df = df.loc[:, ~df.columns.str.contains("zero")]

# Sidebar filters
st.sidebar.header("Filters")

gender = st.sidebar.selectbox("Select Gender", ["All"] + list(df["Sex"].unique()))
pclass = st.sidebar.selectbox("Select Class", ["All"] + sorted(df["Pclass"].unique()))

# Apply filters
filtered_df = df.copy()

if gender != "All":
    filtered_df = filtered_df[filtered_df["Sex"] == gender]

if pclass != "All":
    filtered_df = filtered_df[filtered_df["Pclass"] == pclass]

# Show data
st.subheader("Filtered Data")
st.dataframe(filtered_df)

# Survival count
st.subheader("Survival Count")
fig, ax = plt.subplots()
sns.countplot(x="Survived", data=filtered_df, ax=ax)
st.pyplot(fig)

# Survival by gender
st.subheader("Survival by Gender")
fig, ax = plt.subplots()
sns.countplot(x="Sex", hue="Survived", data=filtered_df, ax=ax)
st.pyplot(fig)

# Age distribution
st.subheader("Age Distribution")
fig, ax = plt.subplots()
sns.histplot(filtered_df["Age"].dropna(), kde=True, ax=ax)
st.pyplot(fig)

# Fare distribution
st.subheader("Fare Distribution")
fig, ax = plt.subplots()
sns.histplot(filtered_df["Fare"], kde=True, ax=ax)
st.pyplot(fig)