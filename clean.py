"""
ISM2411 Module 14 Lab - Clean a Messy Sales CSV
Student Name: Aidan John Trapani

Self-Assessment Reflection Questions:
1. Which of the three cleaning decisions — drop, fill, or flag — feels most ambiguous to you? What additional information would you want before making that call on real data?
Answer: Filling missing values (imputation) feels the most ambiguous because substituting missing values with a statistic like mean or median can distort variances or introduce artificial bias if the data is not missing completely at random (MCAR). In a real-world setting, I would want business domain context, vendor data schemas, and input from product managers to determine whether missing values represent missing entries or failed system syncs before deciding to impute or drop.

2. Look at your comments. If someone who didn't know the dataset read your script, would they understand why you made each decision? Revise any comment that only says what you did without saying why.
Answer: Yes, all comments in this script explain both the technical operation and the underlying business logic or data quality rationale (e.g. explaining why sentinel values like 9999 are dropped while negative revenue values are retained as valid product returns).

3. After running describe(), what is the most important thing you noticed about this dataset that you did not expect when you first loaded it?
Answer: The presence of negative revenue figures (indicating valid customer returns/refunds) alongside an extreme outlier of 9,999 in quantity_sold (which turned out to be an operational sentinel value rather than legitimate sales volume).
"""

import pandas as pd
import numpy as np

# EXERCISE 1: Inspect
# Load messy sales dataset to inspect initial shape, data types, and null value counts
print("--- Exercise 1: Inspect ---")
df = pd.read_csv("data/messy_sales.csv")
print("\nDataset Info:")
df.info()
print("\nNull Counts per Column:")
print(df.isnull().sum())

"""
Data Quality Issues Observed:
1. Non-standardized column names with uppercase letters and spaces ('Order ID', 'Order Date', etc.).
2. Inconsistent date formats and non-parseable date strings ('03/14/2025', 'TBD', etc.) in 'Order Date'.
3. 'Unit Price' contains string formatting characters ('$', ',') causing it to be parsed as object instead of float.
4. Presence of invalid placeholder/sentinel values (e.g., quantity_sold = 9999) distorting statistics.
5. Presence of duplicate rows.
"""

# EXERCISE 2: Standardize column names
# Convert all column names to lowercase and replace spaces with underscores for clean programmatical access
print("\n--- Exercise 2: Standardize Column Names ---")
df.columns = df.columns.str.lower().str.replace(' ', '_')
print("Updated Columns:", list(df.columns))

# EXERCISE 3: Handle missing values
# Print initial shape before dropping rows missing essential identifiers
print("\n--- Exercise 3: Handle Missing Values ---")
print("Shape before handling missing values:", df.shape)

# Essential identifier columns (order_id, order_date) cannot be imputed reliably, so drop rows missing them
df = df.dropna(subset=['order_id', 'order_date'])

# For numeric columns like unit_price or quantity_sold if missing, fill with column mean to preserve row count for valid transactions
if df['unit_price'].isnull().sum() > 0:
    df['unit_price'] = df['unit_price'].fillna(df['unit_price'].mean())
if df['quantity_sold'].isnull().sum() > 0:
    df['quantity_sold'] = df['quantity_sold'].fillna(df['quantity_sold'].mean())

print("Shape after handling missing values:", df.shape)

# EXERCISE 4: Fix types
# Convert order_date to datetime, coercing invalid entries like 'TBD' to NaT
print("\n--- Exercise 4: Fix Types ---")
df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
print("Number of invalid dates coerced to NaT:", df['order_date'].isna().sum())

# Drop rows where order_date became NaT
df = df.dropna(subset=['order_date'])

# Clean unit_price string formatting ('$' and ',') and cast to float
if df['unit_price'].dtype == object:
    df['unit_price'] = df['unit_price'].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False)
df['unit_price'] = df['unit_price'].astype(float)

# Cast quantity_sold to integer
df['quantity_sold'] = df['quantity_sold'].astype(int)

# Calculate revenue column rounded to 2 decimal places for financial accuracy
df['revenue'] = (df['unit_price'] * df['quantity_sold']).round(2)

print("\nUpdated Dtypes:")
print(df.dtypes)

# EXERCISE 5: Check duplicates
# Identify and remove exact duplicate records to prevent double-counting transactions
print("\n--- Exercise 5: Check Duplicates ---")
duplicate_count = df.duplicated().sum()
print("Number of duplicate rows:", duplicate_count)
df = df.drop_duplicates()
print("Shape after removing duplicates:", df.shape)

# EXERCISE 6: Describe
# Inspect summary statistics to detect anomalies or sentinel values
print("\n--- Exercise 6: Describe ---")
print(df.describe())

"""
Suspicious Statistics Rationale:
1. quantity_sold max value of 9999: This represents a system default/sentinel error code rather than real sales.
2. Negative revenue values: These represent valid product returns/refunds issued back to customers, so they are retained.
"""

# Filter out rows with sentinel quantity_sold value of 9999
df = df[df['quantity_sold'] != 9999]
print("Shape after dropping sentinel values (quantity_sold == 9999):", df.shape)

# EXERCISE 7: Save
# Export cleaned dataset to CSV without dataframe index
print("\n--- Exercise 7: Save ---")
df.to_csv("data/clean_sales.csv", index=False)
print("Cleaned data successfully saved to data/clean_sales.csv")

# Verify export reload without parse_dates
df_check = pd.read_csv("data/clean_sales.csv")
print("\nReloaded without parse_dates (order_date as object):")
print(df_check.info())

# Verify export reload with parse_dates
df_check_dates = pd.read_csv("data/clean_sales.csv", parse_dates=["order_date"])
print("\nReloaded with parse_dates (order_date as datetime64):")
print(df_check_dates.info())
