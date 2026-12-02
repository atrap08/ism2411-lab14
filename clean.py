"""
Self-Assessment Reflection Questions
Student Name: Aidan John Trapani

1. Which of the three cleaning decisions — drop, fill, or flag — feels most ambiguous to you? What additional information would you want before making that call on real data?
Answer: Filling missing values feels the most ambiguous because imputing values (like using mean or median) can introduce bias or distort relationships if the data is not missing at random. Before making that call on real data, I would want business context, domain knowledge about how data was collected, and input from data owners to determine whether imputation or flagging is appropriate.

2. Look at your comments. If someone who didn't know the dataset read your script, would they understand why you made each decision? Revise any comment that only says what you did without saying why.
Answer: Yes, the script comments explain both the action taken and the underlying business logic, such as explaining why rows lacking essential identifiers are dropped and why placeholder values like 9,999 in quantity_sold are removed.

3. After running describe(), what is the most important thing you noticed about this dataset that you did not expect when you first loaded it?
Answer: The most surprising discovery from describe() was the extreme placeholder value of 9,999 in quantity_sold, as well as negative revenue numbers representing valid customer returns rather than errors.
"""

"""
Data Cleaning Pipeline for Sales Data
Lab 14 - ISM2411
"""

import pandas as pd
import numpy as np

# EXERCISE 1: Inspect dataset structure and identify data quality issues
print("--- Exercise 1: Inspect Dataset ---")
df = pd.read_csv("data/messy_sales.csv")

print("\nDataset Info:")
df.info()

print("\nMissing values count:")
print(df.isnull().sum())

print("\nFirst 5 rows:")
print(df.head())

"""
Identified Issues in messy_sales.csv:
1. Column headers have leading/trailing spaces and uppercase letters.
2. Missing values present in order_id, order_date, unit_price, and quantity_sold.
3. Incorrect data types: order_date is string/object, unit_price has '$' and ',' symbols.
4. Invalid dates like 'TBD' present in order_date.
5. Duplicate rows present.
6. Sentinel value '9999' present in quantity_sold.
"""

# EXERCISE 2: Standardize column names
print("\n--- Exercise 2: Standardize Column Names ---")
df.columns = df.columns.str.lower().str.replace(' ', '_')
print("Updated Columns:", list(df.columns))

# EXERCISE 3: Handle missing values
print("\n--- Exercise 3: Handle Missing Values ---")
print("Missing values per column:")
print(df.isnull().sum())
print("Shape before handling missing values:", df.shape)

# Essential identifier columns (order_id, order_date) cannot be imputed reliably, so drop rows missing essential identifiers
df = df.dropna(subset=['order_id', 'order_date'])

# Ensure unit_price is numeric before calculating mean to avoid TypeError during mean calculation
if df['unit_price'].dtype == object:
    df['unit_price'] = (
        df['unit_price']
        .astype(str)
        .str.replace('$', '', regex=False)
        .str.replace(',', '', regex=False)
    )
    df['unit_price'] = pd.to_numeric(df['unit_price'], errors='coerce')

# For numeric columns like unit_price or quantity_sold if missing, fill with column mean to preserve overall distribution
if df['unit_price'].isnull().sum() > 0:
    df['unit_price'] = df['unit_price'].fillna(df['unit_price'].mean())

if df['quantity_sold'].isnull().sum() > 0:
    df['quantity_sold'] = df['quantity_sold'].fillna(df['quantity_sold'].mean())

print("Shape after handling missing values:", df.shape)

# EXERCISE 4: Fix types
print("\n--- Exercise 4: Fix Types ---")

# Convert order_date to datetime, coercing invalid entries like 'TBD' to NaT
df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
print("Number of invalid dates coerced to NaT:", df['order_date'].isna().sum())

# Drop rows where order_date became NaT
df = df.dropna(subset=['order_date'])

# Ensure unit_price is float type
df['unit_price'] = df['unit_price'].astype(float)

# Cast quantity_sold to integer
df['quantity_sold'] = df['quantity_sold'].astype(int)

# Calculate revenue column rounded to 2 decimal places for financial accuracy
df['revenue'] = (df['unit_price'] * df['quantity_sold']).round(2)

print("\nUpdated Dtypes:")
print(df.dtypes)

# EXERCISE 5: Check and drop duplicates
print("\n--- Exercise 5: Drop Duplicates ---")
initial_rows = len(df)
df = df.drop_duplicates()
print(f"Removed {initial_rows - len(df)} duplicate rows.")
print("Shape after removing duplicates:", df.shape)

# EXERCISE 6: Summary statistics & filter sentinel values
print("\n--- Exercise 6: Summary Statistics & Sentinel Filter ---")
print("Summary statistics before filtering sentinel values:")
print(df.describe())

# Sentinel value filter: 9999 in quantity_sold represents an entry error
df = df[df['quantity_sold'] != 9999]

print("\nSummary statistics after filtering sentinel values:")
print(df.describe())

# EXERCISE 7: Export clean data and verify
print("\n--- Exercise 7: Save Clean Data & Verify ---")
output_path = "data/clean_sales.csv"
df.to_csv(output_path, index=False)
print(f"Cleaned dataset saved successfully to {output_path}")

# Verification re-read
df_verify = pd.read_csv(output_path, parse_dates=['order_date'])
print("\nVerification - Clean dataset info:")
df_verify.info()
print("\nFirst 5 rows of clean dataset:")
print(df_verify.head())
