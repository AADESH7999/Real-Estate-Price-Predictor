import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/bengaluru_house_prices.csv")

print("Initial Shape:", df.shape)

# Drop unnecessary columns
if 'area_type' in df.columns:
    df = df.drop(['area_type', 'society', 'balcony', 'availability'], axis=1)

print("After Dropping Columns:", df.shape)

# Drop missing values
df = df.dropna()

print("After Dropping Missing Values:", df.shape)

# Convert 'total_sqft' to numeric
def convert_sqft(x):
    try:
        if '-' in str(x):
            nums = x.split('-')
            return (float(nums[0]) + float(nums[1])) / 2
        return float(x)
    except:
        return None

df['total_sqft'] = df['total_sqft'].apply(convert_sqft)
df = df.dropna()

# Convert 'size' (like 2 BHK) into integer
df['bhk'] = df['size'].apply(lambda x: int(x.split(' ')[0]))
df = df.drop(['size'], axis=1)

print("Final Shape After Cleaning:", df.shape)

# Save cleaned dataset
df.to_csv("data/cleaned_data.csv", index=False)

print("Cleaned dataset saved successfully.")