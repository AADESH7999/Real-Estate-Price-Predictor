import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned data
df = pd.read_csv("data/cleaned_data.csv")

print("Dataset Shape:", df.shape)

# Basic statistics
print("\nStatistical Summary:")
print(df.describe())

# Price distribution
plt.figure()
plt.hist(df['price'], bins=50)
plt.title("Price Distribution")
plt.xlabel("Price (Lakhs)")
plt.ylabel("Count")
plt.show()

# BHK vs Price
plt.figure()
plt.scatter(df['bhk'], df['price'])
plt.title("BHK vs Price")
plt.xlabel("BHK")
plt.ylabel("Price")
plt.show()

# Price per sqft
df['price_per_sqft'] = (df['price'] * 100000) / df['total_sqft']

plt.figure()
plt.hist(df['price_per_sqft'], bins=50)
plt.title("Price per Sqft Distribution")
plt.xlabel("Price per Sqft")
plt.ylabel("Count")
plt.show()

# Remove extreme price_per_sqft values (logical threshold)
df = df[(df['price_per_sqft'] < 30000) & (df['price_per_sqft'] > 1000)]

print("After logical price_per_sqft filtering:", df.shape)

plt.figure()
plt.hist(df['price_per_sqft'], bins=50)
plt.title("Price per Sqft After Proper Cleaning")
plt.xlabel("Price per Sqft")
plt.ylabel("Count")
plt.show()

# Remove unrealistic BHK values
df = df[df['bhk'] <= 10]

print("After removing BHK outliers:", df.shape)

plt.figure()
plt.scatter(df['bhk'], df['price'])
plt.title("BHK vs Price After Cleaning")
plt.xlabel("BHK")
plt.ylabel("Price")
plt.show()

# Remove extreme price per sqft outliers
df = df[df['price_per_sqft'] < df['price_per_sqft'].quantile(0.99)]

print("After removing extreme outliers:", df.shape)

plt.figure()
plt.hist(df['price_per_sqft'], bins=50)
plt.title("Price per Sqft After Outlier Removal")
plt.xlabel("Price per Sqft")
plt.ylabel("Count")
plt.show()

# Save refined dataset
df.to_csv("data/final_data.csv", index=False)

print("Final dataset saved successfully.")