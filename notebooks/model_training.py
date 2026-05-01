import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# Load final cleaned data
df = pd.read_csv("data/final_data.csv")
# Drop engineered column if present
if 'price_per_sqft' in df.columns:
    df = df.drop('price_per_sqft', axis=1)

print("Dataset Shape:", df.shape)
print(df.head())

#...Encoding location for better model performance
# Keep important columns including location
df = df[['location', 'total_sqft', 'bath', 'bhk', 'price']]

# Clean location column
df['location'] = df['location'].apply(lambda x: x.strip())

# Count location frequency
location_counts = df['location'].value_counts()

# Keep only locations with more than 10 properties
df['location'] = df['location'].apply(
    lambda x: x if location_counts[x] > 10 else 'other'
)

print("Total unique locations after grouping:", df['location'].nunique())

# One-hot encoding for location
df = pd.get_dummies(df, columns=['location'])

print("Shape after encoding:", df.shape)

#...Define X and Y 
# Features and target
X = df.drop('price', axis=1)
y = df['price']

# Train-Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)



#.....Linear Regression
# Linear Regression Model
lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("\nLinear Regression Results:")
print("R2 Score:", r2_score(y_test, y_pred_lr))
print("MAE:", mean_absolute_error(y_test, y_pred_lr))





#......Random Forest 
# Random Forest Model
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("\nRandom Forest Results:")
print("R2 Score:", r2_score(y_test, y_pred_rf))
print("MAE:", mean_absolute_error(y_test, y_pred_rf))



#...Saving the best model (Random Forest)
import joblib
joblib.dump(rf, "models/real_estate_model.pkl")

print("Model saved successfully.")


# Save feature column names
joblib.dump(X.columns, "models/model_columns.pkl")

print("Model and columns saved successfully.")