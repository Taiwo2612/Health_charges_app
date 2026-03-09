import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

# Step 1: Load the dataset
df = pd.read_csv("insurance.csv")

# Step 2: One-hot encode categorical variables
X = pd.get_dummies(df.drop("charges", axis=1), drop_first=True)
y = df["charges"]

# Step 3: Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Train the Random Forest model
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Step 5: Save the trained model
joblib.dump(rf, "insurance_model.pkl")
print("✅ Model trained and saved as insurance_model.pkl")