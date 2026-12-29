import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Synthetic sample data, so the script runs without a dataset
rng = np.random.default_rng(0)
n = 200
df = pd.DataFrame({
    'Id': range(1, n + 1),
    'Area': rng.integers(600, 3000, n),
    'Location': rng.choice(['Urban', 'Suburban', 'Rural'], n),
    'Neighborhood': rng.choice(['A', 'B', 'C'], n),
    'Condition': rng.choice(['Good', 'Fair', 'Poor'], n)
})
df['Price'] = (
    df['Area'] * 100
    + df['Location'].map({'Urban': 80000, 'Suburban': 40000, 'Rural': 0})
    + df['Neighborhood'].map({'A': 30000, 'B': 15000, 'C': 0})
    + df['Condition'].map({'Good': 40000, 'Fair': 20000, 'Poor': 0})
    + rng.normal(0, 10000, n)
)

# 1. Convert text/categories into numbers (One-Hot Encoding)
df_encoded = pd.get_dummies(df, columns=['Location', 'Neighborhood', 'Condition'], drop_first=True)

# 2. Update X to include everything except the target 'Price' and 'Id'
X = df_encoded.drop(['Price', 'Id'], axis=1) 
y = df_encoded['Price']

# 3. Train on 80% of the data and predict the rest
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("R^2 score:", round(model.score(X_test, y_test), 3))

# --- Updated Plotting Section ---
plt.figure(figsize=(10, 6)) # Makes the graph bigger

# Your actual data points
plt.scatter(y_test, y_pred, alpha=0.5, color='royalblue', label='Model Predictions')

# --- This code creates the straight line ---
# It finds the lowest and highest prices to draw a perfect diagonal
max_val = max(max(y_test), max(y_pred))
min_val = min(min(y_test), min(y_pred))
plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', linewidth=2, label='Perfect Prediction (Goal)')
# ------------------------------------------

plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Actual vs Predicted House Prices')
plt.legend() # Shows what the dots and line mean
plt.grid(True, linestyle=':', alpha=0.6) # Adds a subtle grid
plt.show()

print("\nProject Completed Successfully!")
