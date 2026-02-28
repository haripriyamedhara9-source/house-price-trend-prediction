import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Sample dataset
data = {
    'area': [1000, 1500, 1800, 2400, 3000, 3500],
    'bedrooms': [2, 3, 3, 4, 4, 5],
    'bathrooms': [1, 2, 2, 3, 3, 4],
    'price': [2000000, 3000000, 3500000, 4500000, 5500000, 6500000]
}

df = pd.DataFrame(data)

X = df[['area', 'bedrooms', 'bathrooms']]
y = df['price']

model = LinearRegression()
model.fit(X, y)

# Save model
with open("house_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully!")