import pandas as pd
import pickle

# Load saved model
model = pickle.load(open("intrusion_model.pkl", "rb"))

# Load test dataset
data = pd.read_csv("test.csv")

# Convert categorical columns (important!)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

for column in data.columns:
    if data[column].dtype == 'object':
        data[column] = le.fit_transform(data[column])

# Predict directly (NO drop class needed)
predictions = model.predict(data)

print("First 10 Predictions:")
print(predictions[:10])