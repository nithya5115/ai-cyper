import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Load datasets
train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")

combined = pd.concat([train_data, test_data])

le = LabelEncoder()
for column in combined.columns:
    if combined[column].dtype == 'object':
        combined[column] = le.fit_transform(combined[column])

train_data = combined[:len(train_data)]
test_data = combined[len(train_data):]

X_train = train_data.drop("class", axis=1)
y_train = train_data["class"]

model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("intrusion_model.pkl", "wb"))

print("Model Saved Successfully!")