from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd
import pickle 
# Load dataset
data = pd.read_csv("Student_Performance.csv")

# Convert Yes/No to 1/0
data["Extracurricular Activities"] = data["Extracurricular Activities"].map({
    "Yes": 1,
    "No": 0
})

# Features and target
X = data.drop("Performance Index", axis=1)
y = data["Performance Index"]

# Split data
xtrain, xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train model
model = LinearRegression()
model.fit(xtrain, ytrain)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully!")