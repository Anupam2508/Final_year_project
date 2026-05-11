import pandas as pd
import joblib

# sklearn modules
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# load dataset
data = pd.read_csv("xiot_sensor_dataset.csv")

# convert categorical columns except target column
X = pd.get_dummies(data.drop("risk", axis=1))

# target column
y = data["risk"]

# split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# train model
model.fit(X_train, y_train)

print("Model trained successfully")

# prediction
y_pred = model.predict(X_test)

# accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# report
print(classification_report(y_test, y_pred))




joblib.dump(model, "random_forest_model.pkl")
model = joblib.load("random_forest_model.pkl")
