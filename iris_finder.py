import pandas as pd
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
mydata = pd.read_csv("iris.csv")
X = mydata[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]
y = mydata[["Species"]]
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = KNeighborsClassifier(n_neighbors=3)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred)*100,2))
joblib.dump(model,"iris.pkl")
print("Training has completed and model is created")