import joblib
model=joblib.load("iris.pkl")
getSepalLengthCm = float(input("Enter SepalLengthCm: "))
getSepalWidthCm = float(input("Enter SepalWidthCm: "))
getPetalLengthCm = float(input("Enter PetalLengthCm: "))
getPetalWidthCm = float(input("Enter PetalWidthCm: "))
print(model.predict([[getSepalLengthCm, getSepalWidthCm, getPetalLengthCm, getPetalWidthCm]]))