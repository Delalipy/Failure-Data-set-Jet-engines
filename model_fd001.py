import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

cols = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
train = pd.read_csv("train_FD001.txt", sep=r"\s+", header=None, names=cols)
test  = pd.read_csv("test_FD001.txt",  sep=r"\s+", header=None, names=cols)
true_rul = pd.read_csv("RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"])

# Target: remaining life, capped at 125 (early life all looks "healthy")
train["RUL"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
train["RUL"] = train["RUL"].clip(upper=125)

features = ["s2","s3","s4","s7","s8","s9","s11","s12","s13","s14","s15","s17","s20","s21"]

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(train[features], train["RUL"])

# Predict using each test engine's LAST recorded cycle
last = test.groupby("unit").last().reset_index()
pred = model.predict(last[features])

rmse = np.sqrt(mean_squared_error(true_rul["RUL"], pred))
print(f"Test RMSE: {rmse:.2f} cycles")

