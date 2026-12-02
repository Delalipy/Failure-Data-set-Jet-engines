import pandas as pd
import matplotlib.pyplot as plt

cols = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
train = pd.read_csv("train_FD001.txt", sep=r"\s+", header=None, names=cols)
train["RUL"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]

print(train.shape)                     # rows and columns
print(train["unit"].nunique())         # should be 100 engines
print(train.describe().T[["mean", "std"]])  # sensors with std ≈ 0 don't change

# Plot every sensor for the first 5 engines
fig, axes = plt.subplots(7, 3, figsize=(15, 20))
for i, ax in enumerate(axes.flat):
    for u in range(1, 6):
        d = train[train["unit"] == u]
        ax.plot(d["cycle"], d[f"s{i+1}"])
    ax.set_title(f"s{i+1}")
plt.tight_layout()
plt.show()