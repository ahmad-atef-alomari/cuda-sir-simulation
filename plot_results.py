import pandas as pd
import matplotlib.pyplot as plt

files = ["sir_baseline.csv", "sir_quarantine.csv", "sir_vaccine_quarantine.csv"]

for fn in files:
    df = pd.read_csv(fn)
    plt.figure()
    plt.plot(df["step"], df["S"], label="S")
    plt.plot(df["step"], df["I"], label="I")
    plt.plot(df["step"], df["R"], label="R")
    plt.title(fn.replace(".csv",""))
    plt.xlabel("Step")
    plt.ylabel("Count")
    plt.legend()
    plt.show()
