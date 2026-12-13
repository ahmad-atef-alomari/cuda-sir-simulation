import subprocess
import pandas as pd
import re

thread_list = [128, 256, 512, 1024]
results = []

for t in thread_list:
    print(f"Running with {t} threads per block...")
    proc = subprocess.run(
        ["./sir_cuda_full", str(t)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    output = proc.stdout

    # استخراج GPU time و Speedup
    gpu_times = re.findall(r"GPU time:\s+([\d.]+)\s+ms", output)
    speedups = re.findall(r"Speedup:\s+([\d.]+)x", output)

    if gpu_times:
        avg_gpu = sum(float(x) for x in gpu_times) / len(gpu_times)
        avg_speedup = sum(float(x) for x in speedups) / len(speedups)
        results.append({
            "Threads per block": t,
            "Avg GPU time (ms)": avg_gpu,
            "Avg Speedup (×)": avg_speedup
        })

df = pd.DataFrame(results)

df["Avg GPU time (ms)"] = df["Avg GPU time (ms)"].map(lambda x: f"{x:.3f}")
df["Avg Speedup (×)"] = df["Avg Speedup (×)"].map(lambda x: f"{x:.2f}×")

print("\n=== Auto Benchmark Results ===")
print(df.to_string(index=False))
