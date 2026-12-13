# CUDA Parallel SIR Simulation

Recovered C++/CUDA implementation of a grid-based susceptible/infected/recovered simulation with GPU and CPU scenario comparison, timing and CSV plots. Educational numerical simulation; not a validated epidemiological forecast.

## Setup
Use Linux or Colab with an NVIDIA GPU, a matching CUDA toolkit and nvcc. From a fresh working directory, compile the extracted original CUDA cells:
```bash
nvcc -O3 sir_cuda.cu -o sir_cuda
nvcc -O3 sir_cuda_full.cu -o sir_cuda_full
./sir_cuda_full
python plot_results.py
```
If supported, rerun `python benchmark_threads.py` for block-size comparisons. Original Colab commands targeted sm_75; choose architecture for your own GPU. The notebook also contains manually entered timing/resource examples; these have not been reproduced here and should not be presented as new measured benchmarks. Source files extracted verbatim from the notebook; display was replaced with print in the thread benchmark. CUDA was not compiled or benchmarked here.

## Recovered source
- `parallel.ipynb`: recovered from `parallel.ipynb`; 9 original cells, 18 output objects removed; 0 safety stops inserted.

## Provenance and verification
Source supplied by Ahmad Atef Hasan Alomari as a historical Colab notebook. This archive contains the recovered source, not a reimplementation. Notebook output objects (including images, names, voice/audio payloads, HTML and session metadata) were removed for privacy. Any public Gradio sharing option was changed to `share=False`. Original files remain unchanged in the private Library.

Historical code may contain exploratory cells, old package versions, hard-coded Colab paths and dependency assumptions. This is a source archive, not a verified turnkey application. No original dataset/checkpoints are bundled. Source and archive integrity were checked; full training and inference were not rerun. Review every cell before running; do not run all cells blindly. Only publish code and assets for which you have the required rights.
