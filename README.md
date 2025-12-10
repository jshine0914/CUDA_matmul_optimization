# CUDA Matrix Multiplication Optimization

This project implements several GPU optimization techniques for matrix multiplication using CUDA.

The optimizations include:

- Global memory coalescing
- Shared memory cache-blocking
- 1D blocktiling to compute multiple results per thread
- 2D blocktiling to increase arithmetic intensity


These techniques collectively improve performance and enable near-cuBLAS efficiency on NVIDIA GPUs.
