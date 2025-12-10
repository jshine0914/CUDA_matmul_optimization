#include <stdio.h>
#include <random>
#include <cmath>
#include <fstream>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_fp16.h>

#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include "mma.h"
using namespace nvcuda;

#define FILE_A "A_2048_4096.bin"
#define FILE_B "B_4096_1024.bin"
#define FILE_C_1 "my_file_C_1.bin"
#define FILE_C_2 "my_file_C_2.bin"
#define FILE_C_3 "my_file_C_3.bin"
#define FILE_C_4 "my_file_C_4.bin"
#define FILE_C_5 "my_file_C_5.bin"
#define FILE_C_6 "my_file_C_6.bin"
#define FILE_C_7 "my_file_C_7.bin"

const char* FILE_C_LIST[7] = {
	FILE_C_1, FILE_C_2, FILE_C_3, FILE_C_4, FILE_C_5, FILE_C_6, FILE_C_7
};

bool read_matrix_bin(const char* filename, float*& matrix, int& rows, int& cols) {
	FILE* fp = fopen(filename, "rb");
	if (!fp) return false;
	fread(&rows, sizeof(int), 1, fp);
	fread(&cols, sizeof(int), 1, fp);
	matrix = new float[rows * cols];
	fread(matrix, sizeof(float), rows * cols, fp);
	fclose(fp);

	return true;
}

bool write_matrix_bin(const char* filename, float* matrix, int rows, int cols) {
	FILE* fp = fopen(filename, "wb");
	if (!fp) return false;

	fwrite(&rows, sizeof(int), 1, fp);
	fwrite(&cols, sizeof(int), 1, fp);
	fwrite(matrix, sizeof(float), rows * cols, fp);
	fclose(fp);

	return true;
}



bool compare_two_matrices(double* M_host, const char* str_host, float* M_device, const char* str_device, int n_rows, int n_cols) {
	double total_rel_error = 0.0;
	double max_rel_error = 0.0;
	int count = 0;

	int max_i = -1, max_j = -1;
	double max_ref = 0.0, max_val = 0.0;

	auto element_double = [&n_cols](double* M, int i, int j) {
		return *(M + i * n_cols + j);
		};

	auto element_float = [&n_cols](float* M, int i, int j) {
		return *(M + i * n_cols + j);
		};

	for (int i = 0; i < n_rows; i++) {
		for (int j = 0; j < n_cols; j++) {
			double ref = element_double(M_host, i, j);
			double val = static_cast<double>(element_float(M_device, i, j));

			double rel_error = fabs(ref - val) / fmax(fabs(ref), 1e-8);

			total_rel_error += rel_error;
			if (rel_error > max_rel_error) {
				max_rel_error = rel_error;
				max_i = i;
				max_j = j;
				max_ref = ref;
				max_val = val;
			}

			count++;
		}
	}

	double avg_rel_error = total_rel_error / count;
	printf("Average relative error = %.8e\n", avg_rel_error);
	printf("Maximum relative error = %.8e\n", max_rel_error);

	if (max_i >= 0 && max_j >= 0) {
		printf("At maximum error location: [%d][%d]\n", max_i, max_j);
		printf("%s[%d][%d] = %f\n", str_host, max_i, max_j, static_cast<float>(max_ref));
		printf("%s[%d][%d] = %f\n", str_device, max_i, max_j, static_cast<float>(max_val));
	}

	return true;
}

int hostmult_double(double* __restrict C, float* __restrict A, float* __restrict B, int Ay, int Ax, int Bx) {
	for (int i = 0; i < Ay; i++) {
		for (int j = 0; j < Bx; j++) {
			double sum = 0.0;

			for (int k = 0; k < Ax; k++) {
				sum += static_cast<double>(A[i * Ax + k]) * static_cast<double>(B[k * Bx + j]);
			}
			C[i * Bx + j] = sum;
		}
	}

	return 0;
}

__global__ void MM_DEVICE_GM(float* __restrict C, const float* __restrict A, const float* __restrict B, int Ay, int Ax, int Bx) {
	int tx = blockIdx.x * blockDim.x + threadIdx.x;
	int ty = blockIdx.y * blockDim.y + threadIdx.y;

	if (ty >= Ay || tx >= Bx) return;

	float csum = 0.0f;
	for (int k = 0; k < Ax; k++) {
		csum += A[ty * Ax + k] * B[k * Bx + tx];
	}

	C[ty * Bx + tx] = csum;
}

template<int TS> __global__ void MM_DEVICE_SM(float* __restrict C, float* __restrict A, float* __restrict B, int Ay, int Ax, int Bx) {
	__shared__ float Atile[TS][TS];
	__shared__ float Btile[TS][TS];

	int tx = threadIdx.x;
	int ty = threadIdx.y;
	int ocx = blockDim.x * blockIdx.x;
	int ocy = blockDim.y * blockIdx.y;

	int ax = tx;
	int ay = ocy + ty;
	int bx = ocx + tx;
	int by = ty;

	float csum = 0.0f;
	for (int t = 0; t < Ax / TS; t++) {
		Atile[ty][tx] = A[ay * Ax + ax];
		Btile[ty][tx] = B[by * Bx + bx];
		__syncthreads();

		for (int k = 0; k < TS; k++) {
			csum += Atile[ty][k] * Btile[k][tx];
		}
		__syncthreads();

		ax += TS;
		by += TS;
	}

	C[ay * Bx + bx] = csum;
}

template<int TS, int WPT, int RTS> __global__ void MM_DEVICE_SM_MWPT(float* __restrict C, float* __restrict A, float* __restrict B, int Ay, int Ax, int Bx) {
	__shared__ float Atile[TS][TS];
	__shared__ float Btile[TS][TS];

	float accum[WPT];
	for (int w = 0; w < WPT; w++) accum[w] = 0.0f;

	int ty = threadIdx.y;
	int tx = threadIdx.x;
	int ocy = WPT * blockDim.y * blockIdx.y;
	int ocx = blockDim.x * blockIdx.x;

	int ay = ocy + ty;
	int ax = tx;
	int by = ty;
	int bx = ocx + tx;

	for (int t = 0; t < Ax / TS; t++) {
		for (int w = 0; w < WPT; w++) {
			Atile[ty + w * RTS][tx] = A[(ay + w * RTS) * Ax + ax];
			Btile[ty + w * RTS][tx] = B[(by + w * RTS) * Bx + bx];
		}
		__syncthreads();

		for (int k = 0; k < TS; k++) {
			float tmp = Btile[k][tx];
			for (int w = 0; w < WPT; w++) {
				accum[w] += Atile[ty + w * RTS][k] * tmp;
			}
		}
		__syncthreads();

		ax += TS;
		by += TS;
	}

	for (int w = 0; w < WPT; w++) {
		C[(ay + w * RTS) * Bx + bx] = accum[w];
	}
}

__global__ void MM_DEVICE_TC_GM(float* __restrict C, const half* __restrict A, const half* __restrict B, int Ay, int Ax, int Bx) {
	int warp = (blockDim.x * blockIdx.x + threadIdx.x) / warpSize;

	int cx = warp % (Bx / 16);
	int cy = warp / (Bx / 16);

	int Atile_pos = cy * 16 * Ax;
	int Btile_pos = cx * 16;

	wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
	wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
	wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
	wmma::fill_fragment(c_frag, 0.0f);

	for (int k = 0; k < Ax / 16; k++) {
		wmma::load_matrix_sync(a_frag, &A[Atile_pos], Ax);
		wmma::load_matrix_sync(b_frag, &B[Btile_pos], Bx);
		wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
		Atile_pos += 16;
		Btile_pos += 16 * Bx;
	}
	
	wmma::store_matrix_sync(&C[(cy * Bx + cx) * 16], c_frag, Bx, wmma::mem_row_major);
}

void initialize_A_and_B_hf(float* A_flt, half* A_hf, int Ay, int Ax, float* B_flt, half* B_hf, int Bx) {
	for (int k = 0; k < Ay * Ax; k++) A_hf[k] = __float2half(A_flt[k]);
	for (int k = 0; k < Ax * Bx; k++) B_hf[k] = __float2half(B_flt[k]);
}

__global__ void MM_DEVICE_TC_SM(float* __restrict C, const half* __restrict A, const half* __restrict B, int Ay, int Ax, int Bx) {
	__shared__ half as[256];
	__shared__ half bs[8][256];

	if (blockDim.x != 256) return;

	int warp = (blockDim.x * blockIdx.x + threadIdx.x) / warpSize;

	int cx = warp % (Bx / 16);
	int cy = warp / (Bx / 16);

	int Atile_pos = cy * 16 * Ax;
	int Btile_pos = cx * 16;

	int wb = threadIdx.x / 32;
	int trw = threadIdx.x % 32;
	int txw = trw % 16;
	int tyw = trw / 16;

	int idx = threadIdx.x % 16;
	int idy = threadIdx.x / 16;

	wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
	wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
	wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
	wmma::fill_fragment(c_frag, 0.0f);

	for (int k = 0; k < Ax / 16; k++) {
		as[idy * 16 + idx] = A[Atile_pos + idy * Ax + idx];
		__syncthreads();

		for (int p = 0; p < 8; p++) {
			bs[wb][p * 32 + tyw * 16 + txw] = B[p * 2 * Bx + Btile_pos + tyw * Bx + txw];
		}
		__syncwarp();

		wmma::load_matrix_sync(a_frag, &as[0], 16);
		wmma::load_matrix_sync(b_frag, &bs[wb][0], 16);
		wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
		__syncthreads();

		Atile_pos += 16;
		Btile_pos += 16 * Bx;
	}

	wmma::store_matrix_sync(&C[(cy * Bx + cx) * 16], c_frag, Bx, wmma::mem_row_major);
}

void MM_DEVICE_CUBLAS_CC(float* d_C, float* d_A, float* d_B, int Ay, int Ax, int Bx, int repetitions, cudaEvent_t start, cudaEvent_t stop) {
	cublasHandle_t handle;
	cublasCreate(&handle);

	float alpha = 1.0f, beta = 0.0f;

	//warm up
	cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
		Bx, Ay, Ax,
		&alpha, d_B, Bx,
		d_A, Ax,
		&beta, d_C, Bx);
	cudaDeviceSynchronize();

	cudaEventRecord(start);

	for (int rep = 0; rep < repetitions; rep++) {
		cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
			Bx, Ay, Ax,
			&alpha, d_B, Bx,
			d_A, Ax,
			&beta, d_C, Bx);
	}

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);

	cublasDestroy(handle);
}



void MM_DEVICE_CUBLAS_TC(float* d_C, half* d_A_hf, half* d_B_hf, int Ay, int Ax, int Bx, int repetitions, cudaEvent_t start, cudaEvent_t stop) {
	cublasHandle_t handle;
	cublasCreate(&handle);

	float alpha = 1.0f, beta = 0.0f;

	//warm up
	cublasGemmEx(handle,
		CUBLAS_OP_N, CUBLAS_OP_N,
		Bx, Ay, Ax,
		&alpha,
		d_B_hf, CUDA_R_16F, Bx,
		d_A_hf, CUDA_R_16F, Ax,
		&beta,
		d_C, CUDA_R_32F, Bx,
		CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
	cudaDeviceSynchronize();

	cudaEventRecord(start);

	for (int rep = 0; rep < repetitions; rep++) {
		cublasGemmEx(handle,
			CUBLAS_OP_N, CUBLAS_OP_N,
			Bx, Ay, Ax,
			&alpha,
			d_B_hf, CUDA_R_16F, Bx,
			d_A_hf, CUDA_R_16F, Ax,
			&beta,
			d_C, CUDA_R_32F, Bx,
			CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
	}

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);

	cublasDestroy(handle);
}

int main() {
	float* h_A = nullptr;
	float* h_B = nullptr;
	int Ay, Ax, dummy, Bx;
	int repetitions = 100;

	if (!read_matrix_bin(FILE_A, h_A, Ay, Ax)) {
		fprintf(stderr, "Error: Failed to read A\n");
		return -1;
	}
	if (!read_matrix_bin(FILE_B, h_B, dummy, Bx)) {
		fprintf(stderr, "Error: Failed to read B\n");
		return -1;
	}

	double* h_C_host = new double[Ay * Bx];

	hostmult_double(h_C_host, h_A, h_B, Ay, Ax, Bx);

	float* d_A, * d_B, * d_C;
	cudaMalloc((void**)&d_A, Ay * Ax * sizeof(float));
	cudaMalloc((void**)&d_B, Ax * Bx * sizeof(float));
	cudaMalloc((void**)&d_C, Ay * Bx * sizeof(float));
	cudaMemcpy(d_A, h_A, Ay * Ax * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(d_B, h_B, Ax * Bx * sizeof(float), cudaMemcpyHostToDevice);

	half* h_A_hf = new half[Ay * Ax];
	half* h_B_hf = new half[Ax * Bx];
	initialize_A_and_B_hf(h_A, h_A_hf, Ay, Ax, h_B, h_B_hf, Bx);

	half* d_A_hf, * d_B_hf;
	cudaMalloc((void**)&d_A_hf, Ay * Ax * sizeof(half));
	cudaMalloc((void**)&d_B_hf, Ax * Bx * sizeof(half));
	cudaMemcpy(d_A_hf, h_A_hf, Ay * Ax * sizeof(half), cudaMemcpyHostToDevice);
	cudaMemcpy(d_B_hf, h_B_hf, Ax * Bx * sizeof(half), cudaMemcpyHostToDevice);


	for (int kernel_id = 0; kernel_id < 7; kernel_id++) {
		float* h_C_device = new float[Ay * Bx];
		cudaMemset(d_C, 0, Ay * Bx * sizeof(float));

		cudaEvent_t start, stop;
		cudaEventCreate(&start);
		cudaEventCreate(&stop);

		if (kernel_id == 0) {
			dim3 threads = { 32, 16, 1 };
			dim3 blocks = { (unsigned int)((Bx + 31) / 32), (unsigned int)((Ay + 15) / 16), 1 };

			//warm up
			MM_DEVICE_GM << < blocks, threads >> > (d_C, d_A, d_B, Ay, Ax, Bx);
			cudaDeviceSynchronize();

			printf("MM_DEVICE_GM\n");

			cudaEventRecord(start);
			for (int rep = 0; rep < repetitions; rep++) {
				MM_DEVICE_GM << < blocks, threads >> > (d_C, d_A, d_B, Ay, Ax, Bx);
			}
			cudaEventRecord(stop);
			cudaEventSynchronize(stop);
		}
		else if (kernel_id == 1) {
			dim3 threads = { 16, 16, 1 };
			dim3 blocks = { (unsigned int)((Bx + 15) / 16), (unsigned int)((Ay + 15) / 16), 1 };

			//warm up
			MM_DEVICE_SM<16> << < blocks, threads >> > (d_C, d_A, d_B, Ay, Ax, Bx);
			cudaDeviceSynchronize();

			printf("MM_DEVICE_SM\n");

			cudaEventRecord(start);
			for (int rep = 0; rep < repetitions; rep++) {
				MM_DEVICE_SM<16> << < blocks, threads >> > (d_C, d_A, d_B, Ay, Ax, Bx);
			}
			cudaEventRecord(stop);
			cudaEventSynchronize(stop);
		}
		else if (kernel_id == 2) {
			const int TS = 32;
			const int WPT = 8;
			const int RTS = 4;

			dim3 threads = { 32, 4, 1 };
			dim3 blocks = { (unsigned  int)(Bx / TS), (unsigned int)(Ay / (WPT * RTS)), 1 };

			//warm up
			MM_DEVICE_SM_MWPT<TS, WPT, RTS> << < blocks, threads >> > (d_C, d_A, d_B, Ay, Ax, Bx);
			cudaDeviceSynchronize();

			printf("MM_DEVICE_SM_MWPT\n");

			cudaEventRecord(start);
			for (int rep = 0; rep < repetitions; rep++) {
				MM_DEVICE_SM_MWPT<TS, WPT, RTS> << < blocks, threads >> > (d_C, d_A, d_B, Ay, Ax, Bx);
			}
			cudaEventRecord(stop);
			cudaEventSynchronize(stop);
		}
		else if (kernel_id == 3) {
			int threads = 256;
			int blocks = Ay * Bx / (8 * threads);

			//warm up
			MM_DEVICE_TC_GM << < blocks, threads >> > (d_C, d_A_hf, d_B_hf, Ay, Ax, Bx);
			cudaDeviceSynchronize();

			printf("MM_DEVICE_TC_GM\n");

			cudaEventRecord(start);
			for (int rep = 0; rep < repetitions; rep++) {
				MM_DEVICE_TC_GM << < blocks, threads >> > (d_C, d_A_hf, d_B_hf, Ay, Ax, Bx);
			}
			cudaEventRecord(stop);
			cudaEventSynchronize(stop);
		}
		else if (kernel_id == 4) {
			int threads = 256;
			int blocks = Ay * Bx / (8 * threads);

			//warm up
			MM_DEVICE_TC_SM << < blocks, threads >> > (d_C, d_A_hf, d_B_hf, Ay, Ax, Bx);
			cudaDeviceSynchronize();

			printf("MM_DEVICE_TC_SM\n");

			cudaEventRecord(start);
			for (int rep = 0; rep < repetitions; rep++) {
				MM_DEVICE_TC_SM << < blocks, threads >> > (d_C, d_A_hf, d_B_hf, Ay, Ax, Bx);
			}
			cudaEventRecord(stop);
			cudaEventSynchronize(stop);
		}
		else if (kernel_id == 5) {
			printf("MM_DEVICE_CUBLAS_CC\n");

			MM_DEVICE_CUBLAS_CC(d_C, d_A, d_B, Ay, Ax, Bx, repetitions, start, stop);
		}
		else if (kernel_id == 6) {
			printf("MM_DEVICE_CUBLAS_TC\n");

			MM_DEVICE_CUBLAS_TC(d_C, d_A_hf, d_B_hf, Ay, Ax, Bx, repetitions, start, stop);
		}

		float ms = 0.0f;
		cudaEventElapsedTime(&ms, start, stop);
		printf("Execution time: %f ms\n", ms / repetitions);

		cudaMemcpy(h_C_device, d_C, Ay * Bx * sizeof(float), cudaMemcpyDeviceToHost);
		compare_two_matrices(h_C_host, "CPU", h_C_device, "GPU", Ay, Bx);
		write_matrix_bin(FILE_C_LIST[kernel_id], h_C_device, Ay, Bx);

		cudaEventDestroy(start);
		cudaEventDestroy(stop);
		delete[] h_C_device;

		printf("-------------------------------------------------\n");
	}

	cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
	cudaFree(d_A_hf); cudaFree(d_B_hf);
	delete[] h_A; delete[] h_B; delete[] h_C_host;
	delete[] h_A_hf; delete[] h_B_hf;

	return 0;
}









