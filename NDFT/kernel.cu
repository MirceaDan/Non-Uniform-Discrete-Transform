#include <math.h>
#include<io.h>
#include <iostream>
#include <stdlib.h>
#include<complex>
#include<fstream>
#include<memory>
#include<iterator>
#include<vector>
#include<string>
#include<iomanip>
#include<stdio.h>
#include<Windows.h>
#include<device_functions.h>
#include "cuda_runtime.h"
#include "cuda.h"
#include "device_launch_parameters.h"
#include<cuda_runtime_api.h>
#include<thread>

#define PI 3.14159265358979323846
#define MF 100000

#define kdata_slice10F "D:/Brasov/kdata_slice10"
#define reverseF "D:/Brasov/reverse"
#define checkpointF "D:/Brasov/PreDft/checkpoint"
#define kdata_slice10A "E:/Brasov/kdata_slice10"
#define reverseA "E:/Brasov/reverseSLI"
#define checkpointA "E:/Brasov/PreDft/checkpointSLI"

__constant__ float sumX2[1];
__constant__ float sumY2[1];

char* getOsName()
{
#ifdef _WIN32
	return "Windows 32-bit";
#elif _WIN64
	return "Windows 64-bit";
#elif __unix || __unix__
	return "Unix";
#elif __APPLE__ || __MACH__
	return "Mac OSX";
#elif __linux__
	return "Linux";
#elif __FreeBSD__
	return "FreeBSD";
#else
	return "Other";
#endif
}

char* getDeviceName()
{
	cudaDeviceProp prop;
	cudaGetDeviceProperties(&prop, 0);
	int gpuCount;
	cudaGetDeviceCount(&gpuCount);
	if (strcmp(prop.name, "Quadro M2000M") == 0 && gpuCount == 1)
	{
		return "Fujitsu";
	}
	else if (strcmp(prop.name, "GeForce GTX 780M") == 0 && gpuCount == 1)
	{
		return "ASUS";
	}
	else if (strcmp(prop.name, "GeForce GTX 880M") == 0 && gpuCount == 2)
	{
		return "Alienware";
	}
	else {
		return "Other";
	}
}

char* getFilePath(char* deviceName, char* pathDescription)
{
	if (strcmp(deviceName, "Fujitsu") == 0 || strcmp(deviceName, "ASUS") == 0)
	{
		if (strcmp(pathDescription, "kdata_slice10") == 0)
		{
			return kdata_slice10F;
		}
		else if (strcmp(pathDescription, "reverse") == 0)
		{
			return reverseF;
		}
		else if (strcmp(pathDescription, "checkpoint") == 0)
		{
			return checkpointF;
		}
	}
	else if (strcmp(deviceName, "Alienware") == 0)
	{
		if (strcmp(pathDescription, "kdata_slice10") == 0)
		{
			return kdata_slice10A;
		}
		else if (strcmp(pathDescription, "reverse") == 0)
		{
			return reverseA;
		}
		else if (strcmp(pathDescription, "checkpoint") == 0)
		{
			return checkpointA;
		}
	}
}

#pragma region DFT
//https://www.daniweb.com/programming/software-development/threads/352788/help-2d-dft

#pragma region DFT Advanced
void ComputeSum(int *sumX, int *sumY, int u, int v, int x, int y, int M, int N, float* input_real, float* inpt_imag)
{
	int two = -2;
	int pozition = N*x + y;
	double factor = two * PI *(u * x / M + v*y / N);
	double cos_factor = cos(factor);
	double sin_factor = sin(factor);

	(*sumX) += ((input_real[pozition] * cos_factor) - (inpt_imag[pozition] * sin_factor));
	(*sumY) += ((input_real[pozition] * sin_factor) + (inpt_imag[pozition] * cos_factor));
}

void DftFwdExperimental(float* input_real, float* inpt_imag, float* output_real, float* output_imag, int M, int N)
{
	//http://paulbourke.net/miscellaneous/dft/
	int sumX = 0, sumY = 0;
	int sumX2 = 0, sumY2 = 0;
	long start, end;
	int u = M - 1, v = N - 1, x = M - 1, y = N - 1;
	do {
		v = N - 1;
		do {
			x = M - 1;
			start = GetTickCount();
			do {
				y = N - 1;
				do {
					ComputeSum(&sumX, &sumY, u, v, x, y, M, N, input_real, inpt_imag);
					ComputeSum(&sumX, &sumY, u, v, x, y - 1, M, N, input_real, inpt_imag);
					ComputeSum(&sumX, &sumY, u, v, x, y - 2, M, N, input_real, inpt_imag);
					ComputeSum(&sumX, &sumY, u, v, x, y - 3, M, N, input_real, inpt_imag);
					ComputeSum(&sumX, &sumY, u, v, x, y - 4, M, N, input_real, inpt_imag);
					ComputeSum(&sumX, &sumY, u, v, x, y - 5, M, N, input_real, inpt_imag);
					ComputeSum(&sumX, &sumY, u, v, x, y - 6, M, N, input_real, inpt_imag);
					ComputeSum(&sumX, &sumY, u, v, x, y - 7, M, N, input_real, inpt_imag);
					ComputeSum(&sumX, &sumY, u, v, x, y - 8, M, N, input_real, inpt_imag);
					ComputeSum(&sumX, &sumY, u, v, x, y - 9, M, N, input_real, inpt_imag);
					y -= 10;
				} while (y / 10 >0);
				do {
					ComputeSum(&sumX, &sumY, u, v, x, y, M, N, input_real, inpt_imag);
					y--;
				} while (y > -1);

				sumX2 += sumX;
				sumY2 += sumY;
				sumX = 0, sumY = 0;
				x--;
			} while (x > -1);

			output_real[N*u + v] = sumX2 / (M * N);
			output_imag[N*u + v] = sumY2 / (M * N);
			sumX2 = 0, sumY2 = 0;
			v--;
			end = GetTickCount();
			long executionTime = end - start;
			std::cout << "Execution time advanced DFT for 1 element: " << executionTime / 1000 / 60 << " minutes " << executionTime / 1000 % 60 << " seconds " << executionTime % 1000 << " miliseconds.\n";
			break;
		} while (v > -1);

		break;
		u--;
	} while (u > -1);
}
#pragma endregion DFT Advanced

void DftFwd(float* input_real, float* inpt_imag, float* output_real, float* output_imag, int M, int N)
{
	//http://paulbourke.net/miscellaneous/dft/
	float sumX = 0, sumY = 0;
	float sumX2 = 0, sumY2 = 0;
	for (int u = 0; u < M; u++)
	{
		for (int v = 0; v < N; v++)
		{
			for (int x = 0; x < M; x++)
			{
				for (int y = 0; y < N; y++)
				{
					int two = -2;
					int pozition = N*x + y;
					float factor = two * PI *(u * x / M + v*y / N);
					float cos_factor = cos(factor);
					float sin_factor = sin(factor);

					sumX += ((input_real[pozition] * cos_factor) - (inpt_imag[pozition] * sin_factor));
					sumY += ((input_real[pozition] * sin_factor) + (inpt_imag[pozition] * cos_factor));
				}
				sumX2 += sumX;
				sumY2 += sumY;
				sumX = 0, sumY = 0;
			}
			output_real[N*u + v] = sumX2 / (M * N);
			output_imag[N*u + v] = sumY2 / (M * N);
			sumX2 = 0, sumY2 = 0;
		}
	}
}

void DftRwd(float* input_real, float* input_imag, float* output_real, float* output_imag, int M, int N)
{
	int sumX = 0, sumY = 0;
	int sumX2 = 0, sumY2 = 0;
	for (int x = 0; x < M; x++)
	{
		for (int y = 0; y < N; y++)
		{
			for (int u = 0; u < M; u++)
			{
				for (int v = 0; v < N; v++)
				{
					int two = 2;
					float factor = two * PI * (u * x / M + v*y / N);
					float cos_factor = cos(factor);
					float sin_factor = sin(factor);

					sumX += ((input_real[N*u + v] * cos_factor) - (input_imag[N*u + v] * sin_factor));
					sumY += ((input_real[N*u + v] * sin_factor) + (input_imag[N*u + v] * cos_factor));
				}
				sumX2 += sumX;
				sumY2 += sumY;
				sumX = 0, sumY = 0;
			}

			output_real[N*x + y] = sumX2;
			output_imag[N*x + y] = sumY2;
			sumX2 = 0, sumY2 = 0;
		}
	}
}

void DftRwd(int* input, float* output_real, float*output_imag, int M, int N)
{
	float sumX = 0, sumY = 0;
	float sumX2 = 0, sumY2 = 0;
	for (int x = 0; x < M; x++)
	{
		for (int y = 0; y < N; y++)
		{
			for (int u = 0; u < M; u++)
			{
				for (int v = 0; v < N; v++)
				{
					int two = -2;
					float factor = two * PI * (u * x / M + v*y / N);
					float cos_factor = cos(factor);
					float sin_factor = sin(factor);

					sumX += input[N*u + v] * cos_factor;
					sumY += input[N*u + v] * sin_factor;
				}
				sumX2 += sumX;
				sumY2 += sumY;
				sumX = 0, sumY = 0;
			}

			output_real[N*x + y] = sumX2 / (M*N);
			output_imag[N*x + y] = sumY2 / (M*N);
			sumX2 = 0, sumY2 = 0;
		}
	}
}

__global__ void CudaDftFwd(float* input_real, float* input_imag, float* dreal_output, float* dimaginary_output, int M, int N, int gpuIndex, int gpuCount)
{
	int threadIndex = blockIdx.x*blockDim.x + threadIdx.x;
	threadIndex = threadIndex + gpuIndex * (M*N) / gpuCount;
	int u = threadIndex / N;
	int v = threadIndex % N;
	if (threadIndex < M*N)
	{

		float sumX = 0.0, sumX2 = 0.0, sumY = 0.0, sumY2 = 0.0;
		for (int x = 0; x < M; x++)
		{
			for (int y = 0; y < N; y++)
			{
				int two = -2;
				float factor = two * PI * ((u * x) / M + (v*y) / N);
				float cos_factor = cos(factor);
				float sin_factor = sin(factor);
				sumX += ((input_real[N*x + y] * cos_factor) - (input_imag[N*x + y] * sin_factor));
				sumY += ((input_real[N*x + y] * sin_factor) + (input_imag[N*x + y] * cos_factor));
			}

			sumX2 += sumX;
			sumY2 += sumY;
			sumX = 0, sumY = 0;
		}
		dreal_output[N*u + v] = sumX2 / (M*N);
		dimaginary_output[N*u + v] = sumY2 / (M*N);
		sumX2 = 0.0, sumY2 = 0.0;
	}
}

__global__ void CudaDftFwdSimplified(float* input_real, float* input_imag, int u, int v, int start, int finish, int M, int N, float* sumX2C, float* sumY2C)
{
	int x = blockIdx.x*blockDim.x + threadIdx.x;
	if (x >= start && x < finish && x < M)
	{
		float sumX = 0, sumY = 0;
		for (int y = 0; y < N; y++)
		{
			int two = -2;
			int pozition = N*x + y;
			float factor = two * PI *(u * x / M + v*y / N);
			float cos_factor = cos(factor);
			float sin_factor = sin(factor);

			sumX += ((input_real[pozition] * cos_factor) - (input_imag[pozition] * sin_factor));
			sumY += ((input_real[pozition] * sin_factor) + (input_imag[pozition] * cos_factor));
		}

		sumX2C[0] += sumX;
		sumY2C[0] += sumY;
	}
}

__global__ void CudaDftRwd(float* input_real, float* input_imag, float* output_real, float* output_imag, int M, int N, int gpuIndex, int gpuCount)
{
	int threadIndex = blockIdx.x*blockDim.x + threadIdx.x;
	threadIndex = threadIndex + gpuIndex * (M*N) / gpuCount;
	int x = threadIndex / N;
	int y = threadIndex % N;
	float sumX = 0, sumX2 = 0, sumY = 0, sumY2 = 0;

	if (threadIndex < M*N)
	{
		for (int u = 0; u < M; u++)
		{
			for (int v = 0; v < N; v++)
			{
				int two = 2;
				float factor = two * PI * (u * x / M + v*y / N);
				float cos_factor = cos(factor);
				float sin_factor = sin(factor);

				sumX += ((input_real[N*u + v] * cos_factor) - (input_imag[N*u + v] * sin_factor));
				sumY += ((input_real[N*u + v] * sin_factor) + (input_imag[N*u + v] * cos_factor));
			}

			sumX2 += sumX;
			sumY2 += sumY;
			sumX = 0, sumY = 0;
		}

		output_real[N*x + y] = sumX2;
		output_imag[N*x + y] = sumY2;
		sumX2 = 0, sumY2 = 0;
	}
}

__global__ void CudaDftRwdSimplified(float* input_real, float* input_imag, int x, int y, int start, int finish, int M, int N, float* sumX2C, float* sumY2C)
{
	int u = blockIdx.x*blockDim.x + threadIdx.x;
	if (u >= start && u < finish && u < M*N)
	{
		float sumX = 0, sumY = 0;
		for (int v = 0; v < N; v++)
		{
			int two = 2;
			int pozition = N*u + v;
			float factor = two * PI * (u * x / M + v*y / N);
			float cos_factor = cos(factor);
			float sin_factor = sin(factor);

			sumX += ((input_real[pozition] * cos_factor) - (input_imag[pozition] * sin_factor));
			sumY += ((input_real[pozition] * sin_factor) + (input_imag[pozition] * cos_factor));
		}

		sumX2C[0] += sumX;
		sumY2C[0] += sumY;
	}
}
#pragma endregion DFT

#pragma region NDFT
void NdftFwd(float* input_real, float* input_imag, float* output_real, float* output_imag, int M, int N)
{
	float sumX = 0, sumY = 0;
	float sumX2 = 0, sumY2 = 0;
	for (int i = 0; i < M; i++)
	{
		for (int j = 0; j < N; j++)
		{
			for (int u = 0; u < M; u++)
			{
				for (int v = 0; v < N; v++)
				{
					float two = -2.00;
					float factor = two*PI*(u*i / M + v*j / N);
					float cos_factor = cos(factor);
					float sin_factor = sin(factor);

					sumX += ((input_real[N*u + v] * cos_factor) - (input_imag[N*u + v] * sin_factor));
					sumY += ((input_real[N*u + v] * sin_factor) + (input_imag[N*u + v] * cos_factor));
				}

				sumX2 += sumX;
				sumY2 += sumY;
				sumX = 0, sumY = 0;
			}

			output_real[N*i + j] += sumX2;
			output_imag[N*i + j] += sumY2;
			sumX2 = 0, sumY2 = 0;
		}
	}
}

void NdftBwd(float* input_real, float* input_imag, float* output_real, float* output_imag, int M, int N)
{
	float sumX = 0, sumY = 0;
	float sumX2 = 0, sumY2 = 0;
	for (int i = 0; i < M; i++)
	{
		for (int j = 0; j < N; j++)
		{
			for (int u = 0; u < M; u++)
			{
				for (int v = 0; v < N; v++)
				{
					int two = 2;
					float factor = two*PI*(u*i / M + v*j / N);
					float cos_factor = cos(factor);
					float sin_factor = sin(factor);

					sumX += ((input_real[N*u + v] * cos_factor) - (input_imag[N*u + v] * sin_factor));
					sumY += ((input_real[N*u + v] * sin_factor) + (input_imag[N*u + v] * cos_factor));
				}

				sumX2 += sumX;
				sumY2 += sumY;
				sumX = 0, sumY = 0;
			}

			output_real[N*i + j] += sumX2 / (M*N);
			output_imag[N*i + j] += sumY2 / (M*N);
			sumX2 = 0, sumY2 = 0;
		}
	}
}

__global__ void CudaNdftFwd(float* input_real, float* input_imag, float* output_real, float* output_imag, int M, int N, int gpuIndex, int gpuCount)
{
	int threadIndex = blockIdx.x*blockDim.x + threadIdx.x;
	threadIndex = threadIndex + gpuIndex * (M*N) / gpuCount;
	int u = threadIndex / N;
	int v = threadIndex % N;
	if (threadIndex < M*N)
	{

		float sumX = 0.0;
		float sumX2 = 0.0;
		float sumY = 0.0;
		float sumY2 = 0.0;
		int x = 0;
		for (x = 0; x < M; x++)
		{
			int y = 0;
			for (y = 0; y < N; y++)
			{
				int two = -2;
				float factor = two * PI * ((u * x) / M + (v*y) / N);//original
				float cos_factor = cos(factor);
				float sin_factor = sin(factor);
				sumX += ((input_real[N*x + y] * cos_factor) - (input_imag[N*x + y] * sin_factor));
				sumY += ((input_real[N*x + y] * sin_factor) + (input_imag[N*x + y] * cos_factor));
			}

			sumX2 += sumX;
			sumY2 += sumY;
			sumX = 0, sumY = 0;
		}
		output_real[N*u + v] = sumX2;
		output_imag[N*u + v] = sumY2;
		sumX2 = 0, sumY2 = 0;
	}
}

__global__ void CudaNdftFwdSimplified(float* input_real, float* input_imag, int i, int j, int start, int finish, int M, int N, float* sumX2C, float* sumY2C)
{
	int u = blockIdx.x*blockDim.x + threadIdx.x;
	if (u >= start && u < finish && u < M)
	{
		float sumX = 0, sumY = 0;
		for (int v = 0; v < N; v++)
		{
			int two = -2;;
			float factor = two*PI*(u*i / M + v*j / N);
			float cos_factor = cos(factor);
			float sin_factor = sin(factor);

			sumX += ((input_real[N*u + v] * cos_factor) - (input_imag[N*u + v] * sin_factor));
			sumY += ((input_real[N*u + v] * sin_factor) + (input_imag[N*u + v] * cos_factor));
		}

		sumX2C[0] += sumX;
		sumY2C[0] += sumY;
	}
}

__global__ void CudaNdftBwd(float* input_real, float* input_imag, float* output_real, float* output_imag, int M, int N, int gpuIndex, int gpuCount)
{
	int threadIndex = blockIdx.x*blockDim.x + threadIdx.x;
	threadIndex = threadIndex + gpuIndex * (M*N) / gpuCount;
	int i = threadIndex / N;
	int j = threadIndex % N;
	float sumX = 0, sumX2 = 0, sumY = 0, sumY2 = 0;
	if (threadIndex < M*N)
	{
		for (int u = 0; u < M; u++)
		{
			for (int v = 0; v < N; v++)
			{
				int two = 2;
				float factor = two*PI*(u*i / M + v*j / N);
				float cos_factor = cos(factor);
				float sin_factor = sin(factor);

				sumX += ((input_real[N*u + v] * cos_factor) - (input_imag[N*u + v] * sin_factor));
				sumY += ((input_real[N*u + v] * sin_factor) + (input_imag[N*u + v] * cos_factor));
			}

			sumX2 += sumX / M*N;
			sumY2 += sumY / M*N;
			sumX = 0, sumY = 0;
		}

		output_real[N*i + j] += sumX2 / (M*N);
		output_imag[N*i + j] += sumY2 / (M*N);
		sumX2 = 0, sumY2 = 0;
	}
}

__global__ void CudaNdftBwdSimplified(float* input_real, float* input_imag, int i, int j, int start, int finish, int M, int N, float* sumX2C, float* sumY2C)
{
	int u = blockIdx.x*blockDim.x + threadIdx.x;
	if (u > start && u < finish && u < M)
	{
		float sumX = 0, sumY = 0;
		for (int v = 0; v < N; v++)
		{
			int two = 2;
			float factor = two*PI*(u*i / M + v*j / N);
			float cos_factor = cos(factor);
			float sin_factor = sin(factor);

			sumX += ((input_real[N*u + v] * cos_factor) - (input_imag[N*u + v] * sin_factor));
			sumY += ((input_real[N*u + v] * sin_factor) + (input_imag[N*u + v] * cos_factor));
		}

		sumX2C[0] += sumX;
		sumY2C[0] += sumY;
	}
}
#pragma endregion NDFT

void MirrorImage(float* real, float* imag, float* realDFT, float* imaginaryDFT, int M, int N)
{
	int index = 0;
	for (int i = M - 1; i >= 0; i--)
	{
		int j = N - 1;
		for (; j >= 0; j--)
		{
			realDFT[index] = real[N*i + j];
			imaginaryDFT[index] = imag[N*i + j];
			index++;
		}

		j++;
		for (; j < N; j++)
		{
			realDFT[index] = real[N*i + j];
			imaginaryDFT[index] = imag[N*i + j];
			index++;
		}
	}

	for (int i = 0; i < M; i++)
	{
		int j = N - 1;
		for (; j >= 0; j--)
		{
			realDFT[index] = real[N*i + j];
			imaginaryDFT[index] = imag[N*i + j];
			index++;
		}

		j++;
		for (; j < N; j++)
		{
			realDFT[index] = real[N*i + j];
			imaginaryDFT[index] = imag[N*i + j];
			index++;
		}
	}
	real = realDFT;
	imag = imaginaryDFT;
}

void Save(float* real, float* imag, int M, int N, char* fileName)
{
	//write data for checkpoint operation
	FILE * fp = fopen(fileName, "wb");
	for (int i = 0; i < N*M; i++)
	{
		fwrite(new std::complex<float>(real[i], imag[i]), 1, sizeof(std::complex<float>), fp);
	}

	fclose(fp);
}

//https://stackoverflow.com/questions/7648549/allocate-memory-with-cudamalloc
void CudaNdft(float *real, float *imaginary, float *real_output, float *imaginary_output, int M, int N, bool sense, int deviceCount, int gpuIndex = 0) {
	float *dreal, *dimaginary, *dreal_output, *dimaginary_output;
	int dM, dN;

	cudaDeviceProp prop;
	cudaGetDeviceProperties(&prop, 0);

	cudaSetDevice(0);
	cudaError err = cudaGetLastError();

	//zero-out results
	for (int i = 0; i < M*N; i++)
	{
		real_output[i] = 0;
		imaginary_output[i] = 0;
	}

	cudaSetDevice(gpuIndex);

	cudaMalloc((void**)&dreal, M*N * sizeof(float));
	err = cudaGetLastError();
	if (cudaSuccess != err)
	{
		fprintf(stderr, "cudaCheckError() failed at %s", cudaGetErrorString(err));
	}

	cudaMalloc((void**)&dimaginary, N*M * sizeof(float));
	if (cudaSuccess != err)
	{
		fprintf(stderr, "cudaCheckError() failed at %s", cudaGetErrorString(err));
	}

	cudaMalloc((void**)&dreal_output, N*M * sizeof(float));
	err = cudaGetLastError();
	if (cudaSuccess != err)
	{
		fprintf(stderr, "cudaCheckError() failed at %s", cudaGetErrorString(err));
	}

	cudaMalloc((void**)&dimaginary_output, M*N * sizeof(float));
	err = cudaGetLastError();
	if (cudaSuccess != err)
	{
		fprintf(stderr, "cudaCheckError() failed at %s", cudaGetErrorString(err));
	}

	cudaMemcpy(dreal, real, M*N * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(dimaginary, imaginary, M*N * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(dreal_output, real_output, M*N * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(dimaginary_output, imaginary_output, M*N * sizeof(float), cudaMemcpyHostToDevice);


	// declare the number of blocks per grid and the number of threads per block
	// use 1 to 512 threads per block
	dim3 threadsPerBlock(N, N);
	dim3 blocksPerGrid(1, 1);
	if (M*N / 128 > 1)
	{
		threadsPerBlock = 128;
		if (deviceCount > 1)
		{
			blocksPerGrid = ceil(double(M*N - M*N / deviceCount) / threadsPerBlock.x);
		}
		else {
			blocksPerGrid = ceil(double(M*N / deviceCount) / threadsPerBlock.x);
		}
	}
	else
	{
		threadsPerBlock = 128;
		blocksPerGrid = ceil(double(M*N / deviceCount) / threadsPerBlock.x);
	}

	bool WDDMEnabled = prop.kernelExecTimeoutEnabled;
	int gpuCount;
	cudaGetDeviceCount(&gpuCount);
	if (!WDDMEnabled)
	//if(false)
	{
		if (sense)
		{
			CudaNdftBwd << < blocksPerGrid, threadsPerBlock >> > (dreal, dimaginary, dreal_output, dimaginary_output, M, N, gpuIndex, gpuCount);
			if (cudaSuccess != cudaGetLastError())
			{
				printf("Error!%s\n", cudaGetLastError());
			}
		}
		else
		{
			CudaNdftFwd << < blocksPerGrid, threadsPerBlock >> > (dreal, dimaginary, dreal_output, dimaginary_output, M, N, gpuIndex, gpuCount);
			if (cudaSuccess != cudaGetLastError())
			{
				printf("Error!%s\n", cudaGetLastError());
			}
		}

		long start, end;
		start = GetTickCount();

		cudaDeviceSynchronize();

		end = GetTickCount();
		long executionTime = end - start;
		std::cout << "Execution time: " << executionTime / 1000 / 60 << " minutes " << executionTime / 1000 % 60 << " seconds " << executionTime % 1000 << " miliseconds.\n";
	}
	else
	{
		blocksPerGrid.x = ceil(double(M) / double(threadsPerBlock.x));
		int segmentSize = 5;
		float *constantMemoryAddressX2;
		float *constantMemoryAddressY2;
		cudaMallocHost((void**)&sumX2, sizeof(float), cudaHostAllocWriteCombined);
		cudaMallocHost((void**)&sumY2, sizeof(float), cudaHostAllocWriteCombined);
		cudaGetSymbolAddress((void**)&constantMemoryAddressX2, sumX2);
		cudaGetSymbolAddress((void**)&constantMemoryAddressY2, sumY2);

		if (sense)
		{
			int hsumX2 = 0, hsumY2 = 0;
			for (int u = 0; u < M; u++)
			{
				for (int v = 0; v < N; v++)
				{
					float sumX2H[1], sumY2H[1];
					int start = 0, finish = M / segmentSize, segment = M / segmentSize;
					sumX2H[0] = 0.0; sumY2H[0] = 0.0;
					cudaMemcpyToSymbol(sumX2, sumX2H, sizeof(float), 0, cudaMemcpyHostToDevice);
					cudaMemcpyToSymbol(sumY2, sumY2H, sizeof(float), 0, cudaMemcpyHostToDevice);
					for (int i = 0; i < 5; i++)
					{
						CudaNdftBwdSimplified << <blocksPerGrid, threadsPerBlock >> > (dreal, dimaginary, u, v, start, finish, M, N, constantMemoryAddressX2, constantMemoryAddressY2);
						err = cudaGetLastError();
						if (cudaSuccess != err)
						{
							fprintf(stderr, "cudaCheckError() failed at %s\n", cudaGetErrorString(err));
						}

						cudaDeviceSynchronize();
						err = cudaGetLastError();
						if (cudaSuccess != err)
						{
							fprintf(stderr, "cudaCheckError() failed at %s\n", cudaGetErrorString(err));
						}

						start += segment;
						finish += segment;
					}

					cudaMemcpyFromSymbol(sumX2H, sumX2, sizeof(float), 0, cudaMemcpyDeviceToHost);
					cudaMemcpyFromSymbol(sumY2H, sumY2, sizeof(float), 0, cudaMemcpyDeviceToHost);

					real_output[N*u + v] = sumX2H[0] / (M * N);
					imaginary_output[N*u + v] = sumY2H[0] / (M * N);
				}
			}
		}
		else
		{
			long start, end;
			start = GetTickCount();
			for (int u = 0; u < M; u++)
			{
				for (int v = 0; v < N; v++)
				{
					float sumX2H[1], sumY2H[1];
					int start = 0, finish = M / segmentSize, segment = M / segmentSize;
					sumX2H[0] = 0.0; sumY2H[0] = 0.0;
					cudaMemcpyToSymbol(sumX2, sumX2H, sizeof(float), 0, cudaMemcpyHostToDevice);
					cudaMemcpyToSymbol(sumY2, sumY2H, sizeof(float), 0, cudaMemcpyHostToDevice);
					for (int i = 0; i < 5; i++)
					{
						CudaNdftFwdSimplified << <blocksPerGrid, threadsPerBlock >> > (dreal, dimaginary, u, v, start, finish, M, N, constantMemoryAddressX2, constantMemoryAddressY2);
						err = cudaGetLastError();
						if (cudaSuccess != err)
						{
							fprintf(stderr, "cudaCheckError() failed at %s\n", cudaGetErrorString(err));
						}

						cudaDeviceSynchronize();
						err = cudaGetLastError();
						if (cudaSuccess != err)
						{
							fprintf(stderr, "cudaCheckError() failed at %s\n", cudaGetErrorString(err));
						}

						start += segment;
						finish += segment;
					}
					cudaMemcpyFromSymbol(sumX2H, sumX2, sizeof(float), 0, cudaMemcpyDeviceToHost);
					cudaMemcpyFromSymbol(sumY2H, sumY2, sizeof(float), 0, cudaMemcpyDeviceToHost);

					real_output[N*u + v] = sumX2H[0];
					imaginary_output[N*u + v] = sumY2H[0];
				}
			}

			end = GetTickCount();
			long executionTime = end - start;
			std::cout << "Execution time: " << executionTime / 1000 / 60 << " minutes " << executionTime / 1000 % 60 << " seconds " << executionTime % 1000 << " miliseconds.\n";
		}
	}

	cudaMemcpy(real_output, dreal_output, M*N * sizeof(float), cudaMemcpyDeviceToHost);
	cudaMemcpy(imaginary_output, dimaginary_output, M*N * sizeof(float), cudaMemcpyDeviceToHost);

	cudaFreeHost(dreal);
	cudaFreeHost(dimaginary);
	cudaFreeHost(dreal_output);
	cudaFreeHost(dimaginary_output);
}


void MinMax(float* real, float* imag, int size, float* minR, float* maxR, float* minI, float* maxI)
{
	*minI = *minR = real[0];
	*maxI = *maxR = imag[0];
	for (int i = 0; i < size; i++)
	{
		if (i == 11934720)
		{
			break;
		}

		if (real[i] < *minR)
		{
			*minR = real[i];
		}

		if (real[i] > *maxR)
		{
			*maxR = real[i];
		}

		if (imag[i] < *minI)
		{
			*minI = imag[i];
		}

		if (imag[i] > *maxI)
		{
			*maxI = imag[i];
		}
	}
}

void NMVectorMatrixSpiral(float* vector, int M, int N, float* arrayMatrix)
{
	int index = N - 1;
	int k = M > N ? M / 2 : N / 2;
	int l = 0;
	float* matrix = new float[M, N];
	while (index > 0 && l < k)
	{
		for (int i = 0 + l; i < N - l; i++)
		{
			matrix[l, i] = vector[index--];
		}
		for (int i = 1 + l; i < M - l; i++)
		{
			matrix[i, N - 1 - l] = vector[index--];
		}
		for (int i = N - 2 - l; i >= 0 + l; i--)
		{
			matrix[M - 1 - l, i] = vector[index--];
		}
		for (int i = M - 2 - l; i >= 1 + l; i--)
		{
			matrix[i, 0 + l] = vector[index--];
		}
		l++;
	}

	//convert matrix to 2d array
	k = 0;
	for (int i = 0; i < M; i++)
	{
		for (int j = 0; j < N; j++)
		{
			arrayMatrix[k++] = matrix[i, j];
		}
	}
}

void NMMatrixVectorSpiral(std::complex<float>* vector, int M, int N)
{
	int index = N - 1;
	int k = M > N ? M / 2 : N / 2;
	int l = 0;
	std::complex<float>* matrix = new std::complex<float>[M, N];
	std::complex<float>* arrayMatrix = new std::complex<float>[M, N];

	//convert 2d array to matrix
	for (int i = 0; i < M; i++)
	{
		for (int j = 0; j < N; j++)
		{
			matrix[i, j] = vector[i*N + j];
		}
	}

	while (index > 0 && l < k)
	{
		for (int i = 0 + l; i < N - l; i++)
		{
			arrayMatrix[index--] = matrix[l, i];
		}
		for (int i = 1 + l; i < M - l; i++)
		{
			arrayMatrix[index--] = matrix[i, N - 1 - l];
		}
		for (int i = N - 2 - l; i >= 0 + l; i--)
		{
			arrayMatrix[index--] = matrix[M - 1 - l, i];
		}
		for (int i = M - 2 - l; i >= 1 + l; i--)
		{
			arrayMatrix[index--] = matrix[i, 0 + l];
		}
		l++;
	}

	vector = arrayMatrix;
}

void NMMatrixVectorSpiral(float* vector, int M, int N)
{
	int index = N - 1;
	int k = M > N ? M / 2 : N / 2;
	int l = 0;
	float* matrix = new float[M, N];
	float* arrayMatrix = new float[M*N];

	//convert 2d array to matrix
	for (int i = 0; i < M; i++)
	{
		for (int j = 0; j < N; j++)
		{
			matrix[i, j] = vector[i*N + j];
		}
	}

	while (index > 0 && l < k)
	{
		for (int i = 0 + l; i < N - l; i++)
		{
			arrayMatrix[index--] = matrix[l, i];
		}
		for (int i = 1 + l; i < M - l; i++)
		{
			arrayMatrix[index--] = matrix[i, N - 1 - l];
		}
		for (int i = N - 2 - l; i >= 0 + l; i--)
		{
			arrayMatrix[index--] = matrix[M - 1 - l, i];
		}
		for (int i = M - 2 - l; i >= 1 + l; i--)
		{
			arrayMatrix[index--] = matrix[i, 0 + l];
		}
		l++;
	}

	vector = arrayMatrix;
}

//https://stackoverflow.com/questions/7648549/allocate-memory-with-cudamalloc
void CudaDft(float *real, float *imaginary, float *real_output, float *imaginary_output, int M, int N, bool sense, int deviceCount, int gpuIndex = 0) {
	float *dreal, *dimaginary, *dreal_output, *dimaginary_output;
	int dM, dN;

	//zero-out results
	for (int i = 0; i < M*N; i++)
	{
		real_output[i] = 0;
		imaginary_output[i] = 0;
	}

	cudaDeviceProp prop;
	cudaGetDeviceProperties(&prop, 0);

	cudaSetDevice(gpuIndex);

	if (cudaSuccess != cudaMalloc((void**)&dreal, M*N * sizeof(float)))
	{
		printf("Error!\n");
	}

	cudaMalloc((void**)&dimaginary, N*M * sizeof(float));
	cudaError err = cudaGetLastError();
	if (cudaSuccess != err)
	{
		fprintf(stderr, "cudaCheckError() failed at %s\n", cudaGetErrorString(err));
	}

	cudaMalloc((void**)&dreal_output, N*M * sizeof(float));
	err = cudaGetLastError();
	if (cudaSuccess != err)
	{
		fprintf(stderr, "cudaCheckError() failed at %s\n", cudaGetErrorString(err));
	}

	cudaMalloc((void**)&dimaginary_output, M*N * sizeof(float));
	err = cudaGetLastError();
	if (cudaSuccess != err)
	{
		fprintf(stderr, "cudaCheckError() failed at %s\n", cudaGetErrorString(err));
	}

	cudaMemcpy(dreal, real, M*N * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(dimaginary, imaginary, M*N * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(dreal_output, real_output, M*N * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(dimaginary_output, imaginary_output, M*N * sizeof(float), cudaMemcpyHostToDevice);


	// declare the number of blocks per grid and the number of threads per block
	// use 1 to 512 threads per block
	dim3 threadsPerBlock(M, N);
	dim3 blocksPerGrid(1, 1);
	if (M*N / 128 > 1)
	{
		threadsPerBlock = 128;
		if(deviceCount > 1)
		{
			blocksPerGrid = ceil(double(M*N - M*N / deviceCount) / threadsPerBlock.x);
		}
		else {
			blocksPerGrid = ceil(double(M*N / deviceCount) / threadsPerBlock.x);
		}
	}
	else
	{
		threadsPerBlock = 128;
		blocksPerGrid = ceil(double(M*N / deviceCount) / threadsPerBlock.x);
	}

	bool WDDMEnabled = prop.kernelExecTimeoutEnabled;
	int gpuCount;
	cudaGetDeviceCount(&gpuCount);
	if (!WDDMEnabled)
	//if(false)
	{
		if (sense)
		{
			CudaDftRwd << <blocksPerGrid, threadsPerBlock >> > (dreal, dimaginary, dreal_output, dimaginary_output, M, N, gpuIndex, gpuCount);
			if (cudaSuccess != cudaGetLastError())
			{
				printf("Error!%s\n", cudaGetLastError());
			}
		}
		else
		{
			CudaDftFwd << < blocksPerGrid, threadsPerBlock >> > (dreal, dimaginary, dreal_output, dimaginary_output, M, N, gpuIndex, gpuCount);
			if (cudaSuccess != cudaGetLastError())
			{
				printf("Error!%s\n", cudaGetLastError());
			}
		}

		long start, end;
		start = GetTickCount();

		cudaDeviceSynchronize();

		end = GetTickCount();
		long executionTime = end - start;
		std::cout << "Execution time: " << executionTime / 1000 / 60 << " minutes " << executionTime / 1000 % 60 << " seconds " << executionTime % 1000 << " miliseconds.\n";
		err = cudaGetLastError();
		if (cudaSuccess != err)
		{
			fprintf(stderr, "cudaCheckError() failed at %s\n", cudaGetErrorString(err));
		}
	}
	else
	{
		int segmentSize = 5;
		float *constantMemoryAddressX2;
		float *constantMemoryAddressY2;
		cudaMallocHost((void**)&sumX2, sizeof(float), cudaHostAllocWriteCombined);
		cudaMallocHost((void**)&sumY2, sizeof(float), cudaHostAllocWriteCombined);
		cudaGetSymbolAddress((void**)&constantMemoryAddressX2, sumX2);
		cudaGetSymbolAddress((void**)&constantMemoryAddressY2, sumY2);

		if (sense)
		{
			for (int u = 0; u < M; u++)
			{
				for (int v = 0; v < N; v++)
				{
					float sumX2H[1], sumY2H[1];
					int start = 0, finish = M / segmentSize, segment = M / segmentSize;
					sumX2H[0] = 0.0; sumY2H[0] = 0.0;
					cudaMemcpyToSymbol(sumX2, sumX2H, sizeof(float), 0, cudaMemcpyHostToDevice);
					cudaMemcpyToSymbol(sumY2, sumY2H, sizeof(float), 0, cudaMemcpyHostToDevice);
					for (int i = 0; i < 5; i++)
					{
						CudaDftRwdSimplified << <blocksPerGrid, threadsPerBlock >> > (dreal, dimaginary, u, v, start, finish, M, N, constantMemoryAddressX2, constantMemoryAddressY2);
						err = cudaGetLastError();
						if (cudaSuccess != err)
						{
							fprintf(stderr, "cudaCheckError() failed at %s\n", cudaGetErrorString(err));
						}

						cudaDeviceSynchronize();
						err = cudaGetLastError();
						if (cudaSuccess != err)
						{
							fprintf(stderr, "cudaCheckError() failed at %s\n", cudaGetErrorString(err));
						}

						start += segment;
						finish += segment;
					}

					cudaMemcpyFromSymbol(sumX2H, sumX2, sizeof(float), 0, cudaMemcpyDeviceToHost);
					cudaMemcpyFromSymbol(sumY2H, sumY2, sizeof(float), 0, cudaMemcpyDeviceToHost);

					real_output[N*u + v] = sumX2H[0];
					imaginary_output[N*u + v] = sumY2H[0];
				}
			}
		}
		else
		{ //minimal recommended size: 5
			blocksPerGrid = ceil(double(M) / threadsPerBlock.x);
			long start, end;

			start = GetTickCount();
			for (int u = 0; u < M; u++)
			{
				for (int v = 0; v < N; v++)
				{
					float sumX2H[1], sumY2H[1];
					int start = 0, finish = M / segmentSize, segment = M / segmentSize;
					sumX2H[0] = 0.0; sumY2H[0] = 0.0;
					cudaMemcpyToSymbol(sumX2, sumX2H, sizeof(float), 0, cudaMemcpyHostToDevice);
					cudaMemcpyToSymbol(sumY2, sumY2H, sizeof(float), 0, cudaMemcpyHostToDevice);

					for (int i = 0; i < segmentSize; i++)
					{

						CudaDftFwdSimplified << <blocksPerGrid, threadsPerBlock >> > (dreal, dimaginary, u, v, start, finish, M, N, constantMemoryAddressX2, constantMemoryAddressY2);
						err = cudaGetLastError();
						if (cudaSuccess != err)
						{
							fprintf(stderr, "cudaCheckError() failed at %s\n", cudaGetErrorString(err));
						}

						cudaDeviceSynchronize();
						err = cudaGetLastError();
						if (cudaSuccess != err)
						{
							fprintf(stderr, "cudaCheckError() failed at %s\n", cudaGetErrorString(err));
						}

						start += segment;
						finish += segment;
					}

					cudaMemcpyFromSymbol(sumX2H, sumX2, sizeof(float), 0, cudaMemcpyDeviceToHost);
					cudaMemcpyFromSymbol(sumY2H, sumY2, sizeof(float), 0, cudaMemcpyDeviceToHost);

					real_output[N*u + v] = sumX2H[0] / (M * N);
					imaginary_output[N*u + v] = sumY2H[0] / (M * N);
				}
			}

			end = GetTickCount();
			long executionTime = end - start;
			std::cout << "Execution time: " << executionTime / 1000 / 60 << " minutes " << executionTime / 1000 % 60 << " seconds " << executionTime % 1000 << " miliseconds.\n";
		}
	}

	cudaMemcpy(real_output, dreal_output, M*N * sizeof(float), cudaMemcpyDeviceToHost);
	cudaMemcpy(imaginary_output, dimaginary_output, M*N * sizeof(float), cudaMemcpyDeviceToHost);


	cudaFreeHost(dreal);
	cudaFreeHost(dimaginary);
	cudaFreeHost(dreal_output);
	cudaFreeHost(dimaginary_output);
	cudaThreadExit();
}

//https://stackoverflow.com/questions/12094966/c-reading-binary-files
void ReadFromFile(float *real, float *imaginary, int M, int N, bool reverse)
{
	FILE *fp;
	int r, imag, i = 0;

	fp = !reverse ? fopen(getFilePath(getDeviceName(), "kdata_slice10"), "rb") : fopen(getFilePath(getDeviceName(), "reverse"), "rb");
	//int sample_per_spoke = 512;
	int sample_per_spoke = reverse ? 12447312 : 11934720;
	//int spokes = 21;
	int spokes = 1;
	//int timepoints = 37;
	int timepoints = 1;
	std::complex<float>* buf = !reverse ? new std::complex<float>[sample_per_spoke*spokes*timepoints] : new std::complex<float>[sample_per_spoke*spokes*timepoints];

	
	i = 0;
	while (!feof(fp))
	{
		std::complex<float> k;
		fread(&k, sizeof(std::complex<float>), 1, fp);
		buf[i] = k;
		i++;
	}
	fclose(fp);

	for (int i = 0; i < M*N; i++)
	{
		real[i] = buf[i].real();
		imaginary[i] = buf[i].imag();
	}
}

void Complex2Arg(float* real, float* imag, int M, int N)
{
	float x, y;
	float* realDFT = new float[4 * M*N];
	float* imaginaryDFT = new float[4 * M*N];
	MirrorImage(real, imag, realDFT, imaginaryDFT, M, N);
	M *= 2;
	N *= 2;
	free(real);
	free(imag);

	//write data for reverse operation
	FILE * fp = fopen(getFilePath(getDeviceName(), "reverse"), "wb");
	for (int i = 0; i < N*M; i++)
	{
		fwrite(new std::complex<float>(realDFT[i], imaginaryDFT[i]), 1, sizeof(std::complex<float>), fp);
	}

	fclose(fp);

	free(realDFT);
	free(imaginaryDFT);
}

int FindCentralPoint(float* real, float* imag, int size)
{
	int centralPointIndex = 0;
	for (int i = 0; i < size; i++)
	{
		if (sqrt(real[i] * real[i] + imag[i] * imag[i]) < sqrt(real[centralPointIndex] * real[centralPointIndex] + imag[centralPointIndex] * imag[centralPointIndex]))
		{
			centralPointIndex = i;
		}
	}

	return centralPointIndex;
}

void ExecuteDualGPU(float* real, float* imaginary, float* real_output, float* imaginary_output, int M, int N, int nDevices, bool directTransformation, bool DFT)
{
	std::thread* test = new std::thread[nDevices];
	float* real_outputGPU1 = new float[M*N];
	float* real_outputGPU2 = new float[M*N];
	float* imaginary_outputGPU1 = new float[M*N];
	float* imaginary_outputGPU2 = new float[M*N];
	long start, end; 

	start = GetTickCount();

	for (int gpuIndex = 0; gpuIndex < nDevices; gpuIndex++)
	{
		if (gpuIndex == 0)
		{
			if (DFT)
			{//thread 0
				if (directTransformation)
				{
					test[gpuIndex] = std::thread(CudaDft, real, imaginary, real_outputGPU1, imaginary_outputGPU1, M, N, false, nDevices, gpuIndex);
				}
				else
				{
					test[gpuIndex] = std::thread(CudaDft, real, imaginary, real_outputGPU1, imaginary_outputGPU1, M, N, true, nDevices, gpuIndex);
				}
			}
			else
			{
				if(directTransformation)
				{
					test[gpuIndex] = std::thread(CudaNdft, real, imaginary, real_outputGPU1, imaginary_outputGPU1, M, N, false, nDevices, gpuIndex);
				}
				else
				{
					test[gpuIndex] = std::thread(CudaNdft, real, imaginary, real_outputGPU1, imaginary_outputGPU1, M, N, true, nDevices, gpuIndex);
				}
			}
		}
		else
		{//thread 1
			if (DFT)
			{
				if (directTransformation)
				{
					test[gpuIndex] = std::thread(CudaDft, real, imaginary, real_outputGPU2, imaginary_outputGPU2, M, N, false, nDevices, gpuIndex);
				}
				else
				{
					test[gpuIndex] = std::thread(CudaDft, real, imaginary, real_outputGPU2, imaginary_outputGPU2, M, N, true, nDevices, gpuIndex);
				}
			}
			else
			{
				if (directTransformation)
				{
					test[gpuIndex] = std::thread(CudaNdft, real, imaginary, real_outputGPU2, imaginary_outputGPU2, M, N, false, nDevices, gpuIndex);
				}
				else
				{
					test[gpuIndex] = std::thread(CudaNdft, real, imaginary, real_outputGPU2, imaginary_outputGPU2, M, N, true, nDevices, gpuIndex);
				}
			}
		}
	}

	for (int gpuIndex = 0; gpuIndex < nDevices; gpuIndex++)
	{
		test[gpuIndex].join();
	}

	end = GetTickCount();
	long executionTime = end - start;
	std::cout << "Execution time: " << executionTime / 1000 / 60 << " minutes " << executionTime / 1000 % 60 << " seconds " << executionTime % 1000 << " miliseconds.\n";


	for (int i = 0; i < M*N; i++)
	{
		if (i < M*N / nDevices)
		{
			real_output[i] = real_outputGPU1[i];
			imaginary_output[i] = imaginary_outputGPU1[i];
		}
		else
		{
			real_output[i] = real_outputGPU2[i];
			imaginary_output[i] = imaginary_outputGPU2[i];
		}
	}
}

void NdftFwd()
{
	//FORWARD NDFT
	bool reverse = false;
	float *real, *imaginary, *real_output, *imaginary_output;
	float minR, minI, maxR, maxI;
	int M = 11934720;
	int N = 1;
	real = new float[M*N];
	imaginary = new float[M*N];
	ReadFromFile(real, imaginary, M, N, reverse);
	long start, end;
	start = GetTickCount();
	int size = 11934720;

	//get image size
	MinMax(real, imaginary, size, &minR, &maxR, &minI, &maxI);

	//reconstruct grid and set points on grid
	M = maxI * MF - minI * MF;
	N = maxR * MF - minR * MF;
	//size = M*N;
	std::complex<float>* test = new std::complex<float>[M, N];
	int OOY = N / 2;
	int OOX =  M / 2;

	int centralPointIndex = FindCentralPoint(real, imaginary, size);
	std::complex<float> centralPoint(real[centralPointIndex], imaginary[centralPointIndex]);

	//initialize grid with 0
	for (int i = 0; i < M; i++)
	{
		for (int j = 0; j < N; j++)
		{
			test[i, j] = 0;
		}
	}

	//11934720
	//assign points to grid
	for (int i = 0; i < size; i++)
	{
		int rea = ((int)(real[i] * MF) + N / 2);
		int imaginar = ((int)(imaginary[i] * MF) + M / 2);
		std::complex<float> z(real[i], imaginary[i]);
		test[rea, imaginar] = z;
	}

	//interpolate
	int degree = MF == 100000 ? 1 : MF == 200000 ? 2 : MF == 300000 ? 3 : MF == 400000 ? 4 : 0;
	for (int i = degree; i < M - degree; i++)
	{
		for (int j = degree; j < N - degree; j++)
		{
			if (test[i, j].real() == 0.00 && test[i].imag() == 0.00)
			{
				float realAverage = 0.0, imaginaryAverage = 0.0;
				for (int k = i - degree; k <= i + degree; k++)
				{
					for (int l = j - degree; l <= j + degree; l++)
					{
						if (i != j)
						{
							realAverage += test[k, l].real();
							imaginaryAverage += test[k, l].imag();
						}
					}
				}
				test[i, j] = std::complex<float>(realAverage / (2 ^ (2 * degree + 1)), imaginaryAverage / (2 ^ (2 * degree + 1)));
			}
		}
	}

	//convert grid to 2D array
	real_output = new float[M*N];
	imaginary_output = new float[M*N];
	int index = 0;
	for (int i = 0; i < M; i++)
	{
		for (int j = 0; j < N; j++)
		{
			real[N*i + j] = test[i, j].real();
			imaginary[N*i + j] = test[i, j].imag();
		}
	}

	//apply 2D DFT && 2D NDFT
	real = new float[M*N];
	imaginary = new float[M*N];
	int nDevices;
	cudaGetDeviceCount(&nDevices);

	if (nDevices == 0)
	{//no GPU installed => use CPU power
		if (_MSC_VER >= 1100)//if compiler is from Microsoft
		{
			DftFwd(real_output, imaginary_output, real, imaginary, M, N);
		}
		else
		{
			DftFwdExperimental(real_output, imaginary_output, real, imaginary, M, N);
		}

		Save(real, imaginary, M, N, getFilePath(getDeviceName(), "checkpoint"));
		NdftFwd(real, imaginary, real_output, imaginary_output, M, N);
	}
	else if (nDevices == 1 && (strcmp(getOsName(), "Windows 32-bit") != 0 || strcmp(getOsName(), "Windows 64-bit") != 0))
	{//1 GPU installed, but OS is windows => use simplified kernel implementation
		CudaDft(real_output, imaginary_output, real, imaginary, M, N, false, nDevices);
		Save(real, imaginary, M, N, getFilePath(getDeviceName(), "checkpoint"));
		CudaNdft(real, imaginary, real_output, imaginary_output, M, N, false, nDevices);
	}
	else if (nDevices == 1 && !(strcmp(getOsName(), "Windows 32-bit") != 0 || strcmp(getOsName(), "Windows 64-bit") != 0))
	{//1 GPU installed and OS is not windows => use optimized kernel implementation
		CudaDft(real_output, imaginary_output, real, imaginary, M, N, false, nDevices);
		Save(real, imaginary, M, N, getFilePath(getDeviceName(), "checkpoint"));
		CudaNdft(real, imaginary, real_output, imaginary_output, M, N, false, nDevices);
	}
	else if (nDevices == 2 && (strcmp(getOsName(), "Windows 32-bit") != 0 || strcmp(getOsName(), "Windows 64-bit") != 0))
	{// 2 GPUs are installed but the OS is windows => device 0 will run 1 half but with simplified kernel, device 1 will run other half but fully optimized kernel
		ExecuteDualGPU(real_output, imaginary_output, real, imaginary, M, N, nDevices, true, true);
		Save(real, imaginary, M, N, getFilePath(getDeviceName(), "checkpoint"));
		ExecuteDualGPU(real, imaginary, real_output, imaginary_output, M, N, nDevices, true, false);
	}
	else
	{//2 or more GPUs installed (OS version doesn't matter) => use multi-gpu kernel implementation
		ExecuteDualGPU(real_output, imaginary_output, real, imaginary, M, N, 2, true, true);
		Save(real, imaginary, M, N, getFilePath(getDeviceName(), "checkpoint"));
		ExecuteDualGPU(real, imaginary, real_output, imaginary_output, M, N, 2, true, false);
	}

	free(real);
	free(imaginary);
	end = GetTickCount();
	long executionTime = end - start;
	std::cout << "Execution time: " << executionTime / 1000 / 60 << " minutes " << executionTime / 1000 % 60 << " seconds " << executionTime % 1000 << " miliseconds.\n";
	Complex2Arg(real_output, imaginary_output, M, N);
}

void NdftBwd()
{
	//BACKWARDS NDFT
	bool reverse = true;
	float *real, *imaginary, *real_output, *imaginary_output;
	int M = 3376;
	int N = 3687;
	real = new float[M*N];
	imaginary = new float[M*N];
	real_output = new float[M*N];
	imaginary_output = new float[M*N];
	ReadFromFile(real, imaginary, M, N, reverse);

	//apply inverse 2D DFT
	real = new float[M*N];
	imaginary = new float[M*N];
	int nDevices;
	cudaGetDeviceCount(&nDevices);
	if (nDevices == 0)
	{//no GPU installed => use CPU power
		NdftBwd(real, imaginary, real_output, imaginary_output, M, N);
		Save(real_output, imaginary_output, M, N, getFilePath(getDeviceName(), "checkpoint"));
		DftRwd(real_output, imaginary_output, real, imaginary, M, N);
	}
	else if (nDevices == 1 && (strcmp(getOsName(), "Windows 32-bit") != 0 || strcmp(getOsName(), "Windows 64-bit") != 0))
	{//1 GPU installed, but OS is windows => use simplified kernel implementation
		CudaNdft(real, imaginary, real_output, imaginary_output, M, N, true, nDevices);
		Save(real_output, imaginary_output, M, N, getFilePath(getDeviceName(), "checkpoint"));
		CudaDft(real_output, imaginary_output, real, imaginary, M, N, true, nDevices);
	}
	else if (nDevices == 1 && !(strcmp(getOsName(), "Windows 32-bit") != 0 || strcmp(getOsName(), "Windows 64-bit") != 0))
	{//1 GPU installed and OS is not windows => use optimized kernel implementation
		CudaNdft(real, imaginary, real_output, imaginary_output, M, N, true, nDevices);
		Save(real_output, imaginary_output, M, N, getFilePath(getDeviceName(), "checkpoint"));
		CudaDft(real_output, imaginary_output, real, imaginary, M, N, true, nDevices);
	}
	else
	{//2 or more GPUs installed (OS version doesn't matter) => use multi-gpu kernel implementation
		ExecuteDualGPU(real, imaginary, real_output, imaginary_output, M, N, nDevices, false, false);
		Save(real_output, imaginary_output, M, N, getFilePath(getDeviceName(), "checkpoint"));
		ExecuteDualGPU(real_output, imaginary_output, real, imaginary, M, N, nDevices, false, true);
	}

	std::complex<float>* test = new std::complex<float>[M, N];
	for (int i = 0; i < M; i++)
	{
		for (int j = 0; j < N; j++)
		{

			test[i, j] = std::complex<float>(real[i*N+j], imaginary[i*N+j]);
		}
	}

	//inverse interpolate
	int degree = MF == 100000 ? 1 : MF == 200000 ? 2 : MF == 300000 ? 3 : MF == 400000 ? 4 : 0;
	for (int i = M - degree - 1; i >= degree; i--)
	{
		for (int j = N - degree; j >= degree; j--)
		{
			float realAverage = 0.0, imaginaryAverage = 0.0;
			for (int k = i - degree; k <= i + degree; k++)
			{
				for (int l = j - degree; l <= j + degree; l++)
				{
					if (i != j)
					{
						realAverage += test[k, l].real();
						imaginaryAverage += test[k, l].imag();
					}
				}


				if (test[i, j].real() == realAverage && test[i].imag() == imaginaryAverage)
				{
					test[i, j] = std::complex<float>(0.0, 0.0);
				}
			}
		}
	}

	real_output = new float[M*N];
	imaginary_output = new float[M*N];
	int index = 0;
	for (int i = 0; i < M; i++)
	{
		for (int j = 0; j < N; j++)
		{
			real[N*i + j] = test[i, j].real();
			imaginary[N*i + j] = test[i, j].imag();
		}
	}

	Complex2Arg(real_output, imaginary_output, M, N);
}

void printMenu()
{
	std::cout << "Enter 1 for forward Ndft\n";
	std::cout << "Enter 2 for reverse Ndft\n";
	std::cout << "Enter 0 to exit\n";
}
int main()
{
	printMenu();
	int option = -1;
	while (option != 0)
	{
		std::cin >> option;
		if (option == 1)
		{
			NdftFwd();
		}
		else if (option == 2)
		{
			NdftBwd();
		}
		else if (option == 0)
		{
			break;
		}

		printMenu();
	}
}