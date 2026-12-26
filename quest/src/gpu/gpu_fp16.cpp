/** @file
 * CUDA kernels and launchers for the experimental FP16 statevector path.
 */

#include "quest/include/config.h"

#if ! QUEST_COMPILE_CUDA
    #error "gpu_fp16.cpp must only be compiled with CUDA enabled."
#endif

#include "quest/src/gpu/gpu_fp16.hpp"

#include "quest/src/core/bitwise.hpp"
#include "quest/src/gpu/gpu_config.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <thrust/device_ptr.h>
#include <thrust/functional.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cmath>


struct alignas(4) gpu_fp16_complex {
    __half re;
    __half im;
};

static_assert(sizeof(gpu_fp16_complex) == 4);


static __device__ qindex getFp16ThreadInd() {
    return static_cast<qindex>(blockIdx.x) * blockDim.x + threadIdx.x;
}


static qindex getFp16NumBlocks(qindex numThreads, int numThreadsPerBlock) {
    return static_cast<qindex>(std::ceil(static_cast<qreal>(numThreads) / numThreadsPerBlock));
}


static __device__ gpu_fp16_complex multiplyFp16Complex(gpu_fp16_complex a, gpu_fp16_complex b) {
    return {
        __hsub(__hmul(a.re, b.re), __hmul(a.im, b.im)),
        __hadd(__hmul(a.re, b.im), __hmul(a.im, b.re))
    };
}


__global__ void kernel_fp16_initState(gpu_fp16_complex* amps, qindex numAmps, __half realAmp) {
    qindex n = getFp16ThreadInd();
    if (n >= numAmps)
        return;

    amps[n] = {realAmp, __float2half(0)};
}

__global__ void kernel_fp16_initZeroState(gpu_fp16_complex* amps, qindex numAmps) {
    qindex n = getFp16ThreadInd();
    if (n >= numAmps)
        return;

    amps[n] = {__float2half(n == 0), __float2half(0)};
}


__global__ void kernel_fp16_statevec_oneTargDenseMatr(
    gpu_fp16_complex* amps, qindex numThreads, int target, __half factor
) {
    qindex n = getFp16ThreadInd();
    if (n >= numThreads)
        return;

    qindex i0 = insertBit(n, target, 0);
    qindex i1 = flipBit(i0, target);
    gpu_fp16_complex amp0 = amps[i0];
    gpu_fp16_complex amp1 = amps[i1];
    __half negativeFactor = __hsub(__float2half(0), factor);

    amps[i0] = {
        __hadd(__hmul(amp0.re, factor), __hmul(amp1.re, factor)),
        __hadd(__hmul(amp0.im, factor), __hmul(amp1.im, factor))
    };
    amps[i1] = {
        __hadd(__hmul(amp0.re, factor), __hmul(amp1.re, negativeFactor)),
        __hadd(__hmul(amp0.im, factor), __hmul(amp1.im, negativeFactor))
    };
}


__global__ void kernel_fp16_statevec_oneTargDiagMatr(
    gpu_fp16_complex* amps, qindex numThreads, int control, int target,
    __half phaseRe, __half phaseIm
) {
    qindex n = getFp16ThreadInd();
    if (n >= numThreads)
        return;

    qindex i = insertBit(n, control, 1);
    gpu_fp16_complex phase = getBit(i, target)?
        gpu_fp16_complex{phaseRe, phaseIm}:
        gpu_fp16_complex{__float2half(1), __float2half(0)};
    amps[i] = multiplyFp16Complex(amps[i], phase);
}


__global__ void kernel_fp16_statevec_swap(
    gpu_fp16_complex* amps, qindex numThreads, int highTarget, int lowTarget
) {
    qindex n = getFp16ThreadInd();
    if (n >= numThreads)
        return;

    qindex i01 = insertTwoBits(n, highTarget, 0, lowTarget, 1);
    qindex i10 = flipTwoBits(i01, highTarget, lowTarget);
    gpu_fp16_complex amp01 = amps[i01];
    amps[i01] = amps[i10];
    amps[i10] = amp01;
}


struct Fp16NormFunctor {
    __device__ qreal operator()(gpu_fp16_complex amp) const {
        qreal re = static_cast<qreal>(__half2float(amp.re));
        qreal im = static_cast<qreal>(__half2float(amp.im));
        return re*re + im*im;
    }
};


static gpu_fp16_complex* getFp16Amps(QuregFp16 qureg) {
    return static_cast<gpu_fp16_complex*>(qureg.gpuAmps);
}


void gpu_fp16_initZeroState(QuregFp16 qureg) {
    gpu_fp16_complex* amps = getFp16Amps(qureg);
    int threadsPerBlock = gpu_getNumThreadsPerBlock();
    qindex numBlocks = getFp16NumBlocks(qureg.numAmps, threadsPerBlock);

    kernel_fp16_initZeroState<<<numBlocks, threadsPerBlock>>>(amps, qureg.numAmps);
    CUDA_CHECK(cudaGetLastError());
}


void gpu_fp16_initPlusState(QuregFp16 qureg) {
    gpu_fp16_complex* amps = getFp16Amps(qureg);
    int threadsPerBlock = gpu_getNumThreadsPerBlock();
    qindex numBlocks = getFp16NumBlocks(qureg.numAmps, threadsPerBlock);
    __half realAmp = __float2half_rn(1.0f / std::sqrt(static_cast<float>(qureg.numAmps)));

    kernel_fp16_initState<<<numBlocks, threadsPerBlock>>>(amps, qureg.numAmps, realAmp);
    CUDA_CHECK(cudaGetLastError());
}


void gpu_fp16_applyHadamard(QuregFp16 qureg, int target) {
    qindex numThreads = qureg.numAmps / 2;
    int threadsPerBlock = gpu_getNumThreadsPerBlock();
    qindex numBlocks = getFp16NumBlocks(numThreads, threadsPerBlock);
    __half factor = __float2half_rn(0.7071067811865475f);

    kernel_fp16_statevec_oneTargDenseMatr<<<numBlocks, threadsPerBlock>>>(
        getFp16Amps(qureg), numThreads, target, factor);
    CUDA_CHECK(cudaGetLastError());
}


void gpu_fp16_applyTwoQubitPhaseShift(QuregFp16 qureg, int target1, int target2, qreal angle) {
    qindex numThreads = qureg.numAmps / 2;
    int threadsPerBlock = gpu_getNumThreadsPerBlock();
    qindex numBlocks = getFp16NumBlocks(numThreads, threadsPerBlock);

    __half angleFp16 = __float2half_rn(static_cast<float>(angle));
    float quantisedAngle = __half2float(angleFp16);
    __half phaseRe = __float2half_rn(std::cos(quantisedAngle));
    __half phaseIm = __float2half_rn(std::sin(quantisedAngle));

    kernel_fp16_statevec_oneTargDiagMatr<<<numBlocks, threadsPerBlock>>>(
        getFp16Amps(qureg), numThreads, target2, target1, phaseRe, phaseIm);
    CUDA_CHECK(cudaGetLastError());
}


void gpu_fp16_applySwap(QuregFp16 qureg, int qubit1, int qubit2) {
    int lowTarget = std::min(qubit1, qubit2);
    int highTarget = std::max(qubit1, qubit2);
    qindex numThreads = qureg.numAmps / 4;
    int threadsPerBlock = gpu_getNumThreadsPerBlock();
    qindex numBlocks = getFp16NumBlocks(numThreads, threadsPerBlock);

    kernel_fp16_statevec_swap<<<numBlocks, threadsPerBlock>>>(
        getFp16Amps(qureg), numThreads, highTarget, lowTarget);
    CUDA_CHECK(cudaGetLastError());
}


qreal gpu_fp16_calcTotalProb(QuregFp16 qureg) {
    auto* amps = thrust::device_pointer_cast(getFp16Amps(qureg));
    return thrust::transform_reduce(
        amps, amps + qureg.numAmps, Fp16NormFunctor(), qreal(0), thrust::plus<qreal>());
}


qreal gpu_fp16_calcProbOfBasisState(QuregFp16 qureg, qindex index) {
    gpu_fp16_complex amp;
    CUDA_CHECK(cudaMemcpy(
        &amp, getFp16Amps(qureg) + index, sizeof(gpu_fp16_complex), cudaMemcpyDeviceToHost));

    qreal re = static_cast<qreal>(__half2float(amp.re));
    qreal im = static_cast<qreal>(__half2float(amp.im));
    return re*re + im*im;
}
