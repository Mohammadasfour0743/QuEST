/** @file
 * CUDA-only subroutines for the experimental FP16 statevector.
 */

#ifndef GPU_FP16_HPP
#define GPU_FP16_HPP

#include "quest/include/qureg.h"

void gpu_fp16_initZeroState(QuregFp16 qureg);
void gpu_fp16_initPlusState(QuregFp16 qureg);
void gpu_fp16_applyHadamard(QuregFp16 qureg, int target);
void gpu_fp16_applyTwoQubitPhaseShift(QuregFp16 qureg, int target1, int target2, qreal angle);
void gpu_fp16_applySwap(QuregFp16 qureg, int qubit1, int qubit2);
qreal gpu_fp16_calcTotalProb(QuregFp16 qureg);
qreal gpu_fp16_calcProbOfBasisState(QuregFp16 qureg, qindex index);

#endif
