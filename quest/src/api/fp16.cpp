/** @file
 * Experimental API for applying selected operations to an FP16 CUDA statevector.
 */

#include "quest/include/experimental.h"
#include "quest/include/environment.h"

#include "quest/src/core/bitwise.hpp"
#include "quest/src/core/validation.hpp"
#include "quest/src/gpu/gpu_config.hpp"
#include "quest/src/gpu/gpu_fp16.hpp"


static Qureg quregFp16AsQureg(QuregFp16 qureg) {
    Qureg out = {};
    out.numQubits = qureg.numQubits;
    out.numAmps = qureg.numAmps;
    out.isDensityMatrix = 0;
    return out;
}


extern "C" {

QuregFp16 createQuregFp16(int numQubits) {
    validate_envIsInit(__func__);
    validate_newFp16QuregParams(numQubits, getQuESTEnv(), __func__);

    QuregFp16 qureg = {};
    qureg.numQubits = numQubits;
    qureg.numAmps = powerOf2(numQubits);
    qureg.gpuAmps = gpu_allocFp16Array(qureg.numAmps);

    validate_newFp16QuregAllocs(qureg, __func__);
    gpu_fp16_initZeroState(qureg);
    return qureg;
}


void destroyQuregFp16(QuregFp16 qureg) {
    validate_fp16QuregFields(qureg, __func__);
    gpu_deallocFp16Array(qureg.gpuAmps);
}


void initPlusStateFp16(QuregFp16 qureg) {
    validate_fp16QuregFields(qureg, __func__);
    gpu_fp16_initPlusState(qureg);
}


void applyHadamardFp16(QuregFp16 qureg, int target) {
    validate_fp16QuregFields(qureg, __func__);
    validate_target(quregFp16AsQureg(qureg), target, __func__);
    gpu_fp16_applyHadamard(qureg, target);
}


void applyTwoQubitPhaseShiftFp16(QuregFp16 qureg, int target1, int target2, qreal angle) {
    validate_fp16QuregFields(qureg, __func__);
    validate_twoTargets(quregFp16AsQureg(qureg), target1, target2, __func__);
    gpu_fp16_applyTwoQubitPhaseShift(qureg, target1, target2, angle);
}


void applySwapFp16(QuregFp16 qureg, int qubit1, int qubit2) {
    validate_fp16QuregFields(qureg, __func__);
    validate_twoTargets(quregFp16AsQureg(qureg), qubit1, qubit2, __func__);
    gpu_fp16_applySwap(qureg, qubit1, qubit2);
}


qreal calcTotalProbFp16(QuregFp16 qureg) {
    validate_fp16QuregFields(qureg, __func__);
    return gpu_fp16_calcTotalProb(qureg);
}


qreal calcProbOfBasisStateFp16(QuregFp16 qureg, qindex index) {
    validate_fp16QuregFields(qureg, __func__);
    validate_basisStateIndex(quregFp16AsQureg(qureg), index, __func__);
    return gpu_fp16_calcProbOfBasisState(qureg, index);
}

} // end de-mangler
