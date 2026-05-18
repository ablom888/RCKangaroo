// GLV endomorphism helpers for secp256k1.
// This header is part of the "glv-bitpack" experimental branch.
// (c) 2026, fork by ablom888 of RetiredC/RCKangaroo (GPLv3).
//
// ============================================================================
// Why this exists
// ============================================================================
// secp256k1 has a fast endomorphism phi: (x, y) -> (beta*x, y), where
// beta is a primitive cube root of 1 in F_p. As a scalar multiplication this
// corresponds to phi(P) = lambda * P, where lambda is a primitive cube root
// of 1 modulo n (group order). Concretely:
//
//   beta   = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE
//   lambda = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72
//
// (Source: Hankerson/Menezes/Vanstone "Guide to ECC", Section 3.5;
// also https://crypto.stackexchange.com/q/61357)
//
// The endomorphism is "free" in the field: one MulModP by a constant.
//
// ============================================================================
// How GLV helps Kangaroo
// ============================================================================
// In RCKangaroo, each jump uses a precomputed table of (P_i, d_i) for
// i in 0..JMP_CNT-1. A kang advances by P_new = P + P_i, d_new = d + d_i.
//
// The SOTA method already exploits y-symmetry: (x, y) and (x, -y) are
// "the same kang up to direction", which is encoded via INV_FLAG.
//
// GLV adds an *orthogonal* axis: for every (P_i, d_i), there's a free pair
// (phi(P_i), lambda * d_i mod n) = ((beta * P_i.x, P_i.y), lambda * d_i mod n).
//
// This effectively *doubles* the jump table from JMP_CNT to 2*JMP_CNT with
// only one extra ModP-mul by beta per jump (vs. ~5 mul/sqr per jump
// currently). The expected end-to-end gain is in the +8% to +15% range,
// depending on how SOTA-symmetry composes with GLV (open question — see
// "Design considerations" below).
//
// ============================================================================
// Design considerations (DRAFT — needs validation on real GPU)
// ============================================================================
// 1. Jump index width: JMP_CNT=512 fits in 9 bits. Add a 10th bit for the
//    GLV variant (apply phi or not). Storage in JumpsList grows from 12 to
//    13 bits if combined with bit-packing (PACK_JLIST). Alternatively keep
//    JMP_CNT=256 and use the freed bit for GLV — total *unchanged* table
//    spread.
//
// 2. Walk randomness: doubling the effective jump table does NOT directly
//    reduce K by sqrt(2). The Kangaroo random walk's K constant depends on
//    the walk's mean and variance. Adding orthogonal "fakeness" in the
//    jump generation primarily reduces *correlation* across kangs — gain
//    is on the order of 5-15%.
//
// 3. Composability with SOTA: SOTA already uses (x, ±y) via INV_FLAG.
//    GLV's phi commutes with negation: phi(-P) = -phi(P). So the four
//    variants (P, -P, phi(P), -phi(P)) are all "free relatives" of P.
//    SAFE to compose, but the loop-detection logic in KernelB
//    (L1S2, L1S4, ...) assumes 2-cycle symmetry. GLV introduces 6-cycles
//    via the cube-root structure of phi (phi^3 = id, so a kang cycling
//    between (P, phi(P), phi^2(P)) is an L1S3 loop). This MUST be added
//    to the loop catcher in KernelB.
//
// 4. KernelA hot path change required:
//    - Pull a 10-bit jump index (instead of 9). The 10th bit means
//      "apply phi: jmp_x' = MulModP(beta, jmp_x)".
//    - The distance update uses a different precomputed d_i' = lambda * d_i.
//      This is precomputed CPU-side and stored in Jumps1 alongside d_i.
//      Cost on GPU = zero extra arith for distance.
//    - Per-jump overhead: 1 conditional MulModP by beta. Cost ~10% of one
//      iteration of the EC step. Net positive if K reduction > 10%.
//
// 5. Open question: SOTA K=1.15 assumes y-symmetry alone. Whether GLV
//    pushes K toward 1.05 (consistent with sqrt(2)/2 in the random walk
//    asymptotic) or only ~1.10 (correlation effect) needs Monte Carlo
//    simulation before committing to a full KernelA rewrite. The Python
//    reference (Ec.cpp's CPU walk) is the right place to prototype.
//
// ============================================================================
// What this header provides
// ============================================================================
// - secp256k1 GLV constants (beta in F_p, lambda in F_n).
// - GPU device helper: MulByBeta(x) — multiply an x-coordinate by beta.
// - CPU helper: precompute lambda * d_i mod n for jump distances.
//
// Nothing here is yet wired into KernelA. See PATCH_KERNELA_GLV.md
// (or the inline comments in RCGpuCore.cu marked "GLV PATCH POINT")
// for the integration plan.

#pragma once

#include "defs.h"

// beta in F_p, the cube root of 1 used in the endomorphism phi
// phi: (x, y) -> (beta * x, y). Reference: Hankerson 3.5.
#define GLV_BETA_0    0xC1396C28719501EEull
#define GLV_BETA_1    0x9CF0497512F58995ull
#define GLV_BETA_2    0x6E64479EAC3434E9ull
#define GLV_BETA_3    0x7AE96A2B657C0710ull

// lambda in F_n (group order), the cube root of 1 in the scalar field.
// For any P on secp256k1: lambda * P = phi(P).
// Note: the order n of secp256k1 is 256-bit, so lambda is a 256-bit scalar.
#define GLV_LAMBDA_0  0xDF02967C1B23BD72ull
#define GLV_LAMBDA_1  0x122E22EA20816678ull
#define GLV_LAMBDA_2  0xA5261C028812645Aull
#define GLV_LAMBDA_3  0x5363AD4CC05C30E0ull

#ifdef __CUDACC__

#include "RCGpuUtils.h"

// Multiply a 256-bit x-coordinate by beta in F_p, producing beta*x mod p.
// Reuses the existing MulModP. Constant beta is staged in local registers
// to let nvcc inline-fold what it can.
__device__ __forceinline__ void MulByBeta(u64* res, u64* x)
{
    __align__(16) u64 beta[4];
    beta[0] = GLV_BETA_0;
    beta[1] = GLV_BETA_1;
    beta[2] = GLV_BETA_2;
    beta[3] = GLV_BETA_3;
    MulModP(res, x, beta);
}

#endif // __CUDACC__

// ============================================================================
// Wiring sketch for KernelA (PATCH POINT 1, in RCGpuCore.cu around line 116)
// ============================================================================
//
// Original code in KernelA inner backwards-pass loop:
//
//     jmp_ind = x0[0] % JMP_CNT;
//     jmp_table = ((L1S2 >> group) & 1) ? jmp2_table : jmp1_table;
//     Copy_int4_x2(jmp_x, jmp_table + 8 * jmp_ind);
//     Copy_int4_x2(jmp_y, jmp_table + 8 * jmp_ind + 4);
//
// GLV-enabled version (proposed):
//
//     u32 raw = (u32)(x0[0]);
//     jmp_ind = raw % JMP_CNT;          // 9 bits
//     u32 glv_bit = (raw >> 9) & 1;     // 10th bit — apply phi or not
//     jmp_table = ((L1S2 >> group) & 1) ? jmp2_table : jmp1_table;
//     Copy_int4_x2(jmp_x, jmp_table + 8 * jmp_ind);
//     Copy_int4_x2(jmp_y, jmp_table + 8 * jmp_ind + 4);
//     if (glv_bit) {
//         __align__(16) u64 betax[4];
//         MulByBeta(betax, jmp_x);
//         Copy_u64_x4(jmp_x, betax);
//     }
//     // jmp_y is unchanged by phi
//     // jmp_ind storage in JumpsList needs glv_bit too — see PATCH POINT 2
//
// ============================================================================
// Wiring sketch for KernelB (PATCH POINT 2, in DO_ITER)
// ============================================================================
//
// The distance update needs to choose between d_i and lambda*d_i depending
// on glv_bit. CPU-side precompute populates EcJumps1[i].dist_lambda so the
// GPU just picks the right precomputed vector:
//
//     u64* jmp_d = (d_cur & JMP2_FLAG) ? jmp2_d : jmp1_d;
//     u64* jmp_d_pick = (d_cur & GLV_FLAG) ? (jmp_d_lambda + 4 * (d_cur & JMP_MASK))
//                                          : (jmp_d        + 4 * (d_cur & JMP_MASK));
//
// where GLV_FLAG = 0x1000 (next free flag bit) and JumpsList encoding
// becomes: bits 0..8 = jmp_ind, bit 9 = unused / future,
// bits 12, 13, 14, 15 = GLV_FLAG, JMP2_FLAG, INV_FLAG, DP_FLAG.
//
// ============================================================================
// CPU-side: GenerateRndDistances + jump-table prep
// ============================================================================
// In GpuKang.cpp::Prepare, after EcJumps1[i] is set up, compute
// dist_lambda[i] = (lambda * EcJumps1[i].dist) mod n and upload it as a
// second table Jumps1_lambda. The GPU reads from Jumps1 or Jumps1_lambda
// based on glv_bit.
//
// ============================================================================
// Loop catcher (PATCH POINT 3, KernelB)
// ============================================================================
// Add detection for 3-cycles (phi^3=id implies a kang oscillating between
// {P, phi P, phi^2 P} forms an L1S3 loop). The existing L1S2 logic
// catches even cycles via JMP2_FLAG retry. For L1S3, a new escape table
// (Jumps4? or fold into Jumps3) is needed.
