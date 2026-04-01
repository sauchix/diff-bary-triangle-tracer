/*
 Copyright (c) 2025 Changhe Liu
 Licensed under the Apache License, Version 2.0.

 For inquiries contact lch01234@gmail.com
*/

#include "auxiliary.h"
#include "closestk.h"
#include "common.h"
#include "params.h"
#include "vecmath.h"
#include "vector_functions.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_types.h>

extern "C" {
__constant__ Params params;
}

static __forceinline__ __device__ void addCoeffGrd(float3 *coefficientsGrad, int idx, const float3 &val) {
  atomicAdd(&coefficientsGrad[idx].x, val.x);
  atomicAdd(&coefficientsGrad[idx].y, val.y);
  atomicAdd(&coefficientsGrad[idx].z, val.z);
}

// Backward pass for conversion of spherical harmonics to RGB for
// each Triangle.
__device__ __inline__ void computeColorFromSHBwd(
    const int idx, // primitive index
    const int deg,
    const int max_coeffs,
    const float3 dir_orig,
    const float *shs,
    const bool *clamped,
    const float dL_dcolor[3],
    float3 *dL_dshs) {

  float3 dir = dir_orig / length(dir_orig);
  float3 dL_dRGB = make_float3(dL_dcolor[0], dL_dcolor[1], dL_dcolor[2]);
  dL_dRGB.x *= clamped[0] ? 0 : 1;
  dL_dRGB.y *= clamped[1] ? 0 : 1;
  dL_dRGB.z *= clamped[2] ? 0 : 1;

  float x = dir.x;
  float y = dir.y;
  float z = dir.z;

  // Target location for this Gaussian to write SH gradients to
  float3 *dL_dsh = dL_dshs + idx * max_coeffs;

  // No tricks here, just high school-level calculus.
  float dRGBdsh0 = SH_C0;
  addCoeffGrd(dL_dsh, 0, dRGBdsh0 * dL_dRGB); // dL_dsh0
  if (deg > 0) {
    float dRGBdsh1 = -SH_C1 * y;
    float dRGBdsh2 = SH_C1 * z;
    float dRGBdsh3 = -SH_C1 * x;
    addCoeffGrd(dL_dsh, 1, dRGBdsh1 * dL_dRGB);
    addCoeffGrd(dL_dsh, 2, dRGBdsh2 * dL_dRGB);
    addCoeffGrd(dL_dsh, 3, dRGBdsh3 * dL_dRGB);

    if (deg > 1) {
      float xx = x * x, yy = y * y, zz = z * z;
      float xy = x * y, yz = y * z, xz = x * z;

      float dRGBdsh4 = SH_C2[0] * xy;
      float dRGBdsh5 = SH_C2[1] * yz;
      float dRGBdsh6 = SH_C2[2] * (2.f * zz - xx - yy);
      float dRGBdsh7 = SH_C2[3] * xz;
      float dRGBdsh8 = SH_C2[4] * (xx - yy);

      addCoeffGrd(dL_dsh, 4, dRGBdsh4 * dL_dRGB);
      addCoeffGrd(dL_dsh, 5, dRGBdsh5 * dL_dRGB);
      addCoeffGrd(dL_dsh, 6, dRGBdsh6 * dL_dRGB);
      addCoeffGrd(dL_dsh, 7, dRGBdsh7 * dL_dRGB);
      addCoeffGrd(dL_dsh, 8, dRGBdsh8 * dL_dRGB);

      if (deg > 2) {
        float dRGBdsh9 = SH_C3[0] * y * (3.f * xx - yy);
        float dRGBdsh10 = SH_C3[1] * xy * z;
        float dRGBdsh11 = SH_C3[2] * y * (4.f * zz - xx - yy);
        float dRGBdsh12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
        float dRGBdsh13 = SH_C3[4] * x * (4.f * zz - xx - yy);
        float dRGBdsh14 = SH_C3[5] * z * (xx - yy);
        float dRGBdsh15 = SH_C3[6] * x * (xx - 3.f * yy);

        addCoeffGrd(dL_dsh, 9, dRGBdsh9 * dL_dRGB);
        addCoeffGrd(dL_dsh, 10, dRGBdsh10 * dL_dRGB);
        addCoeffGrd(dL_dsh, 11, dRGBdsh11 * dL_dRGB);
        addCoeffGrd(dL_dsh, 12, dRGBdsh12 * dL_dRGB);
        addCoeffGrd(dL_dsh, 13, dRGBdsh13 * dL_dRGB);
        addCoeffGrd(dL_dsh, 14, dRGBdsh14 * dL_dRGB);
        addCoeffGrd(dL_dsh, 15, dRGBdsh15 * dL_dRGB);
      }
    }
  }
}

__device__ __inline__ void computeWindowFuncBaryBwd(
    const float3 ray_org,
    const float3 ray_dir,
    const int prim_idx,
    const int prim_vert_offset,
    const float3 *vertices,
    const float3 hit_p,
    const float dL_dCx,
    const float Cx,
    const float min_bary,
    const float bary_coords[3],
    const float *sigmas,
    const float3 dL_dnormal3D,
    float *dL_dsigma,
    float3 *dL_dtriangle,
    const int pix_id) {

  const float3 A = vertices[prim_vert_offset];
  const float3 B = vertices[prim_vert_offset + 1];
  const float3 C = vertices[prim_vert_offset + 2];

  float sigma = sigmas[prim_idx];

  // Gradient through Cx = normalized_bary^sigma
  float normalized_bary = fminf(1.0f, 3.0f * min_bary);
  float dL_dmin_bary = 0.0f;
  if (min_bary > 1e-8f && normalized_bary < 1.0f) {
    dL_dmin_bary = dL_dCx * sigma * __powf(normalized_bary, sigma - 1.0f) * 3.0f;
  }

  // Which barycentric was min
  int min_idx = 0;
  if (bary_coords[1] < bary_coords[min_idx]) min_idx = 1;
  if (bary_coords[2] < bary_coords[min_idx]) min_idx = 2;

  // n = cross(B-A, C-A), denom = dot(n, n)
  float3 n = cross(B - A, C - A);
  float denom = dot(n, n);
  if (denom < 1e-24f) return;
  float inv_denom = 1.0f / denom;

  // Numerators: s_j = dot(cross(ej1, ej2), n)
  // u = dot(cross(B-P, C-P), n) / denom
  // v = dot(cross(C-P, A-P), n) / denom
  // w = 1 - u - v

  // We need d(bary[min_idx])/d(A,B,C)
  // bary_j = s_j / denom  where s_j = dot(sub_cross_j, n)
  // d(bary_j)/dX = [d(s_j)/dX * denom - s_j * d(denom)/dX] / denom^2
  //              = d(s_j)/dX / denom - bary_j * d(denom)/dX / denom

  float3 dL_dA = {0,0,0}, dL_dB = {0,0,0}, dL_dC = {0,0,0};

  // For w = 1 - u - v, gradient is -dL_du - dL_dv
  // But easier: handle each case directly

  if (min_idx == 0) {
    // u = dot(cross(B-P, C-P), n) / denom
    // sub_cross = cross(B-P, C-P)
    // s = dot(sub_cross, n)
    float3 sub_cross = cross(B - hit_p, C - hit_p);
    float s = dot(sub_cross, n);

    // d(s)/dB: s = dot(cross(B-P, C-P), n)
    // d(cross(B-P, C-P))/dB = skew(-(C-P))
    // d(s)/dB = (C-P) x n  (from cross product derivative in dot)
    // But also n depends on B: n = cross(B-A, C-A)
    // d(n)/dB = skew(-(C-A))
    // d(s)/dB_via_n = sub_cross x (-(C-A))... no
    // d(dot(f,g))/dx = dot(df/dx, g) + dot(f, dg/dx)

    // d(sub_cross)/dB: sub_cross = cross(B-P, C-P)
    // d/dB = -skew(C-P) => result is cross(v, C-P) for input v
    // dot(d(sub_cross)/dB, n) = dot(cross(?, C-P), n) -- need adjoint form
    // For f = dot(cross(a,b), c): df/da = cross(b, c)
    // So d(s)/dB where a=B-P: ds/dB = cross(C-P, n)
    float3 ds_dB = cross(C - hit_p, n);

    // Also n depends on B: dn/dB = -skew(C-A) => for dot(sub_cross, dn/dB):
    // dot(sub_cross, cross(v, C-A)) -- adjoint: cross(C-A, sub_cross)
    // dn/dB acts on sub_cross: contribution = cross(C-A, sub_cross)... 
    // Actually: d(dot(f,n))/dB_via_n = dot(f, dn/dB)
    // dn/dB: n=cross(B-A,C-A), dn/dB_i affects via skew
    // For f=sub_cross: dot(sub_cross, dn/dB) 
    // Since n=cross(B-A, C-A), dn/dB = skew(-(C-A)) applied to identity
    // dot(sub_cross, cross(dB, -(C-A))) = dot(cross(sub_cross, -(C-A)), dB)... 
    // = -cross(sub_cross, C-A) dot dB
    // Hmm let me use the identity: d/dB[dot(f, cross(B-A, g))] = cross(g, f)
    // where g = C-A, f = sub_cross
    float3 ds_dB_via_n = cross(C - A, sub_cross);

    float3 total_ds_dB = ds_dB + ds_dB_via_n;

    // d(s)/dC: sub_cross = cross(B-P, C-P)
    // d(sub_cross)/dC: for cross(a, C-P), d/dC = skew(a) => cross(B-P, ?)
    // dot(d(sub_cross)/dC, n): d(dot(cross(a,b),c))/db = cross(c, a)
    float3 ds_dC = cross(n, B - hit_p);

    // n also depends on C: n=cross(B-A, C-A)
    // d/dC[dot(sub_cross, cross(B-A, C-A))] = cross(sub_cross, B-A)
    // Wait: d/dC[dot(f, cross(g, C-A))] where g=B-A, f=sub_cross
    // = cross(f, g) ... no
    // = dot(f, cross(g, dC)) = dot(cross(g, f)^T, dC)... 
    // Hmm: d/dC[dot(f, cross(g, C-A))] = -cross(g, f)
    // Actually: cross(g, C-A), d/dC = skew(g), so dot(f, skew(g) dC) = -cross(g,f) . dC
    float3 ds_dC_via_n = -cross(B - A, sub_cross);

    float3 total_ds_dC = ds_dC + ds_dC_via_n;

    // d(s)/dA: sub_cross doesn't depend on A, but n does
    // n = cross(B-A, C-A), dn/dA = -skew(-(C-A)) + ... 
    // dn/dA = skew(C-A) - skew(B-A)... no
    // n = cross(B-A, C-A). Let e1=B-A, e2=C-A. de1/dA=-I, de2/dA=-I
    // dn/dA = cross(-I, e2) + cross(e1, -I) = -skew(e2) - skew(e1)^T... 
    // Easier: d/dA[dot(f, cross(B-A, C-A))]
    // = dot(f, cross(-1, C-A)) + dot(f, cross(B-A, -1))
    // = -dot(f, cross(I, C-A)) - dot(f, cross(B-A, I))
    // = -cross(C-A, f) - cross(f, B-A)
    // = -cross(C-A, f) + cross(B-A, f)
    // = cross(B-A-(C-A), f) = cross(B-C, f)
    float3 ds_dA = cross(B - C, sub_cross);

    float3 total_ds_dA = ds_dA;

    // d(denom)/dX: denom = dot(n, n) = |n|^2
    // d(denom)/dA = 2*dot(n, dn/dA) => 2*cross(B-C, n) (same identity)
    float3 ddenom_dA = 2.0f * cross(B - C, n);
    float3 ddenom_dB = 2.0f * cross(C - A, n);
    float3 ddenom_dC = 2.0f * (-cross(B - A, n));

    // d(bary)/dX = ds/dX / denom - bary * ddenom/dX / denom
    float bary_val = bary_coords[min_idx];
    dL_dA += dL_dmin_bary * (total_ds_dA * inv_denom - bary_val * ddenom_dA * inv_denom);
    dL_dB += dL_dmin_bary * (total_ds_dB * inv_denom - bary_val * ddenom_dB * inv_denom);
    dL_dC += dL_dmin_bary * (total_ds_dC * inv_denom - bary_val * ddenom_dC * inv_denom);

  } else if (min_idx == 1) {
    // v = dot(cross(C-P, A-P), n) / denom
    float3 sub_cross = cross(C - hit_p, A - hit_p);
    float s = dot(sub_cross, n);

    // ds/dA: sub_cross depends on A (second arg), n depends on A
    // d(dot(cross(a, A-P), n))/dA where a=C-P
    // = cross(n, a) [from d(cross(a,b))/db dot c = cross(c,a)]
    float3 ds_dA_sub = cross(n, C - hit_p);
    // via n: d/dA[dot(f, cross(B-A, C-A))] = cross(B-C, f)
    float3 ds_dA_n = cross(B - C, sub_cross);
    float3 total_ds_dA = ds_dA_sub + ds_dA_n;

    // ds/dC: sub_cross depends on C (first arg), n depends on C
    float3 ds_dC_sub = cross(A - hit_p, n);
    float3 ds_dC_n = -cross(B - A, sub_cross);
    float3 total_ds_dC = ds_dC_sub + ds_dC_n;

    // ds/dB: sub_cross doesn't depend on B, only n does
    float3 ds_dB = cross(C - A, sub_cross);
    float3 total_ds_dB = ds_dB;

    float3 ddenom_dA = 2.0f * cross(B - C, n);
    float3 ddenom_dB = 2.0f * cross(C - A, n);
    float3 ddenom_dC = 2.0f * (-cross(B - A, n));

    float bary_val = bary_coords[min_idx];
    dL_dA += dL_dmin_bary * (total_ds_dA * inv_denom - bary_val * ddenom_dA * inv_denom);
    dL_dB += dL_dmin_bary * (total_ds_dB * inv_denom - bary_val * ddenom_dB * inv_denom);
    dL_dC += dL_dmin_bary * (total_ds_dC * inv_denom - bary_val * ddenom_dC * inv_denom);

  } else {
    // w = 1 - u - v, so dw/dX = -du/dX - dv/dX
    // Easier to compute du and dv gradients and negate

    float3 sub_cross_u = cross(B - hit_p, C - hit_p);
    float3 sub_cross_v = cross(C - hit_p, A - hit_p);

    // du/dA, du/dB, du/dC (same as min_idx==0 case above)
    float3 du_dA = cross(B - C, sub_cross_u);
    float3 du_dB = cross(C - hit_p, n) + cross(C - A, sub_cross_u);
    float3 du_dC = cross(n, B - hit_p) - cross(B - A, sub_cross_u);

    // dv/dA, dv/dB, dv/dC (same as min_idx==1 case above)
    float3 dv_dA = cross(n, C - hit_p) + cross(B - C, sub_cross_v);
    float3 dv_dB = cross(C - A, sub_cross_v);
    float3 dv_dC = cross(A - hit_p, n) - cross(B - A, sub_cross_v);

    float3 ddenom_dA = 2.0f * cross(B - C, n);
    float3 ddenom_dB = 2.0f * cross(C - A, n);
    float3 ddenom_dC = 2.0f * (-cross(B - A, n));

    float u_val = bary_coords[0];
    float v_val = bary_coords[1];
    float w_val = bary_coords[2];

    // dw/dX = -du/dX - dv/dX (for numerator part)
    // But through quotient: w = 1 - s_u/denom - s_v/denom
    // dw/dX = -(ds_u/dX + ds_v/dX)/denom + (u+v) * ddenom/dX / denom
    //       = -(ds_u/dX + ds_v/dX)/denom + (1-w) * ddenom/dX / denom

    float3 dw_dA = -(du_dA + dv_dA) * inv_denom + (1.0f - w_val) * ddenom_dA * inv_denom;
    float3 dw_dB = -(du_dB + dv_dB) * inv_denom + (1.0f - w_val) * ddenom_dB * inv_denom;
    float3 dw_dC = -(du_dC + dv_dC) * inv_denom + (1.0f - w_val) * ddenom_dC * inv_denom;

    dL_dA += dL_dmin_bary * dw_dA;
    dL_dB += dL_dmin_bary * dw_dB;
    dL_dC += dL_dmin_bary * dw_dC;
  }

  // Normal gradient (unchanged)
  {
    float3 N = normalize(n);
    float dN_dn[9];
    dnormvdv(N, n, dN_dn);
    float3 dL_dn = vecmat3x3(dL_dnormal3D, dN_dn);

    float dn_dp1[9], dn_dp2[9], dn_dp3[9];
    skew3x3(C - B, dn_dp1);
    skew3x3(A - C, dn_dp2);
    skew3x3(B - A, dn_dp3);

    dL_dA += vecmat3x3(dL_dn, dn_dp1);
    dL_dB += vecmat3x3(dL_dn, dn_dp2);
    dL_dC += vecmat3x3(dL_dn, dn_dp3);
  }

  addCoeffGrd(dL_dtriangle, prim_vert_offset + 0, dL_dA);
  addCoeffGrd(dL_dtriangle, prim_vert_offset + 1, dL_dB);
  addCoeffGrd(dL_dtriangle, prim_vert_offset + 2, dL_dC);
}

__device__ __inline__ void traceChunkBwd(
    const int pix_id,
    const OptixTraversableHandle &gas_handle,
    const int W,
    const int H,
    const float3 ray_org,
    const float3 ray_dir,
    const float *out_color,
    const float *out_others,
    const float3 *vertices,
    const int *num_points_per_triangle,
    const int *cumsum_of_points_per_triangle,
    const float *sigmas,
    const float *shs,
    const int sh_degree,
    const int max_coeffs,
    const float *opacities,
    const float *dL_dpixels,
    const float *dL_dothers,
    float *dL_dtriangle,
    float *dL_dopacity,
    float *dL_dsigma,
    float *dL_dsh) {

  float final_depth = out_others[pix_id + DEPTH_OFFSET * H * W];
  float3 final_normal = make_float3(
      out_others[pix_id + (NORMAL_OFFSET + 0) * H * W],
      out_others[pix_id + (NORMAL_OFFSET + 1) * H * W],
      out_others[pix_id + (NORMAL_OFFSET + 2) * H * W]);

  float final_color[3];
  for (int ch = 0; ch < 3; ch++)
    final_color[ch] = out_color[ch * H * W + pix_id];

  float dL_dpixel[3];
  for (int ch = 0; ch < 3; ch++)
    dL_dpixel[ch] = dL_dpixels[ch * H * W + pix_id];

  float dL_ddepth = dL_dothers[DEPTH_OFFSET * H * W + pix_id];

  float3 dL_dnormal2D = make_float3(
      dL_dothers[(NORMAL_OFFSET + 0) * H * W + pix_id],
      dL_dothers[(NORMAL_OFFSET + 1) * H * W + pix_id],
      dL_dothers[(NORMAL_OFFSET + 2) * H * W + pix_id]);

  float C[3] = {0.f};
  float N[3] = {0.f}; // normal
  float D = 0.f;      // depth

  uint32_t contributor = 0;
  float T = 1.0f;
  float last_hit_t = 0.f;
  RayPayload payload;

  while (true) {
    trace(gas_handle, ray_org, ray_dir, payload, last_hit_t, far_n);
    for (int i = 0; i < CHUNK_SIZE; i++) {
      RayHit hit = payload[i];
      if (hit.prim_index == RayHit::invalid_id) {
        return;
      }

      contributor++;

      int prim_idx = hit.prim_index;
      float hit_t = hit.t;
      last_hit_t = fmaxf(last_hit_t + STEP_EPSILON, hit_t);
      if (hit_t < near_n) 
        continue;

      int cumsum_for_triangle = cumsum_of_points_per_triangle[prim_idx];
      int prim_vert_offset = cumsum_for_triangle;

      float3 hit_p = ray_org + hit_t * ray_dir;
      float Cx = 1.f;
      float3 face_normal = {0};
      float min_bary = 0.f;
      float bary_coords[3] = {0.f};
      computeWindowFuncBary(
          prim_idx, prim_vert_offset, vertices, hit_p, sigmas,
          Cx, face_normal, min_bary, bary_coords);

      const float opacity = opacities[prim_idx];

      float alpha = min(0.99f, opacity * Cx);
      if (alpha < 1.0f / 255.0f)
        continue;

      float test_T = T * (1 - alpha);
      if (test_T < 0.0001f) {
        return;
      }

      float blending_weight = alpha * T;

      bool clamped[3];
      float3 col = computeColorFromSH(prim_idx, sh_degree, max_coeffs, ray_dir, shs, clamped);
      blendf3(C, col, blending_weight);
      blendf3(N, face_normal, blending_weight);
      D += blending_weight * hit_t;

      float dL_dcolor[3];
      float c[3] = {col.x, col.y, col.z};
      float dL_dalpha = 0.0f;
      float inv_1_alpha = 1.0f / (1.0f - alpha);
      for (int ch = 0; ch < 3; ch++) {
        const float dL_dchannel = dL_dpixel[ch];
        dL_dcolor[ch] = dL_dchannel * blending_weight;
        dL_dalpha += dL_dchannel * (T * c[ch] - (final_color[ch] - C[ch]) * inv_1_alpha);
      }

      dL_dalpha += dL_ddepth * (T * hit_t - (final_depth - D) * inv_1_alpha);

      float3 Nf3 = {N[0], N[1], N[2]};
      dL_dalpha += sumf3(dL_dnormal2D * (T * face_normal - (final_normal - Nf3) * inv_1_alpha));

      atomicAdd(&(dL_dopacity[prim_idx]), dL_dalpha * Cx);

      // NEW: sigma gradient using min_bary instead of phi_final
      const float dL_dCx = opacity * dL_dalpha;
      float normalized_bary = fminf(1.0f, 3.0f * min_bary);
      if (normalized_bary > 1e-8f) {
        float dL_dsigma_value = dL_dCx * Cx * __logf(normalized_bary);
        atomicAdd(&dL_dsigma[prim_idx], dL_dsigma_value);
      }

      // NEW: call barycentric backward (no dL_dphi_x needed anymore)
      float3 dL_dnormal = dL_dnormal2D * blending_weight;
      computeWindowFuncBaryBwd(
          ray_org, ray_dir, prim_idx, prim_vert_offset,
          vertices, hit_p,
          dL_dCx, Cx, min_bary, bary_coords, sigmas,
          dL_dnormal, dL_dsigma,
          (float3 *)dL_dtriangle, pix_id);

      if (shs != nullptr) {
        computeColorFromSHBwd(prim_idx, sh_degree, max_coeffs, ray_dir, shs, clamped, dL_dcolor, (float3 *)dL_dsh);
      }

      T = test_T;
    }
  }
}

extern "C" __global__ void __anyhit__ah() {
  anyhit();
}

extern "C" __global__ void __raygen__rg() {
  const uint3 idx = optixGetLaunchIndex();
  const uint3 dim = optixGetLaunchDimensions();

  int W = dim.x;
  int H = dim.y;

  uint32_t pix_id = idx.y * W + idx.x;

  float3 ray_org = params.ray_org[pix_id];
  float3 ray_dir = params.ray_dir[pix_id];

  traceChunkBwd(
      pix_id,
      params.gas_handle,
      W,
      H,
      ray_org,
      ray_dir,
      params.out_color,
      params.out_others,
      params.vertices,
      params.num_points_per_triangle,
      params.cumsum_of_points_per_triangle,
      params.sigma,
      params.shs,
      params.sh_degree,
      params.M,
      params.opacities,
      params.dL_dpixels,
      params.dL_dothers,
      params.out_dL_dtriangle,
      params.out_dL_dopacity,
      params.out_dL_dsigma,
      params.out_dL_dsh);
}
