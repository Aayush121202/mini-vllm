// Decode attention that reads K/V through the block table, in place.
//
// One thread block per (sequence, KV head). The block serves every query head that
// shares the KV head (GQA), so each K/V element is read from memory once and used
// `group` times. Warps take alternate context tokens; a warp's 32 lanes split head_dim.
// Softmax is a single pass with a running max and sum in fp32 (online softmax), and the
// warps' partial results are merged through shared memory at the end.
//
// No host synchronisation and only the current stream, so it can be captured in a CUDA
// graph.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>

namespace {

constexpr int kWarp = 32;
constexpr int kNumWarps = 4;
constexpr int kMaxGroup = 8;  // query heads per KV head

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int offset = kWarp / 2; offset > 0; offset /= 2) {
    x += __shfl_xor_sync(0xffffffff, x, offset);
  }
  return x;
}

template <typename scalar_t, int HEAD_DIM>
__global__ void __launch_bounds__(kNumWarps * kWarp) paged_attention_decode_kernel(
    scalar_t* __restrict__ out,                // [B, Hq, D], contiguous
    const scalar_t* __restrict__ q,            // [B, Hq, D]
    const scalar_t* __restrict__ k_cache,      // [num_blocks, block_size, Hkv, D], contiguous
    const scalar_t* __restrict__ v_cache,      // same
    const int* __restrict__ block_tables,      // [B, max_blocks], contiguous
    const int* __restrict__ context_lens,      // [B]
    const int64_t q_stride_b, const int64_t q_stride_h,
    const int max_blocks, const int block_size, const int num_kv_heads, const int group,
    const float scale) {
  constexpr int kPerLane = HEAD_DIM / kWarp;
  const int seq = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const int num_heads = num_kv_heads * group;

  // Never walk past the table, whatever context_lens says.
  const int len = min(context_lens[seq], max_blocks * block_size);
  const int* table = block_tables + static_cast<int64_t>(seq) * max_blocks;

  float qr[kMaxGroup][kPerLane];
  float m[kMaxGroup], l[kMaxGroup], acc[kMaxGroup][kPerLane];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.f;
#pragma unroll
    for (int e = 0; e < kPerLane; ++e) {
      acc[g][e] = 0.f;
      qr[g][e] = 0.f;
      if (g < group) {
        const int head = kv_head * group + g;
        qr[g][e] = static_cast<float>(
                       q[seq * q_stride_b + head * q_stride_h + lane * kPerLane + e]) *
                   scale;
      }
    }
  }

  const int64_t token_stride = static_cast<int64_t>(num_kv_heads) * HEAD_DIM;
  const int64_t block_stride = token_stride * block_size;
  const int64_t head_offset = static_cast<int64_t>(kv_head) * HEAD_DIM + lane * kPerLane;

  for (int t = warp; t < len; t += kNumWarps) {
    const int64_t base = static_cast<int64_t>(table[t / block_size]) * block_stride +
                         (t % block_size) * token_stride + head_offset;
    float kr[kPerLane], vr[kPerLane];
#pragma unroll
    for (int e = 0; e < kPerLane; ++e) {
      kr[e] = static_cast<float>(k_cache[base + e]);
      vr[e] = static_cast<float>(v_cache[base + e]);
    }
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g < group) {
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < kPerLane; ++e) s += qr[g][e] * kr[e];
        s = warp_sum(s);
        const float m_new = fmaxf(m[g], s);
        const float correction = __expf(m[g] - m_new);  // 0 on the first token
        const float p = __expf(s - m_new);
        l[g] = l[g] * correction + p;
#pragma unroll
        for (int e = 0; e < kPerLane; ++e) acc[g][e] = acc[g][e] * correction + p * vr[e];
        m[g] = m_new;
      }
    }
  }

  // Merge the warps' partial softmax states.
  __shared__ float sm_m[kNumWarps][kMaxGroup];
  __shared__ float sm_l[kNumWarps][kMaxGroup];
  __shared__ float sm_acc[kNumWarps][kMaxGroup][HEAD_DIM];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    if (g < group) {
      if (lane == 0) {
        sm_m[warp][g] = m[g];
        sm_l[warp][g] = l[g];
      }
#pragma unroll
      for (int e = 0; e < kPerLane; ++e) sm_acc[warp][g][lane * kPerLane + e] = acc[g][e];
    }
  }
  __syncthreads();

  for (int i = threadIdx.x; i < group * HEAD_DIM; i += blockDim.x) {
    const int g = i / HEAD_DIM;
    const int d = i % HEAD_DIM;
    float m_all = -INFINITY;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) m_all = fmaxf(m_all, sm_m[w][g]);
    float l_all = 0.f, o = 0.f;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
      if (sm_m[w][g] != -INFINITY) {  // a warp that saw no token holds nothing
        const float f = __expf(sm_m[w][g] - m_all);
        l_all += sm_l[w][g] * f;
        o += sm_acc[w][g][d] * f;
      }
    }
    const int head = kv_head * group + g;
    out[(static_cast<int64_t>(seq) * num_heads + head) * HEAD_DIM + d] =
        static_cast<scalar_t>(l_all > 0.f ? o / l_all : 0.f);
  }
}

template <int HEAD_DIM>
void launch(torch::Tensor& out, const torch::Tensor& q, const torch::Tensor& k_cache,
            const torch::Tensor& v_cache, const torch::Tensor& block_tables,
            const torch::Tensor& context_lens, int group, float scale) {
  const int batch = q.size(0);
  const int num_kv_heads = k_cache.size(2);
  const dim3 grid(batch, num_kv_heads);
  const dim3 block(kNumWarps * kWarp);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(), "paged_attention_decode",
      [&] {
        paged_attention_decode_kernel<scalar_t, HEAD_DIM><<<grid, block, 0, stream>>>(
            out.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(), k_cache.data_ptr<scalar_t>(),
            v_cache.data_ptr<scalar_t>(), block_tables.data_ptr<int>(),
            context_lens.data_ptr<int>(), q.stride(0), q.stride(1), block_tables.size(1),
            k_cache.size(1), num_kv_heads, group, scale);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

torch::Tensor paged_attention_decode(torch::Tensor q, torch::Tensor k_cache,
                                     torch::Tensor v_cache, torch::Tensor block_tables,
                                     torch::Tensor context_lens, double scale) {
  TORCH_CHECK(q.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() && block_tables.is_cuda() &&
                  context_lens.is_cuda(),
              "paged_attention_decode: every tensor must be on CUDA");
  TORCH_CHECK(q.dim() == 3, "q must be [batch, num_heads, head_dim]");
  TORCH_CHECK(k_cache.dim() == 4, "k_cache must be [num_blocks, block_size, kv_heads, head_dim]");
  TORCH_CHECK(v_cache.sizes() == k_cache.sizes(), "v_cache must have k_cache's shape");
  TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "caches must be contiguous");
  TORCH_CHECK(q.scalar_type() == k_cache.scalar_type() &&
                  q.scalar_type() == v_cache.scalar_type(),
              "q, k_cache and v_cache must share a dtype");
  TORCH_CHECK(q.stride(2) == 1, "q's head_dim must be contiguous");
  TORCH_CHECK(block_tables.dim() == 2 && block_tables.scalar_type() == at::kInt &&
                  block_tables.is_contiguous(),
              "block_tables must be a contiguous [batch, max_blocks] int32 tensor");
  TORCH_CHECK(context_lens.dim() == 1 && context_lens.scalar_type() == at::kInt &&
                  context_lens.is_contiguous(),
              "context_lens must be a contiguous [batch] int32 tensor");
  const int64_t batch = q.size(0), num_heads = q.size(1), head_dim = q.size(2);
  const int64_t num_kv_heads = k_cache.size(2);
  TORCH_CHECK(k_cache.size(3) == head_dim, "q and the caches disagree on head_dim");
  TORCH_CHECK(block_tables.size(0) == batch && context_lens.size(0) == batch,
              "block_tables and context_lens need one row per sequence");
  TORCH_CHECK(num_heads % num_kv_heads == 0, "num_heads must be a multiple of kv_heads");
  const int group = num_heads / num_kv_heads;
  TORCH_CHECK(group <= kMaxGroup, "at most ", kMaxGroup, " query heads per KV head");

  const c10::cuda::CUDAGuard guard(q.device());
  auto out = torch::empty({batch, num_heads, head_dim}, q.options());
  if (batch == 0) return out;
  const float s = static_cast<float>(scale);
  if (head_dim == 64) {
    launch<64>(out, q, k_cache, v_cache, block_tables, context_lens, group, s);
  } else if (head_dim == 128) {
    launch<128>(out, q, k_cache, v_cache, block_tables, context_lens, group, s);
  } else {
    TORCH_CHECK(false, "head_dim must be 64 or 128, got ", head_dim);
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("paged_attention_decode", &paged_attention_decode,
        "Decode attention over a paged KV cache (CUDA)");
}
