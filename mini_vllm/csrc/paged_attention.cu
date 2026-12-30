// Decode attention that reads K/V through the block table, in place.
//
// Each sequence's context is cut into partitions of kPartition tokens, and every
// (sequence, KV head, partition) gets its own thread block, so a short batch with a
// long context still spreads across the GPU (flash-decoding). A block serves every
// query head that shares its KV head (GQA), so each K/V element is read once and used
// `group` times.
//
// Inside a block, a token is handled by kLanes lanes that each load 16 bytes of it, so
// a warp works on several tokens at once. Scores go to shared memory first, every token
// independently; softmax max and sum are then taken once per head, and V is
// accumulated last. Nothing chains one token to the next.
//
// A context that fits in one partition is finished by the partition kernel itself.
// Otherwise each partition writes its (max, sum, normalised output) and a second kernel
// merges them. fp32 accumulation throughout. No host synchronisation and only the
// current stream, so it can be captured in a CUDA graph.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kWarp = 32;
constexpr int kNumWarps = 4;
constexpr int kThreads = kNumWarps * kWarp;
constexpr int kMaxGroup = 8;     // query heads per KV head
constexpr int kPartition = 256;  // context tokens per thread block

template <typename scalar_t, int N>
__device__ __forceinline__ void load16(const scalar_t* p, float (&out)[N]) {
  static_assert(N * sizeof(scalar_t) == 16, "one 16-byte load");
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const scalar_t* e = reinterpret_cast<const scalar_t*>(&raw);
#pragma unroll
  for (int i = 0; i < N; ++i) out[i] = static_cast<float>(e[i]);
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
  for (int o = kWarp / 2; o > 0; o /= 2) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o));
  return x;
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int o = kWarp / 2; o > 0; o /= 2) x += __shfl_xor_sync(0xffffffff, x, o);
  return x;
}

template <typename scalar_t, int HEAD_DIM>
__global__ void __launch_bounds__(kThreads) paged_attention_partition_kernel(
    scalar_t* __restrict__ out,           // [B, Hq, D]; written when part_out is null
    float* __restrict__ part_out,         // [B, Hq, P, D] normalised per partition, or null
    float* __restrict__ part_max,         // [B, Hq, P]
    float* __restrict__ part_sum,         // [B, Hq, P]
    const scalar_t* __restrict__ q,       // [B, Hq, D]
    const scalar_t* __restrict__ k_cache, // [num_blocks, block_size, Hkv, D], contiguous
    const scalar_t* __restrict__ v_cache, // same
    const int* __restrict__ block_tables, // [B, max_blocks], contiguous
    const int* __restrict__ context_lens, // [B]
    const int64_t q_stride_b, const int64_t q_stride_h, const int max_blocks,
    const int block_size, const int num_kv_heads, const int group, const int num_partitions,
    const float scale) {
  constexpr int kVec = 16 / sizeof(scalar_t);      // elements per 16-byte load
  constexpr int kLanes = HEAD_DIM / kVec;          // lanes per token
  static_assert(kLanes <= kWarp && kWarp % kLanes == 0, "a token must fit in a warp");
  constexpr int kTokPerWarp = kWarp / kLanes;
  constexpr int kTokPerIter = kTokPerWarp * kNumWarps;

  const int seq = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int part = blockIdx.z;
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const int sub = lane / kLanes;  // which of the warp's tokens this lane works on
  const int sl = lane % kLanes;   // which 16-byte slice of that token
  const int num_heads = num_kv_heads * group;

  // Never walk past the table, whatever context_lens says.
  const int len = min(context_lens[seq], max_blocks * block_size);
  const int start = part * kPartition;
  if (start >= len) {  // the same for the whole block, so no barrier is skipped unevenly
    if (part == 0 && part_out == nullptr) {  // an empty context: zeros, as the reference
      for (int i = threadIdx.x; i < group * HEAD_DIM; i += kThreads) {
        const int head = kv_head * group + i / HEAD_DIM;
        out[(static_cast<int64_t>(seq) * num_heads + head) * HEAD_DIM + i % HEAD_DIM] =
            static_cast<scalar_t>(0.f);
      }
    }
    return;
  }
  const int n = min(kPartition, len - start);
  const int* table = block_tables + static_cast<int64_t>(seq) * max_blocks;

  __shared__ float s_p[kMaxGroup][kPartition];  // scores, then probabilities
  __shared__ float s_max[kMaxGroup];
  __shared__ float s_sum[kMaxGroup];
  __shared__ float s_acc[kNumWarps][kMaxGroup][HEAD_DIM];

  float qr[kMaxGroup][kVec];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
#pragma unroll
    for (int e = 0; e < kVec; ++e) {
      qr[g][e] = 0.f;
      if (g < group) {
        const int head = kv_head * group + g;
        qr[g][e] = static_cast<float>(
                       q[seq * q_stride_b + head * q_stride_h + sl * kVec + e]) * scale;
      }
    }
  }

  const int64_t token_stride = static_cast<int64_t>(num_kv_heads) * HEAD_DIM;
  const int64_t block_stride = token_stride * block_size;
  const int64_t head_offset = static_cast<int64_t>(kv_head) * HEAD_DIM + sl * kVec;
  auto offset_of = [&](int i) {
    const int t = start + i;
    return static_cast<int64_t>(table[t / block_size]) * block_stride +
           (t % block_size) * token_stride + head_offset;
  };

  // 1. Scores. The loop bound is the same across a warp, so every lane reaches the
  // shuffles; lanes whose token is past the end compute on zeros and store nothing.
  for (int i0 = warp * kTokPerWarp; i0 < n; i0 += kTokPerIter) {
    const int i = i0 + sub;
    const bool valid = i < n;
    float kr[kVec];
    if (valid) {
      load16(k_cache + offset_of(i), kr);
    } else {
#pragma unroll
      for (int e = 0; e < kVec; ++e) kr[e] = 0.f;
    }
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g < group) {
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < kVec; ++e) s += qr[g][e] * kr[e];
#pragma unroll
        for (int o = kLanes / 2; o > 0; o /= 2) s += __shfl_xor_sync(0xffffffff, s, o);
        if (valid && sl == 0) s_p[g][i] = s;
      }
    }
  }
  __syncthreads();

  // 2. Softmax over the partition, one warp per head.
  for (int g = warp; g < group; g += kNumWarps) {
    float m = -INFINITY;
    for (int i = lane; i < n; i += kWarp) m = fmaxf(m, s_p[g][i]);
    m = warp_max(m);
    float l = 0.f;
    for (int i = lane; i < n; i += kWarp) {
      const float p = __expf(s_p[g][i] - m);
      s_p[g][i] = p;
      l += p;
    }
    l = warp_sum(l);
    if (lane == 0) {
      s_max[g] = m;
      s_sum[g] = l;
    }
  }
  __syncthreads();

  // 3. Probability-weighted V, each lane over its tokens and slice.
  float acc[kMaxGroup][kVec];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
#pragma unroll
    for (int e = 0; e < kVec; ++e) acc[g][e] = 0.f;
  }
  for (int i0 = warp * kTokPerWarp; i0 < n; i0 += kTokPerIter) {
    const int i = i0 + sub;
    if (i < n) {
      float vr[kVec];
      load16(v_cache + offset_of(i), vr);
#pragma unroll
      for (int g = 0; g < kMaxGroup; ++g) {
        if (g < group) {
          const float p = s_p[g][i];
#pragma unroll
          for (int e = 0; e < kVec; ++e) acc[g][e] += p * vr[e];
        }
      }
    }
  }
  // Sum the warp's tokens: lanes kLanes apart hold the same slice.
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    if (g < group) {
#pragma unroll
      for (int e = 0; e < kVec; ++e) {
#pragma unroll
        for (int o = kLanes; o < kWarp; o *= 2) {
          acc[g][e] += __shfl_xor_sync(0xffffffff, acc[g][e], o);
        }
        if (sub == 0) s_acc[warp][g][sl * kVec + e] = acc[g][e];
      }
    }
  }
  __syncthreads();

  // 4. Sum the warps, then finish or hand the partition to the merge kernel.
  for (int i = threadIdx.x; i < group * HEAD_DIM; i += kThreads) {
    const int g = i / HEAD_DIM;
    const int d = i % HEAD_DIM;
    float o = 0.f;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) o += s_acc[w][g][d];
    o /= s_sum[g];  // at least one token, so the sum is at least 1
    const int64_t row = static_cast<int64_t>(seq) * num_heads + kv_head * group + g;
    if (part_out == nullptr) {
      out[row * HEAD_DIM + d] = static_cast<scalar_t>(o);
    } else {
      const int64_t slot = row * num_partitions + part;
      part_out[slot * HEAD_DIM + d] = o;
      if (d == 0) {
        part_max[slot] = s_max[g];
        part_sum[slot] = s_sum[g];
      }
    }
  }
}

// One block per (sequence, query head), one thread per output element: rescale each
// partition by exp(its max - the overall max) and its sum, and combine.
template <typename scalar_t, int HEAD_DIM>
__global__ void __launch_bounds__(HEAD_DIM) paged_attention_merge_kernel(
    scalar_t* __restrict__ out, const float* __restrict__ part_out,
    const float* __restrict__ part_max, const float* __restrict__ part_sum,
    const int* __restrict__ context_lens, const int max_tokens, const int num_partitions) {
  const int seq = blockIdx.x;
  const int64_t row = static_cast<int64_t>(seq) * gridDim.y + blockIdx.y;
  const int d = threadIdx.x;
  const int len = min(context_lens[seq], max_tokens);
  const int used = (len + kPartition - 1) / kPartition;  // partitions that ran
  if (used <= 0) {
    out[row * HEAD_DIM + d] = static_cast<scalar_t>(0.f);
    return;
  }
  const int64_t first = row * num_partitions;
  float m = -INFINITY;
  for (int p = 0; p < used; ++p) m = fmaxf(m, part_max[first + p]);
  float w_all = 0.f, o = 0.f;
  for (int p = 0; p < used; ++p) {
    const float w = part_sum[first + p] * __expf(part_max[first + p] - m);
    w_all += w;
    o += w * part_out[(first + p) * HEAD_DIM + d];
  }
  out[row * HEAD_DIM + d] = static_cast<scalar_t>(o / w_all);
}

template <typename scalar_t, int HEAD_DIM>
void launch(torch::Tensor& out, const torch::Tensor& q, const torch::Tensor& k_cache,
            const torch::Tensor& v_cache, const torch::Tensor& block_tables,
            const torch::Tensor& context_lens, int group, float scale) {
  const int batch = q.size(0);
  const int num_heads = q.size(1);
  const int num_kv_heads = k_cache.size(2);
  const int max_blocks = block_tables.size(1);
  const int block_size = k_cache.size(1);
  const int max_tokens = max_blocks * block_size;
  // From the table's width, not the lengths, so the host never reads device memory.
  const int num_partitions = std::max(1, (max_tokens + kPartition - 1) / kPartition);
  const bool split = num_partitions > 1;

  torch::Tensor part_out, part_max, part_sum;
  if (split) {
    const auto f32 = q.options().dtype(at::kFloat);
    part_out = torch::empty({batch, num_heads, num_partitions, HEAD_DIM}, f32);
    part_max = torch::empty({batch, num_heads, num_partitions}, f32);
    part_sum = torch::empty({batch, num_heads, num_partitions}, f32);
  }
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  {
        const dim3 grid(batch, num_kv_heads, num_partitions);
        paged_attention_partition_kernel<scalar_t, HEAD_DIM><<<grid, kThreads, 0, stream>>>(
            out.data_ptr<scalar_t>(), split ? part_out.data_ptr<float>() : nullptr,
            split ? part_max.data_ptr<float>() : nullptr,
            split ? part_sum.data_ptr<float>() : nullptr, q.data_ptr<scalar_t>(),
            k_cache.data_ptr<scalar_t>(), v_cache.data_ptr<scalar_t>(),
            block_tables.data_ptr<int>(), context_lens.data_ptr<int>(), q.stride(0),
            q.stride(1), max_blocks, block_size, num_kv_heads, group, num_partitions, scale);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (split) {
          paged_attention_merge_kernel<scalar_t, HEAD_DIM>
              <<<dim3(batch, num_heads), HEAD_DIM, 0, stream>>>(
                  out.data_ptr<scalar_t>(), part_out.data_ptr<float>(),
                  part_max.data_ptr<float>(), part_sum.data_ptr<float>(),
                  context_lens.data_ptr<int>(), max_tokens, num_partitions);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
  }
}

// Exactly the instantiations the host accepts: float32, float16 and bfloat16 at head_dim
// 64 and 128. Each lane loads 16 bytes, so a token takes head_dim * sizeof / 16 lanes,
// which must divide a warp: 8 or 16 lanes for 2-byte types, 16 or 32 for float32. The
// static_assert in the kernel rejects anything else (float64 at 128 would need 64).
template <int HEAD_DIM>
void launch_for_dtype(torch::Tensor& out, const torch::Tensor& q, const torch::Tensor& k_cache,
                      const torch::Tensor& v_cache, const torch::Tensor& block_tables,
                      const torch::Tensor& context_lens, int group, float scale) {
  switch (q.scalar_type()) {
    case at::kFloat:
      launch<float, HEAD_DIM>(out, q, k_cache, v_cache, block_tables, context_lens, group, scale);
      break;
    case at::kHalf:
      launch<at::Half, HEAD_DIM>(out, q, k_cache, v_cache, block_tables, context_lens, group,
                                 scale);
      break;
    case at::kBFloat16:
      launch<at::BFloat16, HEAD_DIM>(out, q, k_cache, v_cache, block_tables, context_lens,
                                     group, scale);
      break;
    default:
      TORCH_CHECK(false, "q must be float32, float16 or bfloat16, got ", q.scalar_type());
  }
}

bool aligned16(const torch::Tensor& t) {
  return reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0;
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
  TORCH_CHECK(aligned16(k_cache) && aligned16(v_cache),
              "caches must start on a 16-byte boundary");
  TORCH_CHECK(q.scalar_type() == k_cache.scalar_type() &&
                  q.scalar_type() == v_cache.scalar_type(),
              "q, k_cache and v_cache must share a dtype");
  TORCH_CHECK(q.scalar_type() == at::kFloat || q.scalar_type() == at::kHalf ||
                  q.scalar_type() == at::kBFloat16,
              "q must be float32, float16 or bfloat16, got ", q.scalar_type());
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
    launch_for_dtype<64>(out, q, k_cache, v_cache, block_tables, context_lens, group, s);
  } else if (head_dim == 128) {
    launch_for_dtype<128>(out, q, k_cache, v_cache, block_tables, context_lens, group, s);
  } else {
    TORCH_CHECK(false, "head_dim must be 64 or 128, got ", head_dim);
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("paged_attention_decode", &paged_attention_decode,
        "Decode attention over a paged KV cache (CUDA)");
  m.attr("PARTITION_SIZE") = kPartition;
}
