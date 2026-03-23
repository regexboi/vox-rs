use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp1, D, DType, Layout, MetalStorage, Result, Shape};
use candle_metal_kernels::metal::{Buffer, ComputePipeline};
use objc2_metal::{
    MTLCompileOptions, MTLMathFloatingPointFunctions, MTLMathMode, MTLResourceUsage, MTLSize,
};
use std::sync::{Arc, LazyLock, Mutex};

static AFFINE_QMM_METAL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant constexpr uint TILE_M = 8;
constant constexpr uint TILE_N = 16;
constant constexpr uint TILE_K = 64;
constant constexpr uint WORDS_PER_TILE_K = TILE_K / 8;

kernel void affine_qmv_t_4bit_g64_f16(
    const device uint* w [[buffer(0)]],
    const device half* scales [[buffer(1)]],
    const device half* biases [[buffer(2)]],
    const device half* x [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n_col = tgid;
    if (n_col >= N) {
        return;
    }
    const uint packed_cols = K / 8;
    const device uint* w_row = w + n_col * packed_cols;
    const device half* s_row = scales + n_col * (K / 64);
    const device half* b_row = biases + n_col * (K / 64);
    float acc = 0.0f;

    for (uint j = tid; j < packed_cols; j += 32) {
        const uint word = w_row[j];
        const float scale = float(s_row[j >> 3]);
        const float bias = float(b_row[j >> 3]);
        const uint x_base = j * 8;
        acc = fma(float(x[x_base + 0]), bias + scale * float((word >> 0) & 0xFu), acc);
        acc = fma(float(x[x_base + 1]), bias + scale * float((word >> 4) & 0xFu), acc);
        acc = fma(float(x[x_base + 2]), bias + scale * float((word >> 8) & 0xFu), acc);
        acc = fma(float(x[x_base + 3]), bias + scale * float((word >> 12) & 0xFu), acc);
        acc = fma(float(x[x_base + 4]), bias + scale * float((word >> 16) & 0xFu), acc);
        acc = fma(float(x[x_base + 5]), bias + scale * float((word >> 20) & 0xFu), acc);
        acc = fma(float(x[x_base + 6]), bias + scale * float((word >> 24) & 0xFu), acc);
        acc = fma(float(x[x_base + 7]), bias + scale * float((word >> 28) & 0xFu), acc);
    }
    acc = simd_sum(acc);
    if (tid == 0) {
        y[n_col] = half(acc);
    }
}

kernel void affine_qmm_t_4bit_g64_f16(
    const device uint* w [[buffer(0)]],
    const device half* scales [[buffer(1)]],
    const device half* biases [[buffer(2)]],
    const device half* x [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& M [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    threadgroup half x_tile[TILE_M * TILE_K];

    const uint local_index = lid.y * TILE_N + lid.x;
    const uint m_row = tgid.y * TILE_M + lid.y;
    const uint n_col = tgid.x * TILE_N + lid.x;
    float acc = 0.0f;

    for (uint k0 = 0; k0 < K; k0 += TILE_K) {
        for (uint load = local_index; load < TILE_M * TILE_K; load += TILE_M * TILE_N) {
            const uint tile_m = load / TILE_K;
            const uint tile_k = load % TILE_K;
            const uint global_m = tgid.y * TILE_M + tile_m;
            x_tile[load] = global_m < M ? x[global_m * K + (k0 + tile_k)] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (m_row < M && n_col < N) {
            const device uint* w_row = w + n_col * (K / 8) + (k0 / 8);
            const uint scale_idx = n_col * (K / 64) + (k0 / 64);
            const float scale = float(scales[scale_idx]);
            const float bias = float(biases[scale_idx]);
            const threadgroup half* x_row = x_tile + lid.y * TILE_K;

            #pragma unroll
            for (uint j = 0; j < WORDS_PER_TILE_K; ++j) {
                const uint word = w_row[j];
                const uint x_base = j * 8;
                acc = fma(float(x_row[x_base + 0]), bias + scale * float((word >> 0) & 0xFu), acc);
                acc = fma(float(x_row[x_base + 1]), bias + scale * float((word >> 4) & 0xFu), acc);
                acc = fma(float(x_row[x_base + 2]), bias + scale * float((word >> 8) & 0xFu), acc);
                acc = fma(float(x_row[x_base + 3]), bias + scale * float((word >> 12) & 0xFu), acc);
                acc = fma(float(x_row[x_base + 4]), bias + scale * float((word >> 16) & 0xFu), acc);
                acc = fma(float(x_row[x_base + 5]), bias + scale * float((word >> 20) & 0xFu), acc);
                acc = fma(float(x_row[x_base + 6]), bias + scale * float((word >> 24) & 0xFu), acc);
                acc = fma(float(x_row[x_base + 7]), bias + scale * float((word >> 28) & 0xFu), acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m_row < M && n_col < N) {
        y[m_row * N + n_col] = half(acc);
    }
}
"#;

static QMM_PIPELINE: LazyLock<Mutex<Option<ComputePipeline>>> = LazyLock::new(|| Mutex::new(None));
static QMV_PIPELINE: LazyLock<Mutex<Option<ComputePipeline>>> = LazyLock::new(|| Mutex::new(None));

#[derive(Debug, Clone)]
pub struct MetalAffineQMatMul {
    weight: Arc<Buffer>,
    scales: Arc<Buffer>,
    biases: Arc<Buffer>,
    out_dim: usize,
    in_dim: usize,
}

impl MetalAffineQMatMul {
    pub fn new(
        weight: Arc<Buffer>,
        scales: Arc<Buffer>,
        biases: Arc<Buffer>,
        out_dim: usize,
        in_dim: usize,
    ) -> Self {
        Self {
            weight,
            scales,
            biases,
            out_dim,
            in_dim,
        }
    }

    fn pipeline(
        device: &candle_core::MetalDevice,
        name: &'static str,
        cache: &LazyLock<Mutex<Option<ComputePipeline>>>,
    ) -> Result<ComputePipeline> {
        let mut guard = cache.lock().unwrap();
        if let Some(pipeline) = guard.as_ref() {
            return Ok(pipeline.clone());
        }
        let options = MTLCompileOptions::new();
        options.setMathMode(MTLMathMode::Fast);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);
        let lib = device
            .device()
            .new_library_with_source(AFFINE_QMM_METAL_SRC, Some(&options))
            .map_err(|e| candle_core::Error::Wrapped(Box::new(e)))?;
        let func = lib
            .get_function(name, None)
            .map_err(|e| candle_core::Error::Wrapped(Box::new(e)))?;
        let pipeline = device
            .device()
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| candle_core::Error::Wrapped(Box::new(e)))?;
        *guard = Some(pipeline.clone());
        Ok(pipeline)
    }
}

impl CustomOp1 for MetalAffineQMatMul {
    fn name(&self) -> &'static str {
        "metal-affine-qmm"
    }

    fn cpu_fwd(
        &self,
        _storage: &CpuStorage,
        _layout: &Layout,
    ) -> Result<(candle_core::CpuStorage, Shape)> {
        candle_core::bail!("metal affine qmm is only implemented on metal")
    }

    fn metal_fwd(&self, storage: &MetalStorage, layout: &Layout) -> Result<(MetalStorage, Shape)> {
        if !layout.is_contiguous() {
            candle_core::bail!("metal affine qmm expects contiguous input, got {layout:?}");
        }
        if storage.dtype() != DType::F16 {
            candle_core::bail!(
                "metal affine qmm expects f16 input, got {:?}",
                storage.dtype()
            );
        }
        let src_shape = layout.shape();
        if src_shape.rank() < 2 {
            candle_core::bail!("metal affine qmm expects rank >= 2, got {layout:?}");
        }
        let last_k = src_shape.dim(D::Minus1)?;
        if last_k != self.in_dim {
            candle_core::bail!(
                "metal affine qmm expected input dim {}, got {}",
                self.in_dim,
                last_k
            );
        }

        let mut dst_dims = src_shape.dims().to_vec();
        *dst_dims.last_mut().unwrap() = self.out_dim;
        let dst_shape = Shape::from(dst_dims);
        let m = src_shape.elem_count() / self.in_dim;
        let device = storage.device().clone();
        let dst = device.new_buffer(dst_shape.elem_count(), DType::F16, "metal-affine-qmm")?;
        let encoder = device.command_encoder()?;
        let is_mv = m == 1;
        let pipeline = if is_mv {
            Self::pipeline(&device, "affine_qmv_t_4bit_g64_f16", &QMV_PIPELINE)?
        } else {
            Self::pipeline(&device, "affine_qmm_t_4bit_g64_f16", &QMM_PIPELINE)?
        };
        encoder.set_label("metal-affine-qmm");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(self.weight.as_ref()), 0);
        encoder.set_buffer(1, Some(self.scales.as_ref()), 0);
        encoder.set_buffer(2, Some(self.biases.as_ref()), 0);
        encoder.set_buffer(
            3,
            Some(storage.buffer()),
            layout.start_offset() * storage.dtype().size_in_bytes(),
        );
        encoder.set_buffer(4, Some(dst.as_ref()), 0);
        encoder.set_bytes(5, &(self.in_dim as u32));
        encoder.set_bytes(6, &(self.out_dim as u32));
        encoder.use_resource(self.weight.as_ref(), MTLResourceUsage::Read);
        encoder.use_resource(self.scales.as_ref(), MTLResourceUsage::Read);
        encoder.use_resource(self.biases.as_ref(), MTLResourceUsage::Read);
        encoder.use_resource(storage.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(dst.as_ref(), MTLResourceUsage::Write);
        if is_mv {
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: self.out_dim,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        } else {
            encoder.set_bytes(7, &(m as u32));
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: self.out_dim.div_ceil(16),
                    height: m.div_ceil(8),
                    depth: 1,
                },
                MTLSize {
                    width: 16,
                    height: 8,
                    depth: 1,
                },
            );
        }

        Ok((
            MetalStorage::new(dst, device, dst_shape.elem_count(), DType::F16),
            dst_shape,
        ))
    }
}
