use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp1, DType, Layout, MetalStorage, Result, Shape};
use candle_metal_kernels::metal::{Buffer, ComputePipeline};
use objc2_metal::{
    MTLCompileOptions, MTLMathFloatingPointFunctions, MTLMathMode, MTLResourceUsage, MTLSize,
};
use std::sync::{Arc, LazyLock, Mutex};

static CAUSAL_CONV1D_METAL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void causal_conv1d_f16(
    const device half* x [[buffer(0)]],
    const device half* w [[buffer(1)]],
    const device half* bias [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant uint& in_channels [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& out_channels [[buffer(6)]],
    constant uint& kernel_size [[buffer(7)]],
    constant uint& stride [[buffer(8)]],
    constant uint& left_padding [[buffer(9)]],
    constant uint& out_len [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint out_t = gid.x;
    const uint out_ch = gid.y;
    if (out_t >= out_len || out_ch >= out_channels) {
        return;
    }

    const uint base_t = out_t * stride;
    const device half* w_row = w + out_ch * kernel_size * in_channels;
    float acc = float(bias[out_ch]);

    for (uint k = 0; k < kernel_size; ++k) {
        const int src_t_signed = int(base_t + k) - int(left_padding);
        if (src_t_signed < 0 || src_t_signed >= int(seq_len)) {
            continue;
        }
        const uint src_t = uint(src_t_signed);
        const device half* w_k = w_row + k * in_channels;
        for (uint in_ch = 0; in_ch < in_channels; ++in_ch) {
            acc = fma(float(x[in_ch * seq_len + src_t]), float(w_k[in_ch]), acc);
        }
    }

    y[out_ch * out_len + out_t] = half(acc);
}
"#;

static CONV_PIPELINE: LazyLock<Mutex<Option<ComputePipeline>>> = LazyLock::new(|| Mutex::new(None));

#[derive(Debug, Clone)]
pub struct MetalCausalConv1d {
    weight: Arc<Buffer>,
    bias: Arc<Buffer>,
    out_channels: usize,
    in_channels: usize,
    kernel_size: usize,
    stride: usize,
}

#[derive(Debug, Clone)]
pub struct MetalCausalConv1dOp {
    inner: MetalCausalConv1d,
    left_padding: usize,
}

impl MetalCausalConv1d {
    pub fn new(
        weight: Arc<Buffer>,
        bias: Arc<Buffer>,
        out_channels: usize,
        in_channels: usize,
        kernel_size: usize,
        stride: usize,
    ) -> Self {
        Self {
            weight,
            bias,
            out_channels,
            in_channels,
            kernel_size,
            stride,
        }
    }

    pub fn op(&self, left_padding: usize) -> MetalCausalConv1dOp {
        MetalCausalConv1dOp {
            inner: self.clone(),
            left_padding,
        }
    }

    fn pipeline(
        device: &candle_core::MetalDevice,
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
            .new_library_with_source(CAUSAL_CONV1D_METAL_SRC, Some(&options))
            .map_err(|e| candle_core::Error::Wrapped(Box::new(e)))?;
        let func = lib
            .get_function("causal_conv1d_f16", None)
            .map_err(|e| candle_core::Error::Wrapped(Box::new(e)))?;
        let pipeline = device
            .device()
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| candle_core::Error::Wrapped(Box::new(e)))?;
        *guard = Some(pipeline.clone());
        Ok(pipeline)
    }
}

impl CustomOp1 for MetalCausalConv1dOp {
    fn name(&self) -> &'static str {
        "metal-causal-conv1d"
    }

    fn cpu_fwd(
        &self,
        _storage: &CpuStorage,
        _layout: &Layout,
    ) -> Result<(candle_core::CpuStorage, Shape)> {
        candle_core::bail!("metal causal conv1d is only implemented on metal")
    }

    fn metal_fwd(&self, storage: &MetalStorage, layout: &Layout) -> Result<(MetalStorage, Shape)> {
        if !layout.is_contiguous() {
            candle_core::bail!("metal causal conv1d expects contiguous input, got {layout:?}");
        }
        if storage.dtype() != DType::F16 {
            candle_core::bail!(
                "metal causal conv1d expects f16 input, got {:?}",
                storage.dtype()
            );
        }
        let (batch, channels, seq_len) = layout.shape().dims3()?;
        if batch != 1 || channels != self.inner.in_channels {
            candle_core::bail!(
                "metal causal conv1d expected [1, {}, T], got {:?}",
                self.inner.in_channels,
                layout.shape().dims()
            );
        }

        let padded_len = seq_len + self.left_padding;
        if padded_len < self.inner.kernel_size {
            candle_core::bail!(
                "metal causal conv1d got padded_len {} < kernel_size {}",
                padded_len,
                self.inner.kernel_size
            );
        }
        let out_len = (padded_len - self.inner.kernel_size) / self.inner.stride + 1;
        let dst_shape = Shape::from((1, self.inner.out_channels, out_len));
        let device = storage.device().clone();
        let dst = device.new_buffer(dst_shape.elem_count(), DType::F16, "metal-causal-conv1d")?;
        let encoder = device.command_encoder()?;
        let pipeline = MetalCausalConv1d::pipeline(&device, &CONV_PIPELINE)?;
        encoder.set_label("metal-causal-conv1d");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(
            0,
            Some(storage.buffer()),
            layout.start_offset() * storage.dtype().size_in_bytes(),
        );
        encoder.set_buffer(1, Some(self.inner.weight.as_ref()), 0);
        encoder.set_buffer(2, Some(self.inner.bias.as_ref()), 0);
        encoder.set_buffer(3, Some(dst.as_ref()), 0);
        encoder.set_bytes(4, &(self.inner.in_channels as u32));
        encoder.set_bytes(5, &(seq_len as u32));
        encoder.set_bytes(6, &(self.inner.out_channels as u32));
        encoder.set_bytes(7, &(self.inner.kernel_size as u32));
        encoder.set_bytes(8, &(self.inner.stride as u32));
        encoder.set_bytes(9, &(self.left_padding as u32));
        encoder.set_bytes(10, &(out_len as u32));
        encoder.use_resource(storage.buffer(), MTLResourceUsage::Read);
        encoder.use_resource(self.inner.weight.as_ref(), MTLResourceUsage::Read);
        encoder.use_resource(self.inner.bias.as_ref(), MTLResourceUsage::Read);
        encoder.use_resource(dst.as_ref(), MTLResourceUsage::Write);
        const TILE_T: usize = 16;
        const TILE_C: usize = 8;
        encoder.dispatch_thread_groups(
            MTLSize {
                width: out_len.div_ceil(TILE_T),
                height: self.inner.out_channels.div_ceil(TILE_C),
                depth: 1,
            },
            MTLSize {
                width: TILE_T,
                height: TILE_C,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(dst, device, dst_shape.elem_count(), DType::F16),
            dst_shape,
        ))
    }
}
