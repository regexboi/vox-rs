use crate::audio::N_MELS;
use crate::config::ModelConfig;
#[cfg(feature = "metal")]
use crate::metal_affine::MetalAffineQMatMul;
#[cfg(feature = "metal")]
use crate::metal_conv::MetalCausalConv1d;
use anyhow::{Context, Result, bail};
use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::kv_cache::RotatingKvCache;
use candle_nn::{Embedding, Linear, Module, RmsNorm};
use half::f16;
use memmap2::Mmap;
use safetensors::{Dtype as SafeDType, SafeTensors, tensor::TensorView};
use std::borrow::Cow;
use std::fs::File;
use std::path::Path;

#[derive(Debug)]
struct TensorStore {
    _mmap: Mmap,
    tensors: SafeTensors<'static>,
}

impl TensorStore {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let bytes: &'static [u8] =
            unsafe { std::mem::transmute::<&[u8], &'static [u8]>(&mmap[..]) };
        let tensors = SafeTensors::deserialize(bytes)?;
        Ok(Self {
            _mmap: mmap,
            tensors,
        })
    }

    fn view(&self, name: &str) -> Result<TensorView<'_>> {
        self.tensors
            .tensor(name)
            .with_context(|| format!("missing tensor {name}"))
    }
}

fn copy_u16(bytes: &[u8]) -> Result<Vec<u16>> {
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, u16>(bytes) {
        return Ok(slice.to_vec());
    }
    if bytes.len() % 2 != 0 {
        bail!("invalid u16 byte length {}", bytes.len());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn copy_u32(bytes: &[u8]) -> Result<Vec<u32>> {
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, u32>(bytes) {
        return Ok(slice.to_vec());
    }
    if bytes.len() % 4 != 0 {
        bail!("invalid u32 byte length {}", bytes.len());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn view_u32(bytes: &[u8]) -> Result<Cow<'_, [u32]>> {
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, u32>(bytes) {
        return Ok(Cow::Borrowed(slice));
    }
    Ok(Cow::Owned(copy_u32(bytes)?))
}

fn copy_raw_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
        return Ok(slice.to_vec());
    }
    if bytes.len() % 4 != 0 {
        bail!("invalid f32 byte length {}", bytes.len());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn shape2(view: &TensorView<'_>) -> Result<(usize, usize)> {
    let shape = view.shape();
    if shape.len() != 2 {
        bail!("expected rank-2 tensor, got {:?}", shape);
    }
    Ok((shape[0], shape[1]))
}

fn copy_f16(view: &TensorView<'_>) -> Result<Vec<f16>> {
    match view.dtype() {
        SafeDType::F16 => {
            let raw = copy_u16(view.data())?;
            let mut out = Vec::with_capacity(raw.len());
            for v in raw {
                out.push(f16::from_bits(v));
            }
            Ok(out)
        }
        SafeDType::F32 => {
            let raw = copy_raw_f32(view.data())?;
            Ok(raw.iter().map(|&v| f16::from_f32(v)).collect())
        }
        other => bail!("unsupported dtype for f16 copy: {other:?}"),
    }
}

fn view_f16_bits<'a>(view: &'a TensorView<'a>) -> Result<Cow<'a, [u16]>> {
    match view.dtype() {
        SafeDType::F16 => {
            if let Ok(slice) = bytemuck::try_cast_slice::<u8, u16>(view.data()) {
                return Ok(Cow::Borrowed(slice));
            }
            Ok(Cow::Owned(copy_u16(view.data())?))
        }
        SafeDType::F32 => Ok(Cow::Owned(
            copy_raw_f32(view.data())?
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect(),
        )),
        other => bail!("unsupported dtype for f16 bits view: {other:?}"),
    }
}

fn copy_f32(view: &TensorView<'_>) -> Result<Vec<f32>> {
    match view.dtype() {
        SafeDType::F32 => copy_raw_f32(view.data()),
        SafeDType::F16 => Ok(copy_f16(view)?.into_iter().map(f32::from).collect()),
        other => bail!("unsupported dtype for f32 copy: {other:?}"),
    }
}

fn load_dense_tensor(
    store: &TensorStore,
    name: &str,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let view = store.view(name)?;
    let shape = view.shape().to_vec();
    match view.dtype() {
        SafeDType::F16 => {
            let values = copy_f16(&view)?;
            Ok(Tensor::from_vec(values, shape, device)?.to_dtype(dtype)?)
        }
        SafeDType::F32 => {
            let values = copy_f32(&view)?;
            Ok(Tensor::from_vec(values, shape, device)?.to_dtype(dtype)?)
        }
        other => bail!("unsupported dense dtype {other:?} for {name}"),
    }
}

fn load_dense_bias(
    store: &TensorStore,
    name: &str,
    device: &Device,
    dtype: DType,
) -> Result<Option<Tensor>> {
    match store.view(name) {
        Ok(view) => {
            let shape = view.shape().to_vec();
            let values = copy_f32(&view)?;
            Ok(Some(
                Tensor::from_vec(values, shape, device)?.to_dtype(dtype)?,
            ))
        }
        Err(_) => Ok(None),
    }
}

fn load_quantized_linear_candle(
    store: &TensorStore,
    prefix: &str,
    device: &Device,
    dtype: DType,
    group_size: usize,
    bias_name: Option<&str>,
) -> Result<QuantLinear> {
    let weight_view = store.view(&format!("{prefix}.weight"))?;
    let scales_view = store.view(&format!("{prefix}.scales"))?;
    let biases_view = store.view(&format!("{prefix}.biases"))?;
    let (out_dim, packed_cols) = shape2(&weight_view)?;
    let (scale_rows, groups) = shape2(&scales_view)?;
    if scale_rows != out_dim {
        bail!("quantized scales rows mismatch for {prefix}");
    }
    let in_dim = groups * group_size;
    if packed_cols * 8 != in_dim {
        bail!("packed cols mismatch for {prefix}: {packed_cols} * 8 != {in_dim}");
    }
    let packed = view_u32(weight_view.data())?;
    let scales = view_f16_bits(&scales_view)?;
    let biases = view_f16_bits(&biases_view)?;
    if group_size % 32 != 0 {
        bail!("unsupported group size {group_size} for {prefix}, expected multiple of 32");
    }
    let blocks_per_row = in_dim / 32;
    let mut q4_1 = Vec::with_capacity(out_dim * blocks_per_row * 10);
    for row in 0..out_dim {
        let packed_row = &packed[row * packed_cols..(row + 1) * packed_cols];
        let scale_row = &scales[row * groups..(row + 1) * groups];
        let bias_row = &biases[row * groups..(row + 1) * groups];
        for group_idx in 0..groups {
            let scale_bits = scale_row[group_idx];
            let bias_bits = bias_row[group_idx];
            let group_start = group_idx * group_size;
            for block_offset in (0..group_size).step_by(32) {
                let block_start = group_start + block_offset;
                q4_1.push(scale_bits);
                q4_1.push(bias_bits);
                for j in (0..16).step_by(2) {
                    let idx00 = block_start + j;
                    let idx01 = block_start + j + 1;
                    let idx10 = block_start + 16 + j;
                    let idx11 = block_start + 16 + j + 1;
                    let word00 = packed_row[idx00 / 8];
                    let word01 = packed_row[idx01 / 8];
                    let word10 = packed_row[idx10 / 8];
                    let word11 = packed_row[idx11 / 8];
                    let q00 = ((word00 >> ((idx00 % 8) * 4)) & 0xF) as u16;
                    let q01 = ((word01 >> ((idx01 % 8) * 4)) & 0xF) as u16;
                    let q10 = ((word10 >> ((idx10 % 8) * 4)) & 0xF) as u16;
                    let q11 = ((word11 >> ((idx11 % 8) * 4)) & 0xF) as u16;
                    let byte0 = q00 | (q10 << 4);
                    let byte1 = q01 | (q11 << 4);
                    q4_1.push(byte0 | (byte1 << 8));
                }
            }
        }
    }
    let byte_len = q4_1.len() * std::mem::size_of::<u16>();
    let bytes = unsafe { std::slice::from_raw_parts(q4_1.as_ptr() as *const u8, byte_len) };
    let storage = QStorage::from_data(Cow::Borrowed(bytes), device, GgmlDType::Q4_1)?;
    let weight = QMatMul::from_qtensor(QTensor::new(storage, (out_dim, in_dim))?)?;
    let bias = match bias_name {
        Some(name) => load_dense_bias(store, name, device, dtype)?,
        None => None,
    };
    Ok(QuantLinear {
        kind: QuantLinearKind::Candle(weight),
        bias,
        dtype,
    })
}

fn load_quantized_linear(
    store: &TensorStore,
    prefix: &str,
    device: &Device,
    dtype: DType,
    group_size: usize,
    bias_name: Option<&str>,
) -> Result<QuantLinear> {
    #[cfg(feature = "metal")]
    if matches!(device, Device::Metal(_)) && dtype == DType::F16 {
        let weight_view = store.view(&format!("{prefix}.weight"))?;
        let scales_view = store.view(&format!("{prefix}.scales"))?;
        let biases_view = store.view(&format!("{prefix}.biases"))?;
        let (out_dim, packed_cols) = shape2(&weight_view)?;
        let (scale_rows, groups) = shape2(&scales_view)?;
        if scale_rows != out_dim {
            bail!("quantized scales rows mismatch for {prefix}");
        }
        let in_dim = groups * group_size;
        if packed_cols * 8 != in_dim {
            bail!("packed cols mismatch for {prefix}: {packed_cols} * 8 != {in_dim}");
        }
        let bias = match bias_name {
            Some(name) => load_dense_bias(store, name, device, dtype)?,
            None => None,
        };
        let metal = match device {
            Device::Metal(metal) => metal,
            _ => unreachable!(),
        };
        let packed = view_u32(weight_view.data())?;
        let scales = view_f16_bits(&scales_view)?;
        let biases = view_f16_bits(&biases_view)?;
        return Ok(QuantLinear {
            kind: QuantLinearKind::Metal(MetalAffineQMatMul::new(
                metal.new_buffer_with_data(packed.as_ref())?,
                metal.new_buffer_with_data(scales.as_ref())?,
                metal.new_buffer_with_data(biases.as_ref())?,
                out_dim,
                in_dim,
            )),
            bias,
            dtype,
        });
    }

    load_quantized_linear_candle(store, prefix, device, dtype, group_size, bias_name)
}

fn repeat_kv(xs: Tensor, repeat: usize) -> Result<Tensor> {
    if repeat == 1 {
        return Ok(xs);
    }
    let (b, h, t, d) = xs.dims4()?;
    Ok(xs
        .unsqueeze(2)?
        .broadcast_as((b, h, repeat, t, d))?
        .reshape((b, h * repeat, t, d))?)
}

fn masked_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
) -> Result<Tensor> {
    let scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
    let scores = if let Some(mask) = mask {
        let mask = mask.broadcast_left((q.dim(0)?, q.dim(1)?))?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, q.device())?
            .to_dtype(scores.dtype())?
            .broadcast_as(scores.shape())?;
        mask.where_cond(&neg_inf, &scores)?
    } else {
        scores
    };
    let probs = candle_nn::ops::softmax_last_dim(&scores)?;
    Ok(probs.matmul(v)?)
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
}

impl RotaryEmbedding {
    fn new(
        max_seq_len: usize,
        head_dim: usize,
        theta: f32,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / theta.powf(i as f32 / head_dim as f32))
            .collect();
        let inv_freq_len = inv_freq.len();
        let positions = Tensor::arange(0u32, max_seq_len as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), device)?;
        let freqs = positions.broadcast_mul(&inv_freq)?;
        Ok(Self {
            cos: freqs.cos()?.to_dtype(dtype)?,
            sin: freqs.sin()?.to_dtype(dtype)?,
        })
    }

    fn apply(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let cos = self.cos.narrow(0, offset, x.dim(2)?)?.contiguous()?;
        let sin = self.sin.narrow(0, offset, x.dim(2)?)?.contiguous()?;
        Ok(candle_nn::rotary_emb::rope_i(&x.contiguous()?, &cos, &sin)?)
    }
}

#[derive(Debug, Clone)]
enum QuantLinearKind {
    Candle(QMatMul),
    #[cfg(feature = "metal")]
    Metal(MetalAffineQMatMul),
}

#[derive(Debug, Clone)]
struct QuantLinear {
    kind: QuantLinearKind,
    bias: Option<Tensor>,
    dtype: DType,
}

impl QuantLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut y = match &self.kind {
            QuantLinearKind::Candle(weight) => {
                let in_dtype = x.dtype();
                let x = match x.device() {
                    Device::Metal(_) if in_dtype != DType::F32 => {
                        Cow::Owned(x.to_dtype(DType::F32)?)
                    }
                    _ => Cow::Borrowed(x),
                };
                let mut y = weight.forward(&x)?;
                if y.dtype() != in_dtype {
                    y = y.to_dtype(in_dtype)?;
                }
                y
            }
            #[cfg(feature = "metal")]
            QuantLinearKind::Metal(weight) => {
                let x = if x.dtype() == DType::F16 {
                    x.contiguous()?
                } else {
                    x.to_dtype(DType::F16)?.contiguous()?
                };
                x.apply_op1_no_bwd(weight)?
            }
        };
        if y.dtype() != self.dtype {
            y = y.to_dtype(self.dtype)?;
        }
        match &self.bias {
            Some(bias) => Ok(y.broadcast_add(bias)?),
            None => Ok(y),
        }
    }
}

#[derive(Debug, Clone)]
struct CausalConv1d {
    weight_cpu: Vec<f32>,
    bias_cpu: Vec<f32>,
    #[cfg(feature = "metal")]
    metal: Option<MetalCausalConv1d>,
    out_channels: usize,
    in_channels: usize,
    kernel_size: usize,
    dtype: DType,
    stride: usize,
    padding_total: usize,
}

impl CausalConv1d {
    fn new(
        weight_cpu: Vec<f32>,
        bias_cpu: Vec<f32>,
        #[cfg(feature = "metal")] metal: Option<MetalCausalConv1d>,
        out_channels: usize,
        in_channels: usize,
        kernel_size: usize,
        dtype: DType,
        stride: usize,
        padding_total: usize,
    ) -> Self {
        Self {
            weight_cpu,
            bias_cpu,
            #[cfg(feature = "metal")]
            metal,
            out_channels,
            in_channels,
            kernel_size,
            dtype,
            stride,
            padding_total,
        }
    }

    fn forward_with_left_padding(&self, x: &Tensor, left_padding: usize) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        if let Some(metal) = &self.metal {
            if matches!(x.device(), Device::Metal(_)) && self.dtype == DType::F16 {
                let x = if x.dtype() == DType::F16 {
                    x.contiguous()?
                } else {
                    x.to_dtype(DType::F16)?.contiguous()?
                };
                return Ok(x
                    .apply_op1_no_bwd(&metal.op(left_padding))?
                    .to_dtype(self.dtype)?);
            }
        }
        let out_device = x.device().clone();
        let x = x.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        let (batch, channels, seq_len) = x.dims3()?;
        if batch != 1 || channels != self.in_channels {
            bail!(
                "invalid conv input shape {:?}, expected [1, {}, T]",
                x.dims(),
                self.in_channels
            );
        }
        let x = x.to_vec3::<f32>()?;
        let input = &x[0];
        let padded_len = seq_len + left_padding;
        let out_len = (padded_len - self.kernel_size) / self.stride + 1;
        let mut out = vec![0.0f32; self.out_channels * out_len];

        for out_ch in 0..self.out_channels {
            let bias = self.bias_cpu[out_ch];
            for out_t in 0..out_len {
                let base_t = out_t * self.stride;
                let mut acc = bias;
                for k in 0..self.kernel_size {
                    let src_t = base_t + k;
                    if src_t < left_padding {
                        continue;
                    }
                    let src_t = src_t - left_padding;
                    if src_t >= seq_len {
                        continue;
                    }
                    for in_ch in 0..self.in_channels {
                        let w_idx = ((out_ch * self.kernel_size + k) * self.in_channels) + in_ch;
                        acc += input[in_ch][src_t] * self.weight_cpu[w_idx];
                    }
                }
                out[out_ch * out_len + out_t] = acc;
            }
        }

        Ok(
            Tensor::from_vec(out, (1, self.out_channels, out_len), &out_device)?
                .to_dtype(self.dtype)?,
        )
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_left_padding(x, self.padding_total)
    }
}

#[derive(Debug, Clone)]
struct EncoderAttention {
    q_proj: QuantLinear,
    k_proj: QuantLinear,
    v_proj: QuantLinear,
    o_proj: QuantLinear,
    rope: RotaryEmbedding,
    n_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl EncoderAttention {
    fn forward(&self, x: &Tensor, cache: Option<&mut RotatingKvCache>) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let offset = cache.as_ref().map(|c| c.current_seq_len()).unwrap_or(0);
        let q = self.rope.apply(&q, offset)?;
        let k = self.rope.apply(&k, offset)?;
        let out = if let Some(cache) = cache {
            let mask = cache.attn_mask(t, x.device())?;
            let (k, v) = cache.append(&k, &v)?;
            if let Some(mask) = mask.as_ref() {
                masked_attention(&q, &k, &v, Some(mask), self.scale)?
            } else if matches!(x.device(), Device::Metal(_)) {
                candle_nn::ops::sdpa(&q, &k, &v, None, false, self.scale as f32, 1.0)?
            } else {
                masked_attention(&q, &k, &v, None, self.scale)?
            }
        } else if matches!(x.device(), Device::Metal(_)) {
            candle_nn::ops::sdpa(&q, &k, &v, None, true, self.scale as f32, 1.0)?
        } else {
            masked_attention(&q, &k, &v, None, self.scale)?
        };
        let out =
            out.transpose(1, 2)?
                .contiguous()?
                .reshape((b, t, self.n_heads * self.head_dim))?;
        Ok(self.o_proj.forward(&out)?)
    }
}

#[derive(Debug, Clone)]
struct EncoderSwiGlu {
    gate_proj: QuantLinear,
    up_proj: QuantLinear,
    down_proj: QuantLinear,
}

impl EncoderSwiGlu {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(x)?.silu()?;
        let up = self.up_proj.forward(x)?;
        Ok(self.down_proj.forward(&(gate * up)?)?)
    }
}

#[derive(Debug, Clone)]
struct EncoderLayer {
    attn_norm: RmsNorm,
    attention: EncoderAttention,
    ffn_norm: RmsNorm,
    mlp: EncoderSwiGlu,
}

impl EncoderLayer {
    fn forward(&self, x: &Tensor, cache: Option<&mut RotatingKvCache>) -> Result<Tensor> {
        let h = self.attention.forward(&self.attn_norm.forward(x)?, cache)?;
        let x = (x + h)?;
        let ff = self.mlp.forward(&self.ffn_norm.forward(&x)?)?;
        Ok((x + ff)?)
    }
}

#[derive(Debug, Clone)]
struct DecoderAttention {
    q_proj: QuantLinear,
    k_proj: QuantLinear,
    v_proj: QuantLinear,
    o_proj: QuantLinear,
    rope: RotaryEmbedding,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl DecoderAttention {
    fn forward(&self, x: &Tensor, cache: Option<&mut RotatingKvCache>) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, t, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, t, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let offset = cache.as_ref().map(|c| c.current_seq_len()).unwrap_or(0);
        let q = self.rope.apply(&q, offset)?;
        let k = self.rope.apply(&k, offset)?;
        let out = if let Some(cache) = cache {
            let mask = cache.attn_mask(t, x.device())?;
            let (k, v) = cache.append(&k, &v)?;
            if let Some(mask) = mask.as_ref() {
                let repeat = self.n_heads / self.n_kv_heads;
                let k = repeat_kv(k, repeat)?;
                let v = repeat_kv(v, repeat)?;
                masked_attention(&q, &k, &v, Some(mask), self.scale)?
            } else if matches!(x.device(), Device::Metal(_)) {
                candle_nn::ops::sdpa(&q, &k, &v, None, false, self.scale as f32, 1.0)?
            } else {
                let repeat = self.n_heads / self.n_kv_heads;
                let k = repeat_kv(k, repeat)?;
                let v = repeat_kv(v, repeat)?;
                masked_attention(&q, &k, &v, None, self.scale)?
            }
        } else if matches!(x.device(), Device::Metal(_)) {
            candle_nn::ops::sdpa(&q, &k, &v, None, true, self.scale as f32, 1.0)?
        } else {
            let repeat = self.n_heads / self.n_kv_heads;
            let k = repeat_kv(k, repeat)?;
            let v = repeat_kv(v, repeat)?;
            masked_attention(&q, &k, &v, None, self.scale)?
        };
        let out =
            out.transpose(1, 2)?
                .contiguous()?
                .reshape((b, t, self.n_heads * self.head_dim))?;
        Ok(self.o_proj.forward(&out)?)
    }
}

#[derive(Debug, Clone)]
struct DecoderSwiGlu {
    gate_proj: QuantLinear,
    up_proj: QuantLinear,
    down_proj: QuantLinear,
}

impl DecoderSwiGlu {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(x)?.silu()?;
        let up = self.up_proj.forward(x)?;
        Ok(self.down_proj.forward(&(gate * up)?)?)
    }
}

#[derive(Debug, Clone)]
struct AdaptiveNorm {
    linear_in: Linear,
    linear_out: Linear,
}

impl AdaptiveNorm {
    fn forward(&self, t_cond: &Tensor) -> Result<Tensor> {
        let x = self.linear_in.forward(t_cond)?.gelu()?;
        Ok(self.linear_out.forward(&x)?)
    }
}

#[derive(Debug, Clone)]
struct DecoderLayer {
    attn_norm: RmsNorm,
    attention: DecoderAttention,
    ada_norm: AdaptiveNorm,
    ffn_norm: RmsNorm,
    mlp: DecoderSwiGlu,
}

impl DecoderLayer {
    fn cond_scale(&self, t_cond: &Tensor) -> Result<Tensor> {
        Ok((self.ada_norm.forward(t_cond)? + 1.0)?)
    }

    fn forward(
        &self,
        x: &Tensor,
        cond_scale: &Tensor,
        cache: Option<&mut RotatingKvCache>,
    ) -> Result<Tensor> {
        let h = self.attention.forward(&self.attn_norm.forward(x)?, cache)?;
        let x = (x + h)?;
        let ff_in = self.ffn_norm.forward(&x)?.broadcast_mul(cond_scale)?;
        let ff = self.mlp.forward(&ff_in)?;
        Ok((x + ff)?)
    }
}

#[derive(Debug, Clone)]
struct TimeEmbedding {
    inv_freq: Tensor,
}

impl TimeEmbedding {
    fn new(dim: usize, device: &Device) -> Result<Self> {
        let half = dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| (-(10_000.0f32).ln() * i as f32 / half as f32).exp())
            .collect();
        Ok(Self {
            inv_freq: Tensor::from_vec(inv_freq, (1, half), device)?,
        })
    }

    fn forward(&self, value: f32, dtype: DType) -> Result<Tensor> {
        let t = Tensor::new(&[value], self.inv_freq.device())?
            .to_dtype(DType::F32)?
            .reshape((1, 1))?;
        let emb = t.broadcast_mul(&self.inv_freq)?;
        Ok(Tensor::cat(&[emb.cos()?, emb.sin()?], 1)?.to_dtype(dtype)?)
    }
}

#[derive(Debug, Clone)]
struct AudioLanguageAdapter {
    w_in: Linear,
    w_out: Linear,
}

impl AudioLanguageAdapter {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.w_out.forward(&self.w_in.forward(x)?.gelu()?)?)
    }
}

#[derive(Debug, Clone)]
struct CausalWhisperEncoder {
    conv1: CausalConv1d,
    conv2: CausalConv1d,
    layers: Vec<EncoderLayer>,
    norm: RmsNorm,
}

impl CausalWhisperEncoder {
    fn forward_conv(&self, mel: &Tensor) -> Result<Tensor> {
        let x = mel.unsqueeze(0)?;
        let x = self.conv1.forward(&x)?.gelu()?;
        Ok(self.conv2.forward(&x)?.gelu()?)
    }

    fn forward_conv_step(
        &self,
        new_mel: &Tensor,
        conv1_tail: Option<&Tensor>,
        conv2_tail: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let x = if let Some(tail) = conv1_tail {
            Tensor::cat(&[tail, new_mel], 2)?
        } else {
            new_mel.pad_with_zeros(2, self.conv1.padding_total, 0)?
        };
        let new_conv1_tail = new_mel.narrow(
            2,
            new_mel.dim(2)? - self.conv1.padding_total,
            self.conv1.padding_total,
        )?;
        let x = self.conv1.forward_with_left_padding(&x, 0)?.gelu()?;

        let x_in = if let Some(tail) = conv2_tail {
            Tensor::cat(&[tail, &x], 2)?
        } else {
            x.pad_with_zeros(2, self.conv2.padding_total, 0)?
        };
        let new_conv2_tail = x.narrow(
            2,
            x.dim(2)? - self.conv2.padding_total,
            self.conv2.padding_total,
        )?;
        let x = self.conv2.forward_with_left_padding(&x_in, 0)?.gelu()?;
        Ok((x, new_conv1_tail, new_conv2_tail))
    }

    fn forward_transformer(
        &self,
        x: &Tensor,
        mut cache: Option<&mut Vec<RotatingKvCache>>,
    ) -> Result<Tensor> {
        let mut x = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            let layer_cache = cache.as_deref_mut().map(|c| &mut c[i]);
            x = layer.forward(&x, layer_cache)?;
        }
        Ok(self.norm.forward(&x)?)
    }

    fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let x = self.forward_conv(mel)?;
        let x = x.transpose(1, 2)?;
        self.forward_transformer(&x, None)
    }
}

#[derive(Debug, Clone)]
struct LanguageModel {
    embed_tokens: Embedding,
    embed_weight: Tensor,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    lm_head: Linear,
}

impl LanguageModel {
    fn prepare_cond_scales(&self, t_cond: &Tensor, dtype: DType) -> Result<Vec<Tensor>> {
        let t_cond = t_cond.to_dtype(dtype)?;
        self.layers
            .iter()
            .map(|layer| layer.cond_scale(&t_cond))
            .collect()
    }

    fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        Ok(self.embed_tokens.forward(ids)?)
    }

    fn forward_prepared(
        &self,
        x: &Tensor,
        cond_scales: &[Tensor],
        mut cache: Option<&mut Vec<RotatingKvCache>>,
    ) -> Result<Tensor> {
        let mut x = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            let layer_cache = cache.as_deref_mut().map(|c| &mut c[i]);
            x = layer.forward(&x, &cond_scales[i], layer_cache)?;
        }
        let x = self.norm.forward(&x)?;
        Ok(self.lm_head.forward(&x)?)
    }
}

#[derive(Debug, Clone)]
pub struct PreparedDecoderCondition {
    cond_scales: Vec<Tensor>,
}

#[derive(Debug, Clone)]
pub struct IncrementalEncoderState {
    pub audio_tail: Option<Vec<f32>>,
    conv1_tail: Option<Tensor>,
    conv2_tail: Option<Tensor>,
    encoder_cache: Option<Vec<RotatingKvCache>>,
    ds_buf: Option<Tensor>,
}

impl IncrementalEncoderState {
    pub fn new() -> Self {
        Self {
            audio_tail: None,
            conv1_tail: None,
            conv2_tail: None,
            encoder_cache: None,
            ds_buf: None,
        }
    }

    pub fn reset(&mut self) {
        self.audio_tail = None;
        self.conv1_tail = None;
        self.conv2_tail = None;
        self.encoder_cache = None;
        self.ds_buf = None;
    }
}

#[derive(Debug, Clone)]
pub struct VoxtralRealtime {
    pub config: ModelConfig,
    pub dtype: DType,
    encoder: CausalWhisperEncoder,
    adapter: AudioLanguageAdapter,
    language_model: LanguageModel,
    time_embedding: TimeEmbedding,
    encoder_dim: usize,
}

impl VoxtralRealtime {
    pub fn load(model_dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let config = ModelConfig::from_path(&model_dir.join("config.json"))?;
        let store = TensorStore::open(&model_dir.join("model.safetensors"))?;
        let group_size = config.quantization.group_size;

        let conv1_w_view = store.view("encoder.conv_layers_0_conv.conv.weight")?;
        let conv1_w_shape = conv1_w_view.shape().to_vec();
        let conv1_w_cpu = copy_f32(&conv1_w_view)?;
        let conv1_b_view = store.view("encoder.conv_layers_0_conv.conv.bias")?;
        let conv1_b_cpu = copy_f32(&conv1_b_view)?;
        let conv2_w_view = store.view("encoder.conv_layers_1_conv.conv.weight")?;
        let conv2_w_shape = conv2_w_view.shape().to_vec();
        let conv2_w_cpu = copy_f32(&conv2_w_view)?;
        let conv2_b_view = store.view("encoder.conv_layers_1_conv.conv.bias")?;
        let conv2_b_cpu = copy_f32(&conv2_b_view)?;
        #[cfg(feature = "metal")]
        let (conv1_metal, conv2_metal) =
            if matches!(device, Device::Metal(_)) && dtype == DType::F16 {
                let metal = match device {
                    Device::Metal(metal) => metal,
                    _ => unreachable!(),
                };
                let conv1_w = view_f16_bits(&conv1_w_view)?;
                let conv1_b = view_f16_bits(&conv1_b_view)?;
                let conv2_w = view_f16_bits(&conv2_w_view)?;
                let conv2_b = view_f16_bits(&conv2_b_view)?;
                (
                    Some(MetalCausalConv1d::new(
                        metal.new_buffer_with_data(conv1_w.as_ref())?,
                        metal.new_buffer_with_data(conv1_b.as_ref())?,
                        conv1_w_shape[0],
                        conv1_w_shape[2],
                        conv1_w_shape[1],
                        1,
                    )),
                    Some(MetalCausalConv1d::new(
                        metal.new_buffer_with_data(conv2_w.as_ref())?,
                        metal.new_buffer_with_data(conv2_b.as_ref())?,
                        conv2_w_shape[0],
                        conv2_w_shape[2],
                        conv2_w_shape[1],
                        2,
                    )),
                )
            } else {
                (None, None)
            };

        let encoder_rope = RotaryEmbedding::new(
            131_072,
            config.encoder_args.head_dim,
            config.encoder_args.rope_theta,
            device,
            dtype,
        )?;
        let decoder_rope = RotaryEmbedding::new(
            131_072,
            config.decoder.head_dim,
            config.decoder.rope_theta,
            device,
            dtype,
        )?;

        let mut encoder_layers = Vec::with_capacity(config.encoder_args.n_layers);
        for i in 0..config.encoder_args.n_layers {
            let prefix = format!("encoder.transformer_layers.{i}");
            let q_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.attention.wq"),
                device,
                dtype,
                group_size,
                Some(&format!("{prefix}.attention.wq.bias")),
            )?;
            let k_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.attention.wk"),
                device,
                dtype,
                group_size,
                None,
            )?;
            let v_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.attention.wv"),
                device,
                dtype,
                group_size,
                Some(&format!("{prefix}.attention.wv.bias")),
            )?;
            let o_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.attention.wo"),
                device,
                dtype,
                group_size,
                Some(&format!("{prefix}.attention.wo.bias")),
            )?;
            let attn_norm_weight = load_dense_tensor(
                &store,
                &format!("{prefix}.attention_norm.weight"),
                device,
                dtype,
            )?;
            let ffn_norm_weight =
                load_dense_tensor(&store, &format!("{prefix}.ffn_norm.weight"), device, dtype)?;
            let gate_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.feed_forward_w1"),
                device,
                dtype,
                group_size,
                None,
            )?;
            let up_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.feed_forward_w3"),
                device,
                dtype,
                group_size,
                None,
            )?;
            let down_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.feed_forward_w2"),
                device,
                dtype,
                group_size,
                Some(&format!("{prefix}.feed_forward_w2.bias")),
            )?;
            encoder_layers.push(EncoderLayer {
                attn_norm: RmsNorm::new(attn_norm_weight, config.encoder_args.norm_eps),
                attention: EncoderAttention {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    rope: encoder_rope.clone(),
                    n_heads: config.encoder_args.n_heads,
                    head_dim: config.encoder_args.head_dim,
                    scale: (config.encoder_args.head_dim as f64).powf(-0.5),
                },
                ffn_norm: RmsNorm::new(ffn_norm_weight, config.encoder_args.norm_eps),
                mlp: EncoderSwiGlu {
                    gate_proj,
                    up_proj,
                    down_proj,
                },
            });
        }

        let mut decoder_layers = Vec::with_capacity(config.decoder.n_layers);
        for i in 0..config.decoder.n_layers {
            let prefix = format!("decoder.layers.{i}");
            let q_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.attention.wq"),
                device,
                dtype,
                group_size,
                None,
            )?;
            let k_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.attention.wk"),
                device,
                dtype,
                group_size,
                None,
            )?;
            let v_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.attention.wv"),
                device,
                dtype,
                group_size,
                None,
            )?;
            let o_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.attention.wo"),
                device,
                dtype,
                group_size,
                None,
            )?;
            let attn_norm_weight = load_dense_tensor(
                &store,
                &format!("{prefix}.attention_norm.weight"),
                device,
                dtype,
            )?;
            let ffn_norm_weight =
                load_dense_tensor(&store, &format!("{prefix}.ffn_norm.weight"), device, dtype)?;
            let gate_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.feed_forward_w1"),
                device,
                dtype,
                group_size,
                None,
            )?;
            let up_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.feed_forward_w3"),
                device,
                dtype,
                group_size,
                None,
            )?;
            let down_proj = load_quantized_linear(
                &store,
                &format!("{prefix}.feed_forward_w2"),
                device,
                dtype,
                group_size,
                None,
            )?;
            let ada_down = load_dense_tensor(
                &store,
                &format!("{prefix}.ada_rms_norm_t_cond.ada_down.weight"),
                device,
                dtype,
            )?;
            let ada_up = load_dense_tensor(
                &store,
                &format!("{prefix}.ada_rms_norm_t_cond.ada_up.weight"),
                device,
                dtype,
            )?;
            decoder_layers.push(DecoderLayer {
                attn_norm: RmsNorm::new(attn_norm_weight, config.decoder.norm_eps),
                attention: DecoderAttention {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    rope: decoder_rope.clone(),
                    n_heads: config.decoder.n_heads,
                    n_kv_heads: config.decoder.n_kv_heads,
                    head_dim: config.decoder.head_dim,
                    scale: (config.decoder.head_dim as f64).powf(-0.5),
                },
                ada_norm: AdaptiveNorm {
                    linear_in: Linear::new(ada_down, None),
                    linear_out: Linear::new(ada_up, None),
                },
                ffn_norm: RmsNorm::new(ffn_norm_weight, config.decoder.norm_eps),
                mlp: DecoderSwiGlu {
                    gate_proj,
                    up_proj,
                    down_proj,
                },
            });
        }

        let encoder = CausalWhisperEncoder {
            conv1: CausalConv1d::new(
                conv1_w_cpu,
                conv1_b_cpu,
                #[cfg(feature = "metal")]
                conv1_metal,
                conv1_w_shape[0],
                conv1_w_shape[2],
                conv1_w_shape[1],
                dtype,
                1,
                2,
            ),
            conv2: CausalConv1d::new(
                conv2_w_cpu,
                conv2_b_cpu,
                #[cfg(feature = "metal")]
                conv2_metal,
                conv2_w_shape[0],
                conv2_w_shape[2],
                conv2_w_shape[1],
                dtype,
                2,
                1,
            ),
            layers: encoder_layers,
            norm: RmsNorm::new(
                load_dense_tensor(&store, "encoder.transformer_norm.weight", device, dtype)?,
                config.encoder_args.norm_eps,
            ),
        };

        let adapter = AudioLanguageAdapter {
            w_in: Linear::new(
                load_dense_tensor(
                    &store,
                    "encoder.audio_language_projection_0.weight",
                    device,
                    dtype,
                )?,
                None,
            ),
            w_out: Linear::new(
                load_dense_tensor(
                    &store,
                    "encoder.audio_language_projection_2.weight",
                    device,
                    dtype,
                )?,
                None,
            ),
        };

        let embed_weight =
            load_dense_tensor(&store, "decoder.tok_embeddings.weight", device, dtype)?;
        let embed_tokens = Embedding::new(embed_weight.clone(), config.decoder.dim);
        let lm_head = Linear::new(embed_weight.clone(), None);
        let language_model = LanguageModel {
            embed_tokens,
            embed_weight,
            layers: decoder_layers,
            norm: RmsNorm::new(
                load_dense_tensor(&store, "decoder.norm.weight", device, dtype)?,
                config.decoder.norm_eps,
            ),
            lm_head,
        };

        Ok(Self {
            config,
            dtype,
            encoder,
            adapter,
            language_model,
            time_embedding: TimeEmbedding::new(3072, device)?,
            encoder_dim: 1280,
        })
    }

    pub fn decoder_cache(&self) -> Vec<RotatingKvCache> {
        (0..self.config.decoder.n_layers)
            .map(|_| RotatingKvCache::new(2, self.config.decoder.sliding_window))
            .collect()
    }

    pub fn encode_from_mel(&self, mel: &Tensor) -> Result<Tensor> {
        let mel = if mel.dim(0)? != N_MELS {
            bail!("expected mel shape [{N_MELS}, T], got {:?}", mel.dims());
        } else if mel.dim(1)? % 2 != 0 {
            mel.narrow(1, 1, mel.dim(1)? - 1)?
        } else {
            mel.clone()
        };
        let x = self.encoder.forward(&mel)?;
        let x = x.i(0)?;
        let len = x.dim(0)?;
        let rem = len % self.config.encoder_args.downsample_factor;
        let x = if rem != 0 {
            x.narrow(0, rem, len - rem)?
        } else {
            x
        };
        let len = x.dim(0)?;
        let x = x.reshape((
            len / self.config.encoder_args.downsample_factor,
            self.encoder_dim * self.config.encoder_args.downsample_factor,
        ))?;
        self.adapter.forward(&x)
    }

    pub fn debug_conv_from_mel(&self, mel: &Tensor) -> Result<Tensor> {
        let mel = if mel.dim(0)? != N_MELS {
            bail!("expected mel shape [{N_MELS}, T], got {:?}", mel.dims());
        } else if mel.dim(1)? % 2 != 0 {
            mel.narrow(1, 1, mel.dim(1)? - 1)?
        } else {
            mel.clone()
        };
        let x = self.encoder.forward_conv(&mel)?;
        Ok(x.transpose(1, 2)?.i(0)?)
    }

    pub fn debug_encoder_q0_from_mel(&self, mel: &Tensor) -> Result<Tensor> {
        let conv = self.debug_conv_from_mel(mel)?;
        Ok(self.encoder.layers[0].attention.q_proj.forward(&conv)?)
    }

    pub fn encode_step(
        &self,
        new_mel: &Tensor,
        state: &mut IncrementalEncoderState,
    ) -> Result<Option<Tensor>> {
        let new_mel = new_mel.unsqueeze(0)?;
        let (x, conv1_tail, conv2_tail) = self.encoder.forward_conv_step(
            &new_mel,
            state.conv1_tail.as_ref(),
            state.conv2_tail.as_ref(),
        )?;
        state.conv1_tail = Some(conv1_tail);
        state.conv2_tail = Some(conv2_tail);
        if state.encoder_cache.is_none() {
            state.encoder_cache = Some(
                (0..self.config.encoder_args.n_layers)
                    .map(|_| RotatingKvCache::new(2, 100_000))
                    .collect(),
            );
        }
        let x = self
            .encoder
            .forward_transformer(&x.transpose(1, 2)?, state.encoder_cache.as_mut())?
            .i(0)?;
        let x = if let Some(buf) = state.ds_buf.as_ref() {
            Tensor::cat(&[buf, &x], 0)?
        } else {
            x
        };
        let complete = (x.dim(0)? / self.config.encoder_args.downsample_factor)
            * self.config.encoder_args.downsample_factor;
        if complete == 0 {
            state.ds_buf = Some(x);
            return Ok(None);
        }
        state.ds_buf = if x.dim(0)? > complete {
            Some(x.narrow(0, complete, x.dim(0)? - complete)?)
        } else {
            None
        };
        let x = x.narrow(0, 0, complete)?.reshape((
            complete / self.config.encoder_args.downsample_factor,
            self.encoder_dim * self.config.encoder_args.downsample_factor,
        ))?;
        Ok(Some(self.adapter.forward(&x)?))
    }

    pub fn time_condition(&self, n_delay_tokens: usize) -> Result<Tensor> {
        self.time_embedding
            .forward(n_delay_tokens as f32, self.dtype)
    }

    pub fn prepare_decoder_condition(
        &self,
        n_delay_tokens: usize,
    ) -> Result<PreparedDecoderCondition> {
        let t_cond = self.time_condition(n_delay_tokens)?;
        Ok(PreparedDecoderCondition {
            cond_scales: self
                .language_model
                .prepare_cond_scales(&t_cond, self.dtype)?,
        })
    }

    pub fn embed_tokens(&self, ids: &Tensor) -> Result<Tensor> {
        self.language_model.embed(ids)
    }

    pub fn decode_prepared(
        &self,
        embeddings: &Tensor,
        cond: &PreparedDecoderCondition,
        cache: Option<&mut Vec<RotatingKvCache>>,
    ) -> Result<Tensor> {
        self.language_model
            .forward_prepared(embeddings, &cond.cond_scales, cache)
    }

    pub fn vocab_size(&self) -> usize {
        self.config.decoder.vocab_size
    }

    pub fn token_embedding_weight(&self) -> &Tensor {
        &self.language_model.embed_weight
    }
}
