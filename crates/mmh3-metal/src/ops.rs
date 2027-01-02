//! FP32 tensor operations, with packed low-precision inputs used inside matrix products.
use crate::{
    AttentionPrecision, Buffer, Device, Error, LinearPrecision, Result, check, mmh3_metal_matmul,
};
use mmh3_core::safetensors::DType;

#[derive(Clone)]
pub struct Array {
    pub(crate) buffer: Buffer,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}
pub(crate) struct RowMap {
    buffer: Buffer,
    len: usize,
    maximum: usize,
}

impl RowMap {
    pub fn new(device: &Device, rows: &[usize]) -> Result<Self> {
        let maximum = *rows
            .iter()
            .max()
            .ok_or_else(|| Error::new("empty row map".into()))?;
        if maximum > u32::MAX as usize {
            return Err(Error::new("row index too large".into()));
        }

        let bytes: Vec<_> = rows
            .iter()
            .flat_map(|&i| (i as u32).to_ne_bytes())
            .collect();
        Ok(Self {
            buffer: device.alloc(bytes.len(), Some(&bytes))?,
            len: rows.len(),
            maximum,
        })
    }
}

fn size(rows: usize, cols: usize) -> Result<usize> {
    let n = rows
        .checked_mul(cols)
        .filter(|&n| n > 0 && n <= u32::MAX as usize)
        .ok_or_else(|| Error::new("Metal array shape is empty or too large".into()))?;
    n.checked_mul(4)
        .ok_or_else(|| Error::new("Metal allocation size overflow".into()))
}

fn matrix_fits(a: usize, b: usize) -> bool {
    a.checked_mul(b)
        .is_some_and(|n| n > 0 && n <= i32::MAX as usize)
}

pub(crate) fn product_fits(
    rows: usize,
    outputs: usize,
    cols: usize,
    precision: LinearPrecision,
) -> bool {
    matrix_fits(rows, cols)
        && matrix_fits(outputs, cols)
        && matrix_fits(rows, outputs)
        && depth_fits(cols, precision)
}

// An INT8 activation in [-127, 127] can meet a weight of -128.
fn depth_fits(cols: usize, precision: LinearPrecision) -> bool {
    precision != LinearPrecision::Int8 || cols <= i32::MAX as usize / (127 * 128)
}

/// Queries per dense attention block, which Metal may split across threadgroups.
pub(crate) const TENSOR_ATTENTION_QUERIES: usize = 64;

/// Output rows and columns one threadgroup of `mpp_int8` or `mpp_fp16` answers.
const PRODUCT_TILE: (usize, usize) = (128, 64);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SwiGlu {
    Interleaved,
    Halves,
}

impl SwiGlu {
    pub(crate) fn fits(outputs: usize) -> bool {
        outputs.is_multiple_of(INT8_GROUP.1)
    }
}

/// What a product of INT8 weights does to its result besides restoring the rows' scales. Each
/// step is a pass over the whole output when it runs on its own, so the products on the matrix
/// units and the MPS product's one pass after it take them all at once.
#[derive(Default)]
pub(crate) struct Finish<'a> {
    /// One scale an output: the weight's own.
    pub scales: Option<&'a Array>,
    /// One bias an output.
    pub bias: Option<&'a Array>,
    /// A result of the product's shape to add, such as a LoRA's. The products on the matrix units
    /// write theirs over it.
    pub addend: Option<Array>,
    /// A LoRA whose up projection is still to run. The products on the matrix units run it a tile
    /// at a time, so its output is never written whole.
    pub lora: Option<Lora<'a>>,
    /// The order of a gated product's weights. Its two fragments write one fragment of outputs.
    pub swiglu: Option<SwiGlu>,
}

/// The result of a LoRA's down projection, `mid`, and the FP16 weights of its up projection, with
/// the adapter's scale in them.
pub(crate) struct Lora<'a> {
    pub mid: Array,
    pub up: &'a Buffer,
}

impl Finish<'_> {
    fn packed_width(&self, rows: usize, cols: usize, outputs: usize) -> Option<usize> {
        // SwiGLU reads both halves of the weights but only indexes the gated result.
        let width = if self.swiglu.is_some() {
            outputs / 2
        } else {
            outputs
        };
        (matrix_fits(rows, cols) && matrix_fits(outputs, cols) && matrix_fits(rows, width))
            .then_some(width)
    }

    fn check(&self, rows: usize, outputs: usize) -> Result<()> {
        let vector = |v: Option<&Array>| v.is_none_or(|v| v.shape() == [1, outputs]);
        if !vector(self.scales)
            || !vector(self.bias)
            || self
                .addend
                .as_ref()
                .is_some_and(|a| a.shape() != [rows, outputs])
            || self.lora.as_ref().is_some_and(|l| {
                l.mid.rows != rows
                    || !matrix_fits(rows, l.mid.cols)
                    || !matrix_fits(outputs, l.mid.cols)
                    || l.up.0.bytes != outputs * l.mid.cols * 2
            })
            || (self.swiglu.is_some()
                && (self.addend.is_some()
                    || (self.swiglu == Some(SwiGlu::Interleaved) && self.lora.is_some())
                    || !SwiGlu::fits(outputs)))
        {
            return Err(Error::new("product finish shapes mismatch".into()));
        }
        Ok(())
    }

    fn flags(&self) -> u32 {
        self.scales.is_some() as u32
            | (self.bias.is_some() as u32) << 1
            | (self.addend.is_some() as u32) << 2
            | (self.lora.is_some() as u32) << 3
            | (self.swiglu.is_some() as u32) << 4
    }

    /// The LoRA's up projection run whole and added to the addend, for a product that cannot run
    /// it a tile at a time.
    fn lora_into_addend(mut self, outputs: usize) -> Result<Self> {
        if let Some(lora) = self.lora.take() {
            let part = lora.mid.linear_half(lora.up, outputs)?;
            self.addend = Some(match self.addend.take() {
                Some(addend) => addend.add(&part)?,
                None => part,
            });
        }
        Ok(self)
    }

    /// The same steps, a pass each, for a product that cannot take them itself.
    pub(crate) fn apply(self, mut result: Array) -> Result<Array> {
        self.check(result.rows, result.cols)?;
        if self.swiglu.is_some() {
            return Err(Error::new("SwiGLU is the INT8 product's own".into()));
        }
        let this = self.lora_into_addend(result.cols)?;
        if let Some(scales) = this.scales {
            result = result.mul(scales)?;
        }
        if let Some(bias) = this.bias {
            result = result.add(bias)?;
        }
        if let Some(addend) = &this.addend {
            result = result.add(addend)?;
        }
        Ok(result)
    }
}

impl Array {
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    pub fn from_f32(device: &Device, rows: usize, cols: usize, data: &[f32]) -> Result<Self> {
        let bytes = size(rows, cols)?;
        if data.len() != bytes / 4 {
            return Err(Error::new("array data does not match its shape".into()));
        }

        // SAFETY: every f32 consists of four initialized bytes, read only during allocation.
        let data = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), bytes) };
        Ok(Self {
            buffer: device.alloc(bytes, Some(data))?,
            rows,
            cols,
        })
    }

    pub fn zeros(device: &Device, rows: usize, cols: usize) -> Result<Self> {
        let out = Self::empty(device, rows, cols)?;
        device.run(
            "fill_zero",
            &[&out.buffer],
            &[out.len() as u32],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    pub(crate) fn empty(device: &Device, rows: usize, cols: usize) -> Result<Self> {
        Ok(Self {
            buffer: device.scratch(size(rows, cols)?)?,
            rows,
            cols,
        })
    }

    pub fn to_f32(&self) -> Result<Vec<f32>> {
        self.buffer.to_f32()
    }

    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub(crate) fn device(&self) -> &Device {
        &self.buffer.0.device
    }

    pub(crate) fn reshape(&self, rows: usize, cols: usize) -> Result<Self> {
        if size(rows, cols)? / 4 != self.len() {
            return Err(Error::new("reshape changes the number of values".into()));
        }

        Ok(Self {
            buffer: self.buffer.clone(),
            rows,
            cols,
        })
    }

    pub fn linear(&self, weight: &Self) -> Result<Self> {
        if self.cols != weight.cols || !std::sync::Arc::ptr_eq(&self.device().0, &weight.device().0)
        {
            return Err(Error::new("matrix product shapes or devices differ".into()));
        }

        let out = Self::empty(self.device(), self.rows, weight.rows)?;
        // SAFETY: input, weight and output extents match M×K, N×K, M×N. All share a device.
        check(unsafe {
            mmh3_metal_matmul(
                self.device().0.0.as_ptr(),
                self.buffer.0.pointer.as_ptr(),
                weight.buffer.0.pointer.as_ptr(),
                out.buffer.0.pointer.as_ptr(),
                self.rows,
                weight.rows,
                self.cols,
                weight.rows,
                0,
                false,
            )
        })?;
        Ok(out)
    }

    /// `linear` written into `out` from its row `row` on, for a product whose input rows are built
    /// a slice at a time, such as the im2col rows of a long signal.
    pub(crate) fn linear_into(&self, weight: &Self, out: &Self, row: usize) -> Result<()> {
        if self.cols != weight.cols
            || out.cols != weight.rows
            || row.checked_add(self.rows).is_none_or(|end| end > out.rows)
            || !std::sync::Arc::ptr_eq(&self.device().0, &weight.device().0)
            || !std::sync::Arc::ptr_eq(&self.device().0, &out.device().0)
        {
            return Err(Error::new("matrix product shapes or devices differ".into()));
        }

        // SAFETY: input, weight and output extents match M×K, N×K and the M×N rows of the output
        // from `row`. All share a device.
        check(unsafe {
            mmh3_metal_matmul(
                self.device().0.0.as_ptr(),
                self.buffer.0.pointer.as_ptr(),
                weight.buffer.0.pointer.as_ptr(),
                out.buffer.0.pointer.as_ptr(),
                self.rows,
                weight.rows,
                self.cols,
                out.cols,
                row * out.cols,
                false,
            )
        })
    }

    /// Expand packed weights in reusable FP32 slabs of at most 32 MiB (or one weight row).
    /// Consecutive encoders on the same queue order scratch writes after the previous MPS read.
    pub(crate) fn linear_packed(
        &self,
        weight: &Buffer,
        outputs: usize,
        dtype: DType,
    ) -> Result<Self> {
        self.linear_packed_slab(
            weight,
            outputs,
            dtype,
            (32 * 1024 * 1024 / 4 / self.cols).max(1),
        )
    }

    pub(crate) fn linear_packed_slab(
        &self,
        weight: &Buffer,
        outputs: usize,
        dtype: DType,
        slab_rows: usize,
    ) -> Result<Self> {
        if !std::sync::Arc::ptr_eq(&self.device().0, &weight.0.device.0)
            || outputs
                .checked_mul(self.cols)
                .and_then(|n| n.checked_mul(dtype.size_in_bytes()))
                != Some(weight.0.bytes)
            || slab_rows == 0
        {
            return Err(Error::new("packed matrix shape or device mismatch".into()));
        }

        size(outputs, self.cols)?;
        let out = Self::empty(self.device(), self.rows, outputs)?;
        let scratch = Self::empty(self.device(), slab_rows.min(outputs), self.cols)?;
        for first in (0..outputs).step_by(slab_rows) {
            let count = slab_rows.min(outputs - first);
            self.device().run(
                "convert_float",
                &[weight, &scratch.buffer],
                &[
                    (count * self.cols) as u32,
                    dtype_code(dtype)?,
                    (first * self.cols) as u32,
                ],
                count * self.cols,
                false,
            )?;
            // SAFETY: each product writes a disjoint column slab in the full output matrix.
            // The command buffer retains scratch until all encoded reads complete.
            check(unsafe {
                mmh3_metal_matmul(
                    self.device().0.0.as_ptr(),
                    self.buffer.0.pointer.as_ptr(),
                    scratch.buffer.0.pointer.as_ptr(),
                    out.buffer.0.pointer.as_ptr(),
                    self.rows,
                    count,
                    self.cols,
                    outputs,
                    first,
                    false,
                )
            })?;
        }

        Ok(out)
    }

    /// MPP reads checkpoint INT8 bytes directly; only the current activation is packed.
    pub(crate) fn linear_int8(
        &self,
        weight: &Buffer,
        outputs: usize,
        precision: LinearPrecision,
        finish: Finish,
    ) -> Result<Self> {
        self.packed_product(Packing::Plain, weight, outputs, precision, finish)
    }

    /// `linear_int8` of these rows rotated by ConvRot's Hadamard transform, which a ConvRot
    /// layer's weights expect. The rotation happens as the rows are packed.
    pub(crate) fn rotate_linear_int8(
        &self,
        weight: &Buffer,
        outputs: usize,
        precision: LinearPrecision,
        finish: Finish,
    ) -> Result<Self> {
        self.packed_product(Packing::Rotate, weight, outputs, precision, finish)
    }

    /// `rotate_linear_int8` of SwiGLU of these rows, an MLP's gate and up halves side by side.
    /// SwiGLU happens as the rows are packed, so the gated rows are never written out.
    pub(crate) fn swiglu_rotate_linear_int8(
        &self,
        weight: &Buffer,
        outputs: usize,
        precision: LinearPrecision,
        finish: Finish,
    ) -> Result<Self> {
        self.packed_product(Packing::GatedRotate, weight, outputs, precision, finish)
    }

    fn packed_product(
        &self,
        packing: Packing,
        weight: &Buffer,
        outputs: usize,
        precision: LinearPrecision,
        finish: Finish,
    ) -> Result<Self> {
        let gated = matches!(packing, Packing::GatedPlain | Packing::GatedRotate);
        let rotated = matches!(packing, Packing::Rotate | Packing::GatedRotate);
        if gated && !self.cols.is_multiple_of(2) {
            return Err(Error::new("SwiGLU requires two equal halves".into()));
        }
        let cols = if gated { self.cols / 2 } else { self.cols };
        if !std::sync::Arc::ptr_eq(&self.device().0, &weight.0.device.0)
            || outputs.checked_mul(cols) != Some(weight.0.bytes)
        {
            return Err(Error::new("packed matrix shape or device mismatch".into()));
        }

        size(outputs, cols)?;
        if precision == LinearPrecision::Fp32
            || self.len() > i32::MAX as usize
            || finish.packed_width(self.rows, cols, outputs).is_none()
            || !depth_fits(cols, precision)
        {
            let input = match packing {
                Packing::Plain => self.clone(),
                Packing::GatedPlain => self.swiglu()?,
                Packing::Rotate => self.rotate()?,
                Packing::GatedRotate => self.swiglu()?.rotate()?,
            };
            return finish.apply(input.linear_packed(weight, outputs, DType::I8)?);
        }
        if rotated && !cols.is_multiple_of(256) {
            return Err(Error::new(
                "ConvRot requires a multiple of 256 features".into(),
            ));
        }

        self.pack(packing, precision)?
            .product(weight, outputs, finish)
    }

    /// The product of an input that another rank already rotated and quantized: INT8 values with
    /// one FP32 scale a row, as the exchange carries them. A rank must not quantize these again.
    /// The rounding is not idempotent, so two ranks projecting the same tokens would disagree
    /// about them, and a block's attention would see two different sequences.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_quantized(
        device: &Device,
        input: &Buffer,
        scales: &Self,
        weight: &Buffer,
        rows: usize,
        cols: usize,
        outputs: usize,
        precision: LinearPrecision,
        finish: Finish,
    ) -> Result<Self> {
        let values = size(rows, cols)? / 4;
        if input.0.bytes < values
            || scales.rows != rows
            || scales.cols != 1
            || outputs.checked_mul(cols) != Some(weight.0.bytes)
        {
            return Err(Error::new("quantized input shape mismatch".into()));
        }

        // The packed roads take the INT8 values as they are: a value in [-127, 127] is exact as a
        // half, and the scale is applied to the rows of the result either way.
        if precision != LinearPrecision::Fp32 {
            let packed = if precision == LinearPrecision::Int8 {
                input.clone()
            } else {
                let halves = device.scratch(values * 2)?;
                device.run(
                    "int8_to_half",
                    &[input, &halves],
                    &[values as u32, 0],
                    values,
                    false,
                )?;
                halves
            };
            return Self::product_of_packed(
                device, &packed, scales, weight, rows, cols, outputs, precision, finish,
            );
        }

        finish.apply(
            Self::from_quantized(device, input, scales, rows, cols)?.linear_packed(
                weight,
                outputs,
                DType::I8,
            )?,
        )
    }

    /// An input another rank rotated and quantized, back in FP32 and still rotated. Rotated is
    /// what a rotated weight wants: rotating one side alone is a different product, and one that
    /// runs.
    pub(crate) fn from_quantized(
        device: &Device,
        input: &Buffer,
        scales: &Self,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let values = size(rows, cols)? / 4;
        if input.0.bytes < values || scales.rows != rows || scales.cols != 1 {
            return Err(Error::new("quantized input shape mismatch".into()));
        }

        let restored = Self::empty(device, rows, cols)?;
        device.run(
            "dequantize_rows",
            &[input, &scales.buffer, &restored.buffer],
            &[values as u32, cols as u32],
            values,
            false,
        )?;
        Ok(restored)
    }

    /// The product once the input is packed for `precision`: INT8 values where it is INT8 and
    /// halves otherwise, with one scale a row beside them. The scale is applied to the rows of the
    /// result, so either packing answers with the same values.
    #[allow(clippy::too_many_arguments)]
    fn product_of_packed(
        device: &Device,
        packed: &Buffer,
        scales: &Self,
        weight: &Buffer,
        rows: usize,
        cols: usize,
        outputs: usize,
        precision: LinearPrecision,
        finish: Finish,
    ) -> Result<Self> {
        if !depth_fits(cols, precision) {
            return Err(Error::new("packed product too large".into()));
        }
        finish.check(rows, outputs)?;
        let width = finish
            .packed_width(rows, cols, outputs)
            .ok_or_else(|| Error::new("packed matrix too large".into()))?;
        if finish.swiglu.is_some() && precision != LinearPrecision::Int8 {
            return Err(Error::new("SwiGLU is the INT8 product's own".into()));
        }
        let finish = if precision == LinearPrecision::MpsFp16 {
            finish.lora_into_addend(outputs)?
        } else {
            finish
        };
        let flags = finish.flags();
        // An absent vector binds the row scales in its place, which the flags then never read.
        let output_scales = finish.scales.map_or(&scales.buffer, |v| &v.buffer);
        let bias = finish.bias.map_or(&scales.buffer, |v| &v.buffer);
        if precision == LinearPrecision::MpsFp16 {
            let out = Self::empty(device, rows, outputs)?;
            let slab_rows = (32 * 1024 * 1024 / 2 / cols).max(1);
            let scratch = device.scratch(slab_rows.min(outputs) * cols * 2)?;
            for first in (0..outputs).step_by(slab_rows) {
                let count = slab_rows.min(outputs - first);
                device.run(
                    "int8_to_half",
                    &[weight, &scratch],
                    &[(count * cols) as u32, (first * cols) as u32],
                    count * cols,
                    false,
                )?;
                // SAFETY: FP16 inputs cover M×K and the current N×K slab; output is FP32.
                check(unsafe {
                    mmh3_metal_matmul(
                        device.0.0.as_ptr(),
                        packed.0.pointer.as_ptr(),
                        scratch.0.pointer.as_ptr(),
                        out.buffer.0.pointer.as_ptr(),
                        rows,
                        count,
                        cols,
                        outputs,
                        first,
                        true,
                    )
                })?;
            }

            let addend = finish.addend.as_ref().map_or(&out.buffer, |a| &a.buffer);
            device.run(
                "finish_linear",
                &[&out.buffer, &scales.buffer, output_scales, bias, addend],
                &[out.len() as u32, outputs as u32, flags],
                out.len(),
                false,
            )?;
            return Ok(out);
        }

        // The products on the matrix units add what their output holds, so an addend is theirs.
        let (mid, up, rank) = match &finish.lora {
            Some(lora) => (&lora.mid.buffer, lora.up, lora.mid.cols),
            None => (&scales.buffer, &scales.buffer, 0),
        };
        let out = match finish.addend {
            Some(addend) => addend,
            None => Self::empty(device, rows, width)?,
        };
        let (kernel, groups) = if precision != LinearPrecision::Int8 {
            (
                "mpp_fp16",
                rows.div_ceil(PRODUCT_TILE.0) * outputs.div_ceil(PRODUCT_TILE.1),
            )
        } else {
            let whole = outputs >= INT8_GROUP.1 && cols.is_multiple_of(INT8_PRODUCT_DEPTH);
            // Once a full height fits, the inside kernel can use unchecked loads on both sides.
            if whole && rows < INT8_GROUP.0 {
                let kernel = if finish.swiglu == Some(SwiGlu::Halves) {
                    "mpp_int8_halves_short"
                } else {
                    "mpp_int8_short"
                };
                (kernel, outputs.div_ceil(INT8_SHORT_COLUMNS))
            } else if whole && outputs <= INT8_PRODUCT_TILE && finish.swiglu.is_none() {
                (
                    "mpp_int8_narrow",
                    rows.div_ceil(INT8_GROUP.0) * outputs.div_ceil(INT8_GROUP.1),
                )
            } else {
                let name = match (finish.swiglu, whole) {
                    (Some(SwiGlu::Halves), true) => "mpp_int8_halves_inside",
                    (Some(SwiGlu::Halves), false) => "mpp_int8_halves",
                    (_, true) => "mpp_int8_inside",
                    (_, false) => "mpp_int8",
                };
                (
                    name,
                    rows.div_ceil(INT8_PRODUCT_TILE) * outputs.div_ceil(INT8_PRODUCT_TILE),
                )
            }
        };
        device.run(
            kernel,
            &[
                packed,
                weight,
                &out.buffer,
                &scales.buffer,
                output_scales,
                bias,
                mid,
                up,
            ],
            &[
                rows as u32,
                outputs as u32,
                cols as u32,
                flags,
                rank as u32,
                if precision == LinearPrecision::Int8 {
                    INT8_PRODUCT_BAND
                } else {
                    product_band(rows, outputs, cols)
                },
            ],
            groups,
            true,
        )?;
        Ok(out)
    }

    /// `self · weightᵀ` on the matrix units for `outputs` rows of FP16 weights, `self.cols` each,
    /// with the FP32 rows as they are: the two products of a LoRA.
    pub(crate) fn linear_half(&self, weight: &Buffer, outputs: usize) -> Result<Self> {
        if !std::sync::Arc::ptr_eq(&self.device().0, &weight.0.device.0)
            || outputs.checked_mul(self.cols * 2) != Some(weight.0.bytes)
        {
            return Err(Error::new("FP16 weight shape or device mismatch".into()));
        }
        if !product_fits(self.rows, outputs, self.cols, LinearPrecision::Fp16) {
            return Err(Error::new("FP16 weight product too large".into()));
        }

        let out = Self::empty(self.device(), self.rows, outputs)?;
        self.device().run(
            "mpp_lora",
            &[&self.buffer, weight, &out.buffer],
            &[self.rows as u32, outputs as u32, self.cols as u32],
            self.rows.div_ceil(64) * outputs.div_ceil(64),
            true,
        )?;
        Ok(out)
    }

    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, 0)
    }

    /// `self + delta × scale`, `scale` a row of `self.cols` values, in one pass.
    pub(crate) fn add_scaled(&self, delta: &Self, scale: &Self) -> Result<Self> {
        if delta.shape() != self.shape() || scale.len() != self.cols {
            return Err(Error::new("incompatible elementwise shapes".into()));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "add_scaled",
            &[&self.buffer, &delta.buffer, &scale.buffer, &out.buffer],
            &[self.len() as u32, self.cols as u32],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, 1)
    }

    fn binary(&self, rhs: &Self, operation: u32) -> Result<Self> {
        if rhs.cols != self.cols || !(rhs.rows == 1 || rhs.rows == self.rows) {
            return Err(Error::new("incompatible elementwise shapes".into()));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "binary_op",
            &[&self.buffer, &rhs.buffer, &out.buffer],
            &[self.len() as u32, rhs.len() as u32, operation],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    pub fn unary(&self, operation: u32, scale: f32) -> Result<Self> {
        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "unary_op",
            &[&self.buffer, &out.buffer],
            &[self.len() as u32, operation, scale.to_bits()],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    /// GELU, with the tanh approximation or the exact error function.
    pub fn gelu(&self, tanh_approximation: bool) -> Result<Self> {
        self.unary(if tanh_approximation { 3 } else { 4 }, 1.0)
    }

    pub fn slice(&self, row: usize, rows: usize, col: usize, cols: usize) -> Result<Self> {
        if row.checked_add(rows).is_none_or(|end| end > self.rows)
            || col.checked_add(cols).is_none_or(|end| end > self.cols)
        {
            return Err(Error::new("slice is outside the array".into()));
        }

        let out = Self::empty(self.device(), rows, cols)?;
        self.device().run(
            "slice_rows",
            &[&self.buffer, &out.buffer],
            &[
                out.len() as u32,
                self.cols as u32,
                cols as u32,
                row as u32,
                col as u32,
            ],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    pub fn concat(parts: &[Self], columns: bool) -> Result<Self> {
        let first = parts
            .first()
            .ok_or_else(|| Error::new("cannot concatenate no arrays".into()))?;
        let (rows, cols) = if columns {
            if parts.iter().any(|p| p.rows != first.rows) {
                return Err(Error::new("concat row mismatch".into()));
            }

            (first.rows, parts.iter().map(|p| p.cols).sum())
        } else {
            if parts.iter().any(|p| p.cols != first.cols) {
                return Err(Error::new("concat column mismatch".into()));
            }

            (parts.iter().map(|p| p.rows).sum(), first.cols)
        };

        let out = Self::empty(first.device(), rows, cols)?;
        let mut offset = 0;
        for p in parts {
            first.device().run(
                "copy_rows",
                &[&p.buffer, &out.buffer],
                &[
                    p.len() as u32,
                    p.cols as u32,
                    cols as u32,
                    if columns { 0 } else { offset },
                    if columns { offset } else { 0 },
                ],
                p.len(),
                false,
            )?;
            offset += if columns {
                p.cols as u32
            } else {
                p.rows as u32
            };
        }

        Ok(out)
    }

    /// RMS normalization, or LayerNorm when center is true.
    pub fn norm(&self, weight: &Self, epsilon: f32, center: bool) -> Result<Self> {
        if weight.len() != self.cols {
            return Err(Error::new(
                "normalization weight has the wrong width".into(),
            ));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "normalize",
            &[&self.buffer, &weight.buffer, &out.buffer],
            &[self.cols as u32, epsilon.to_bits(), center as u32],
            self.rows,
            true,
        )?;
        Ok(out)
    }

    /// softmax(scale · row) of each row.
    pub fn softmax(&self, scale: f32) -> Result<Self> {
        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "softmax_rows",
            &[&self.buffer, &out.buffer],
            &[self.cols as u32, scale.to_bits()],
            self.rows,
            true,
        )?;
        Ok(out)
    }

    pub fn transpose(&self) -> Result<Self> {
        let out = Self::empty(self.device(), self.cols, self.rows)?;
        self.device().run(
            "transpose",
            &[&self.buffer, &out.buffer],
            &[self.len() as u32, self.rows as u32, self.cols as u32],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    pub fn rope(&self, heads: usize, angles: &Self) -> Result<Self> {
        if heads == 0
            || !self.cols.is_multiple_of(heads)
            || angles.rows != self.rows
            || angles.cols * 2 > self.cols / heads
        {
            return Err(Error::new("invalid rotary embedding shape".into()));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "rotary",
            &[&self.buffer, &angles.buffer, &out.buffer],
            &[
                self.len() as u32,
                self.cols as u32,
                (self.cols / heads) as u32,
                angles.cols as u32,
            ],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    /// Online softmax: memory is O(tokens × heads × head_dim), never O(tokens²).
    pub fn attention(
        &self,
        key: &Self,
        value: &Self,
        heads: usize,
        kv_heads: usize,
        causal: bool,
    ) -> Result<Self> {
        if heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || !self.cols.is_multiple_of(heads)
            || self.cols / heads > 256
            || key.rows != value.rows
            || key.cols != value.cols
            || key.cols != kv_heads * (self.cols / heads)
            || (causal && self.rows != key.rows)
        {
            return Err(Error::new("unsupported attention layout".into()));
        }

        float_attention(
            self.device(),
            [&self.buffer, &key.buffer, &value.buffer],
            [self.rows, key.rows, 1],
            heads,
            kv_heads,
            self.cols / heads,
            causal,
        )
    }

    /// `attention` at `precision`. FP16 takes the matrix units for heads of up to 128 where the
    /// device has them, and anything else is the FP32 attention.
    pub fn attention_at(
        &self,
        key: &Self,
        value: &Self,
        heads: usize,
        kv_heads: usize,
        causal: bool,
        precision: AttentionPrecision,
    ) -> Result<Self> {
        if precision.on_matrix_units()
            && heads > 0
            && kv_heads > 0
            && heads.is_multiple_of(kv_heads)
            && self.cols.is_multiple_of(heads)
            && self.cols / heads <= 128
            && key.cols == kv_heads * (self.cols / heads)
            && key.shape() == value.shape()
            && !(causal && self.rows != key.rows)
            && self.device().supports_tensor_ops()
        {
            return self.tensor_attention(key, value, heads, kv_heads, causal);
        }
        self.attention(key, value, heads, kv_heads, causal)
    }

    /// Attention over heads of up to 128 on the matrix units: FP16 copies of the inputs, FP32
    /// softmax and accumulation. See `flash_attention`, which takes heads of 64, 96 or 128, so a
    /// head of another width goes in padded with zeros to the next of them. The zeros add nothing
    /// to the scores or the output, and the queries take the scale of the padded width off.
    fn tensor_attention(
        &self,
        key: &Self,
        value: &Self,
        heads: usize,
        kv_heads: usize,
        causal: bool,
    ) -> Result<Self> {
        let dim = self.cols / heads;
        let Some(&padded) = [64, 96, 128].iter().find(|&&width| width >= dim) else {
            return Err(Error::new(format!(
                "no attention on the matrix units for heads of {dim}"
            )));
        };
        if padded == dim {
            let (q, k, v) = (self.to_half()?, key.to_half()?, value.to_half()?);
            return half_attention(
                self.device(),
                [&q, &k, &v],
                [self.rows, key.rows, 1],
                heads,
                kv_heads,
                dim,
                causal,
            );
        }
        let scale = (padded as f32 / dim as f32).sqrt();
        let (q, k, v) = (
            self.pad_heads(dim, padded, scale)?,
            key.pad_heads(dim, padded, 1.0)?,
            value.pad_heads(dim, padded, 1.0)?,
        );
        let out = half_attention(
            self.device(),
            [&q, &k, &v],
            [self.rows, key.rows, 1],
            heads,
            kv_heads,
            padded,
            causal,
        )?;
        let unpadded = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "unpad_heads",
            &[&out.buffer, &unpadded.buffer],
            &[unpadded.len() as u32, dim as u32, padded as u32],
            unpadded.len(),
            false,
        )?;
        Ok(unpadded)
    }

    /// The FP16 copy of an attention input with each head of `dim` values padded with zeros to
    /// `padded` and multiplied by `scale`.
    fn pad_heads(&self, dim: usize, padded: usize, scale: f32) -> Result<Buffer> {
        let values = self.len() / dim * padded;
        let copy = self.device().scratch(values * 2)?;
        self.device().run(
            "pad_heads_to_half",
            &[&self.buffer, &copy],
            &[values as u32, dim as u32, padded as u32, scale.to_bits()],
            values,
            false,
        )?;
        Ok(copy)
    }

    /// A block's attention inputs from its qkv projection's output, rows of `[3][heads][dim]`, or
    /// of `[heads][3][dim]` with `per_head`, for heads of up to 256:
    /// the queries and keys RMS-normalized per head by `q_norm` and `k_norm` and rotated by
    /// `angles`, and all three in FP16 for the matrix units with `half`. With `int8`, which takes
    /// `half`, the queries and keys are also quantized to INT8 for the scores, one scale a token
    /// and head. One pass reads the projection and writes what the attention reads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_inputs(
        &self,
        heads: usize,
        (q_norm, k_norm): (&Self, &Self),
        epsilon: f32,
        angles: Option<&Self>,
        half: bool,
        per_head: bool,
        int8: bool,
    ) -> Result<AttentionInputs> {
        let dim = self.cols / 3 / heads.max(1);
        let inner = heads * dim;
        let pairs = angles.map_or(0, |angles| angles.cols);
        if heads == 0
            || self.cols != 3 * inner
            || dim > 256
            || q_norm.len() != dim
            || k_norm.len() != dim
            || angles.is_some_and(|angles| angles.rows != self.rows || 2 * pairs > dim)
            || (int8 && !half)
        {
            return Err(Error::new("invalid attention input shapes".into()));
        }

        let device = self.device();
        let bytes = self.rows * inner * if half { 2 } else { 4 };
        let (query, key, value) = (
            device.scratch(bytes)?,
            device.scratch(bytes)?,
            device.scratch(bytes)?,
        );
        let quantized = int8
            .then(|| -> Result<QuantizedQueryKeys> {
                Ok(QuantizedQueryKeys {
                    query: device.scratch(self.rows * inner)?,
                    key: device.scratch(self.rows * inner)?,
                    scales: device.scratch(2 * self.rows * heads * 4)?,
                })
            })
            .transpose()?;
        device.run(
            "attention_inputs",
            &[
                &self.buffer,
                &q_norm.buffer,
                &k_norm.buffer,
                &angles.unwrap_or(q_norm).buffer,
                &query,
                &key,
                &value,
                quantized.as_ref().map_or(&value, |q| &q.query),
                quantized.as_ref().map_or(&value, |q| &q.key),
                quantized.as_ref().map_or(&value, |q| &q.scales),
            ],
            &[
                heads as u32,
                pairs as u32,
                half as u32,
                epsilon.to_bits(),
                dim as u32,
                per_head as u32,
                int8 as u32,
                self.rows as u32,
            ],
            self.rows,
            true,
        )?;
        Ok(AttentionInputs {
            query,
            key,
            value,
            rows: self.rows,
            heads,
            dim,
            half,
            quantized,
        })
    }

    /// The FP16 copy of an input that the attention on the matrix units reads.
    pub(crate) fn to_half(&self) -> Result<Buffer> {
        let copy = self.device().scratch(self.len() * 2)?;
        self.device().run(
            "float_to_half",
            &[&self.buffer, &copy],
            &[self.len() as u32],
            self.len(),
            false,
        )?;
        Ok(copy)
    }

    /// `swiglu` of rows whose values alternate 16 gates and their 16 up values.
    #[cfg(test)]
    pub(crate) fn swiglu_interleaved(&self) -> Result<Self> {
        if !self.cols.is_multiple_of(32) {
            return Err(Error::new(
                "interleaved SwiGLU needs whole groups of 32".into(),
            ));
        }

        let out = Self::empty(self.device(), self.rows, self.cols / 2)?;
        self.device().run(
            "swiglu_interleaved",
            &[&self.buffer, &out.buffer],
            &[out.len() as u32, out.cols as u32],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    pub fn swiglu(&self) -> Result<Self> {
        if !self.cols.is_multiple_of(2) {
            return Err(Error::new("SwiGLU requires two equal halves".into()));
        }

        let out = Self::empty(self.device(), self.rows, self.cols / 2)?;
        self.device().run(
            "swiglu",
            &[&self.buffer, &out.buffer],
            &[out.len() as u32, out.cols as u32],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    /// A residual stream's next block input in one pass, as `add_gated`, `norm_modulate` and the
    /// packing of `rotate_linear_int8` would make it: `self`, plus `delta` gated by chunk `gate` of
    /// its row of `gates` when there is one, normalized without centering by `weight`, modulated by
    /// chunks `shift` and `scale` of its row of `m`, rotated and packed for `precision`. Returns
    /// the new residual when there was a delta, the rows before rotation with `keep`, which a
    /// LoRA's down projection reads, and the packed rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_norm_pack(
        &self,
        delta: Option<(&Self, &Self, usize)>,
        weight: &Self,
        epsilon: f32,
        (m, rows, shift, scale): (&Self, &RowMap, usize, usize),
        precision: LinearPrecision,
        keep: bool,
    ) -> Result<(Option<Self>, Option<Self>, PackedRows)> {
        let chunks = |table: &Self| table.cols / self.cols;
        if !PackedRows::fit(self.cols, precision)
            || weight.len() != self.cols
            || rows.len != self.rows
            || rows.maximum >= m.rows
            || !m.cols.is_multiple_of(self.cols)
            || shift.max(scale) >= chunks(m)
            || delta.is_some_and(|(delta, gates, gate)| {
                delta.shape() != self.shape()
                    || rows.maximum >= gates.rows
                    || !gates.cols.is_multiple_of(self.cols)
                    || gate >= chunks(gates)
            })
        {
            return Err(Error::new("invalid add_norm_pack shapes".into()));
        }

        let device = self.device();
        let int8 = precision == LinearPrecision::Int8;
        let hidden = delta
            .map(|_| Self::empty(device, self.rows, self.cols))
            .transpose()?;
        let normed = keep
            .then(|| Self::empty(device, self.rows, self.cols))
            .transpose()?;
        let packed = device.scratch(self.len() * if int8 { 1 } else { 2 })?;
        let scales = Self::empty(device, self.rows, 1)?;
        let (delta_buffer, gates, gate) = match delta {
            Some((delta, gates, gate)) => (&delta.buffer, gates, gate),
            None => (&self.buffer, m, 0),
        };
        device.run(
            "add_norm_pack",
            &[
                &self.buffer,
                delta_buffer,
                &gates.buffer,
                &m.buffer,
                &rows.buffer,
                &weight.buffer,
                hidden.as_ref().map_or(&self.buffer, |h| &h.buffer),
                normed.as_ref().map_or(&self.buffer, |n| &n.buffer),
                &packed,
                &scales.buffer,
            ],
            &[
                self.cols as u32,
                epsilon.to_bits(),
                m.cols as u32,
                shift as u32,
                scale as u32,
                delta.is_some() as u32,
                gate as u32,
                gates.cols as u32,
                int8 as u32,
                keep as u32,
                delta.is_some() as u32,
            ],
            self.rows,
            true,
        )?;
        Ok((
            hidden,
            normed,
            PackedRows {
                buffer: packed,
                scales,
                rows: self.rows,
                cols: self.cols,
                precision,
            },
        ))
    }

    /// Update the residual in FP32 and pack its uncentred RMS norm directly for an FP16 product.
    pub(crate) fn add_norm_pack_fp16(
        &self,
        delta: &Self,
        scale: &Self,
        weight: &Self,
        epsilon: f32,
    ) -> Result<(Self, PackedRows)> {
        if self.cols != PackedRows::PLAIN_NORM_WIDTH
            || delta.shape() != self.shape()
            || scale.len() != self.cols
            || weight.len() != self.cols
        {
            return Err(Error::new("invalid add_norm_pack_fp16 shapes".into()));
        }

        let device = self.device();
        let hidden = Self::empty(device, self.rows, self.cols)?;
        let packed = device.scratch(self.len() * 2)?;
        let scales = Self::empty(device, self.rows, 1)?;
        device.run(
            "add_norm_pack_fp16",
            &[
                &self.buffer,
                &delta.buffer,
                &scale.buffer,
                &weight.buffer,
                &hidden.buffer,
                &packed,
                &scales.buffer,
            ],
            &[epsilon.to_bits()],
            self.rows,
            true,
        )?;
        Ok((
            hidden,
            PackedRows {
                buffer: packed,
                scales,
                rows: self.rows,
                cols: self.cols,
                precision: LinearPrecision::Fp16,
            },
        ))
    }

    /// These rows packed for a product at `precision`, INT8 or FP16 with one scale a row, as
    /// `packing` has them: as they are, SwiGLU of their halves, rotated, or SwiGLU of their
    /// halves rotated.
    pub(crate) fn pack(&self, packing: Packing, precision: LinearPrecision) -> Result<PackedRows> {
        let gated = matches!(packing, Packing::GatedPlain | Packing::GatedRotate);
        let rotated = matches!(packing, Packing::Rotate | Packing::GatedRotate);
        let cols = if gated { self.cols / 2 } else { self.cols };
        if precision == LinearPrecision::Fp32
            || (gated && !self.cols.is_multiple_of(2))
            || (rotated && !cols.is_multiple_of(256))
        {
            return Err(Error::new("rows that cannot be packed".into()));
        }
        let int8 = precision == LinearPrecision::Int8;
        let packed = self
            .device()
            .scratch(self.rows * cols * if int8 { 1 } else { 2 })?;
        let scales = Self::empty(self.device(), self.rows, 1)?;
        self.device().run(
            if rotated {
                "rotate_pack_linear_input"
            } else {
                "pack_linear_input"
            },
            &[&self.buffer, &packed, &scales.buffer],
            &[cols as u32, int8 as u32, gated as u32],
            self.rows,
            true,
        )?;
        Ok(PackedRows {
            buffer: packed,
            scales,
            rows: self.rows,
            cols,
            precision,
        })
    }

    /// `norm` without centering followed by `modulate`, in one pass.
    pub(crate) fn norm_modulate(
        &self,
        weight: &Self,
        epsilon: f32,
        m: &Self,
        rows: &RowMap,
        shift: usize,
        scale: usize,
    ) -> Result<Self> {
        if weight.len() != self.cols
            || rows.len != self.rows
            || rows.maximum >= m.rows
            || !m.cols.is_multiple_of(self.cols)
            || shift >= m.cols / self.cols
            || scale >= m.cols / self.cols
        {
            return Err(Error::new("invalid modulation shapes".into()));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "normalize_modulate",
            &[
                &self.buffer,
                &weight.buffer,
                &m.buffer,
                &rows.buffer,
                &out.buffer,
            ],
            &[
                self.cols as u32,
                epsilon.to_bits(),
                m.cols as u32,
                shift as u32,
                scale as u32,
            ],
            self.rows,
            true,
        )?;
        Ok(out)
    }

    pub(crate) fn modulate(
        &self,
        m: &Self,
        rows: &RowMap,
        shift: usize,
        scale: usize,
    ) -> Result<Self> {
        self.modulation(m, rows, None, shift, scale)
    }

    pub(crate) fn add_gated(
        &self,
        delta: &Self,
        m: &Self,
        rows: &RowMap,
        gate: usize,
    ) -> Result<Self> {
        self.modulation(m, rows, Some(delta), gate, gate)
    }

    fn modulation(
        &self,
        m: &Self,
        rows: &RowMap,
        delta: Option<&Self>,
        a: usize,
        b: usize,
    ) -> Result<Self> {
        if rows.len != self.rows
            || rows.maximum >= m.rows
            || !m.cols.is_multiple_of(self.cols)
            || a >= m.cols / self.cols
            || b >= m.cols / self.cols
            || delta.is_some_and(|d| d.shape() != self.shape())
        {
            return Err(Error::new("invalid modulation shapes".into()));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "modulation",
            &[
                &self.buffer,
                &m.buffer,
                &rows.buffer,
                &delta.unwrap_or(self).buffer,
                &out.buffer,
            ],
            &[
                self.len() as u32,
                self.cols as u32,
                m.cols as u32,
                a as u32,
                b as u32,
                delta.is_some() as u32,
            ],
            self.len(),
            false,
        )?;
        Ok(out)
    }

    pub(crate) fn rotate(&self) -> Result<Self> {
        if !self.cols.is_multiple_of(256) {
            return Err(Error::new(
                "ConvRot requires a multiple of 256 features".into(),
            ));
        }

        let out = Self::empty(self.device(), self.rows, self.cols)?;
        self.device().run(
            "hadamard",
            &[&self.buffer, &out.buffer],
            &[0],
            self.len() / 256,
            true,
        )?;
        Ok(out)
    }
}
/// Outputs a side of one threadgroup of the INT8 product, `PRODUCT_TILE` in matmul.metal.
const INT8_PRODUCT_TILE: usize = 128;
/// The rows and weights one SIMD group of the INT8 product answers, `PRODUCT_GROUP_ROWS` and
/// `PRODUCT_GROUP_COLS`, and the depth its groups take together, `PRODUCT_DEPTH`. Whole depths
/// with at least one group's outputs can use unchecked loads in the inside and narrow kernels.
/// The short kernel handles fewer than one group's rows.
const INT8_GROUP: (usize, usize) = (64, 32);
const INT8_PRODUCT_DEPTH: usize = 256;
/// A short product uses all eight SIMD groups for columns.
const INT8_SHORT_COLUMNS: usize = 8 * INT8_GROUP.1;
/// The row tiles the threadgroups of the INT8 product go down before taking the next column tile.
/// Bands of 4 were the fastest for every product of a MiniMax H3 block.
const INT8_PRODUCT_BAND: u32 = 4;

/// How many row tiles the threadgroups of `packed_product`, which runs the FP16 products, go down
/// before taking the next column tile, which decides what the ones running together share in the
/// cache. Tuned at MiniMax H3's shapes while it also ran the INT8 ones: at a DiT block's rows,
/// bands of 16 suit the wide qkv projection and fc1 and bands of 2 the deep out projection and fc2,
/// where bands of 24 or 4 are slower than taking a row tile's columns in turn; a video VAE tile's
/// few rows take bands of 4.
fn product_band(rows: usize, outputs: usize, inputs: usize) -> u32 {
    if rows <= 4096 {
        4
    } else if outputs >= 2 * inputs {
        16
    } else {
        2
    }
}

#[derive(Clone, Copy)]
pub(crate) enum QkvLayout {
    Planar128(usize),
    Interleaved64(usize),
}

impl QkvLayout {
    fn shape(self) -> (usize, usize) {
        match self {
            Self::Planar128(heads) => (heads, 128),
            Self::Interleaved64(heads) => (heads, 64),
        }
    }
    pub(crate) fn fused_width(self, rows: usize, cols: usize) -> Option<usize> {
        let (heads, dim) = self.shape();
        let inner = heads.checked_mul(dim)?;
        let outputs = inner.checked_mul(3)?;
        // DiT already projects into three separate buffers. DWD's unfused product falls
        // back to FP32 when its single output exceeds signed indexing. Keep that rounding.
        let width = match self {
            Self::Planar128(_) => inner,
            Self::Interleaved64(_) => outputs,
        };
        (rows >= INT8_GROUP.0
            && inner.is_multiple_of(INT8_PRODUCT_TILE)
            && cols.is_multiple_of(INT8_PRODUCT_DEPTH)
            && depth_fits(cols, LinearPrecision::Int8)
            && matrix_fits(rows, cols)
            && matrix_fits(outputs, cols)
            && matrix_fits(rows, width))
        .then_some(inner)
    }
}

/// Rows rotated and packed for a ConvRot layer's product, INT8 or FP16 as its precision takes them,
/// with one scale a row, which `add_norm_pack` makes.
pub(crate) struct PackedRows {
    buffer: Buffer,
    scales: Array,
    rows: usize,
    cols: usize,
    precision: LinearPrecision,
}

impl PackedRows {
    // The picture decoder's width is fixed in pack_fp16.metal.
    pub(crate) const PLAIN_NORM_WIDTH: usize = 1024;

    // One group per row underfills the GPU on small ranks. Above seven blocks per SIMD group
    // the base 256-thread fallback would have to run the rotation twice.
    pub(crate) fn direct_rotation(rows: usize, cols: usize) -> bool {
        rows >= 64 && cols <= 7 * 8 * 256
    }

    pub(crate) fn from_down(
        device: &Device,
        input: &Buffer,
        dtype: DType,
        shape: [usize; 2],
    ) -> Result<Self> {
        let [rows, cols] = shape;
        let buffer = device.scratch(size(rows, cols)? / 4)?;
        let scales = Self::write_int8(device, input, dtype, shape, &buffer, 0)?;
        Ok(Self {
            buffer,
            scales,
            rows,
            cols,
            precision: LinearPrecision::Int8,
        })
    }

    pub(crate) fn write_int8(
        device: &Device,
        input: &Buffer,
        dtype: DType,
        [rows, cols]: [usize; 2],
        output: &Buffer,
        offset: usize,
    ) -> Result<Array> {
        let count = size(rows, cols)? / 4;
        if !cols.is_multiple_of(256)
            || !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
            || count.checked_mul(dtype.size_in_bytes()) != Some(input.0.bytes)
            || offset
                .checked_add(count)
                .is_none_or(|end| end > output.0.bytes || end > u32::MAX as usize)
        {
            return Err(Error::new("invalid rotated INT8 buffer range".into()));
        }

        let scales = Array::empty(device, rows, 1)?;
        if Self::direct_rotation(rows, cols) {
            device.run(
                "rotate_pack_int8",
                &[input, output, &scales.buffer],
                &[cols as u32, dtype_code(dtype)?, offset as u32],
                rows,
                true,
            )?;
        } else {
            let rotated = convert(device, input, rows, cols, dtype)?.rotate()?;
            let staging = (offset != 0).then(|| device.scratch(count)).transpose()?;
            device.run(
                "pack_linear_input",
                &[
                    &rotated.buffer,
                    staging.as_ref().unwrap_or(output),
                    &scales.buffer,
                ],
                &[cols as u32, 1, 0],
                rows,
                true,
            )?;
            if let Some(staging) = staging {
                output.copy_range(&staging, 0, offset, count)?;
            }
        }
        Ok(scales)
    }

    // Keep each remaining row in the same product lane and avoid switching
    // from the full INT8 product to its short variant.
    pub(crate) fn discardable(prefix: usize, rows: usize) -> usize {
        let limit = prefix.min(rows.saturating_sub(INT8_GROUP.0));
        limit / INT8_PRODUCT_TILE * INT8_PRODUCT_TILE
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        self.buffer.0.reserved + self.scales.buffer.0.reserved
    }

    /// Whether rows of `width` values at `precision` can be packed by `add_norm_pack`.
    pub(crate) fn fit(width: usize, precision: LinearPrecision) -> bool {
        precision != LinearPrecision::Fp32
            && width.is_multiple_of(256)
            && width <= ADD_NORM_PACK_WIDTH
    }

    /// The rows as INT8 weights of a product and one scale an output, which is what a LoRA's
    /// down projection packed at INT8 is to the rows of its layer.
    pub(crate) fn as_weight(&self) -> Result<(&Buffer, Array)> {
        if self.precision != LinearPrecision::Int8 {
            return Err(Error::new("only INT8 rows are a product's weights".into()));
        }
        Ok((&self.buffer, self.scales.reshape(1, self.rows)?))
    }

    /// The product of these rows with a ConvRot layer's INT8 `weight` of `outputs` rows.
    pub(crate) fn product(&self, weight: &Buffer, outputs: usize, finish: Finish) -> Result<Array> {
        if outputs.checked_mul(self.cols) != Some(weight.0.bytes) {
            return Err(Error::new("packed matrix shape mismatch".into()));
        }
        Array::product_of_packed(
            self.scales.device(),
            &self.buffer,
            &self.scales,
            weight,
            self.rows,
            self.cols,
            outputs,
            self.precision,
            finish,
        )
    }

    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    pub(crate) fn fused_qkv_width(&self, layout: QkvLayout) -> Option<usize> {
        if self.precision != LinearPrecision::Int8 || !self.scales.device().supports_tensor_ops() {
            return None;
        }
        layout.fused_width(self.rows, self.cols)
    }

    /// Fuses the INT8 projection, per-head RMSNorm, RoPE and FP16 conversion to avoid the
    /// full FP32 projection, which can span several GiB in one decoder block.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qkv_attention_inputs(
        &self,
        weight: &Buffer,
        layout: QkvLayout,
        (q_norm, k_norm): (&Array, &Array),
        epsilon: f32,
        angles: Option<&Array>,
        finish: Finish,
    ) -> Result<AttentionInputs> {
        let (heads, dim) = layout.shape();
        let inner = self
            .fused_qkv_width(layout)
            .ok_or_else(|| Error::new("invalid fused QKV geometry".into()))?;
        let outputs = inner * 3;
        let tiles = inner / INT8_PRODUCT_TILE;
        let pairs = angles.map_or(0, |a| a.cols);
        if outputs.checked_mul(self.cols) != Some(weight.0.bytes)
            || finish.addend.is_some()
            || finish.swiglu.is_some()
            || q_norm.len() != dim
            || k_norm.len() != dim
            || angles.is_some_and(|a| a.rows != self.rows || 2 * pairs > dim)
        {
            return Err(Error::new("invalid fused QKV attention shapes".into()));
        }
        finish.check(self.rows, outputs)?;
        let device = self.scales.device();
        let bytes = self.rows * inner * 2;
        let (query, key, value) = (
            device.scratch(bytes)?,
            device.scratch(bytes)?,
            device.scratch(bytes)?,
        );
        let unused = &self.scales.buffer;
        let (mid, up, rank) = match &finish.lora {
            Some(lora) => (&lora.mid.buffer, lora.up, lora.mid.cols),
            None => (unused, unused, 0),
        };
        device.run(
            match layout {
                QkvLayout::Planar128(_) => "mpp_int8_qkv_inside",
                QkvLayout::Interleaved64(_) => "mpp_int8_qkv_per_head_64",
            },
            &[
                &self.buffer,
                weight,
                &self.scales.buffer,
                finish.scales.map_or(unused, |s| &s.buffer),
                finish.bias.map_or(unused, |b| &b.buffer),
                mid,
                up,
                &q_norm.buffer,
                &k_norm.buffer,
                &angles.unwrap_or(q_norm).buffer,
                &query,
                &key,
                &value,
            ],
            &[
                self.rows as u32,
                tiles as u32,
                self.cols as u32,
                finish.flags(),
                rank as u32,
                INT8_PRODUCT_BAND,
                pairs as u32,
                epsilon.to_bits(),
            ],
            self.rows.div_ceil(INT8_PRODUCT_TILE) * (3 * tiles),
            true,
        )?;
        Ok(AttentionInputs {
            query,
            key,
            value,
            rows: self.rows,
            heads,
            dim,
            half: true,
            quantized: None,
        })
    }

    /// The product of these FP16 rows with FP16 `weight` of `outputs` rows, plus `bias`, on the
    /// matrix units: `mpp_fp16` for a model whose weights are FP16 rather than INT8.
    pub(crate) fn product_half(
        &self,
        weight: &Buffer,
        outputs: usize,
        bias: Option<&Array>,
    ) -> Result<Array> {
        if !self.half_product_fits(weight, outputs, bias) {
            return Err(Error::new("FP16 product shape mismatch".into()));
        }
        let device = self.scales.device();
        let out = Array::empty(device, self.rows, outputs)?;
        // An absent vector binds the row scales in its place, which the flags then never read.
        let unused = &self.scales.buffer;
        device.run(
            "mpp_fp16_weights_plain",
            &[
                &self.buffer,
                weight,
                &out.buffer,
                unused,
                unused,
                bias.map_or(unused, |bias| &bias.buffer),
                unused,
                unused,
            ],
            &[
                self.rows as u32,
                outputs as u32,
                self.cols as u32,
                Finish {
                    bias,
                    ..Default::default()
                }
                .flags(),
                0,
                product_band(self.rows, outputs, self.cols),
            ],
            self.rows.div_ceil(PRODUCT_TILE.0) * outputs.div_ceil(PRODUCT_TILE.1),
            true,
        )?;
        Ok(out)
    }

    fn half_product_fits(&self, weight: &Buffer, outputs: usize, bias: Option<&Array>) -> bool {
        self.precision == LinearPrecision::Fp16
            && outputs.checked_mul(self.cols * 2) == Some(weight.0.bytes)
            && bias.is_none_or(|bias| bias.shape() == [1, outputs])
            && product_fits(self.rows, outputs, self.cols, self.precision)
    }

    /// Fuses the picture VAE's QKV projection, per-head RMSNorm, RoPE and FP16 conversion on plain
    /// FP16 rows packed by `add_norm_pack_fp16`.
    pub(crate) fn picture_qkv(
        &self,
        weight: &Buffer,
        outputs: usize,
        bias: Option<&Array>,
        angles: &Array,
        tiles: usize,
        epsilon: f32,
    ) -> Result<Option<AttentionInputs>> {
        let device = self.scales.device();
        if !self.half_product_fits(weight, outputs, bias)
            || self.cols != Self::PLAIN_NORM_WIDTH
            || outputs != 3 * self.cols
            || tiles == 0
            || !self.rows.is_multiple_of(tiles)
        {
            return Ok(None);
        }
        let tokens = self.rows / tiles;
        if angles.shape() != [tokens, 16] || !device.supports_picture_qkv() {
            return Ok(None);
        }
        let bytes = self.rows * self.cols * 2;
        let (query, key, value) = (
            device.scratch(bytes)?,
            device.scratch(bytes)?,
            device.scratch(bytes)?,
        );
        let unused = &self.scales.buffer;
        device.run(
            "mpp_picture_qkv",
            &[
                &self.buffer,
                weight,
                &self.scales.buffer,
                bias.map_or(unused, |bias| &bias.buffer),
                &angles.buffer,
                &query,
                &key,
                &value,
            ],
            &[
                self.rows as u32,
                outputs as u32,
                self.cols as u32,
                Finish {
                    bias,
                    ..Default::default()
                }
                .flags(),
                tiles as u32,
                product_band(self.rows, outputs, self.cols),
                epsilon.to_bits(),
            ],
            self.rows.div_ceil(PRODUCT_TILE.0) * outputs.div_ceil(PRODUCT_TILE.1),
            true,
        )?;
        Ok(Some(AttentionInputs {
            query,
            key,
            value,
            rows: tokens,
            heads: tiles * 16,
            dim: 64,
            half: true,
            quantized: None,
        }))
    }
}

/// The widest rows `add_norm_pack` keeps in registers: three 256-value blocks for each of eight SIMD
/// groups, `PACK_BLOCKS` in ops.metal.
const ADD_NORM_PACK_WIDTH: usize = 3 * 8 * 256;

/// What a packed product does to its rows as it packs them.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Packing {
    Plain,
    /// SwiGLU of the rows' two halves, without rotation.
    GatedPlain,
    /// ConvRot's Hadamard rotation.
    Rotate,
    /// SwiGLU of the rows' two halves, then the rotation.
    GatedRotate,
}

/// Whether attention at `precision` over heads of `dim` runs on the matrix units, which read FP16
/// inputs.
pub(crate) fn attends_in_half(device: &Device, precision: AttentionPrecision, dim: usize) -> bool {
    precision.on_matrix_units() && [64, 128].contains(&dim) && device.supports_tensor_ops()
}

/// FP32 attention over independent windows in packed query, key and value buffers.
fn float_attention(
    device: &Device,
    [q, k, v]: [&Buffer; 3],
    [queries, keys, windows]: [usize; 3],
    heads: usize,
    kv_heads: usize,
    dim: usize,
    causal: bool,
) -> Result<Array> {
    let out = Array::empty(device, queries * windows, heads * dim)?;
    // Sharing K/V across four queries leaves too few independent SIMD groups on small grids.
    let (kernel, tile) =
        if dim == 128 && !causal && queries >= 64 && queries * heads * windows >= 2048 {
            ("attention_unmasked_128".to_owned(), 32)
        } else {
            (format!("attention_{}", dim.next_power_of_two().max(32)), 8)
        };
    device.run(
        &kernel,
        &[q, k, v, &out.buffer],
        &[
            keys as u32,
            heads as u32,
            kv_heads as u32,
            dim as u32,
            causal as u32,
            queries as u32,
        ],
        queries.div_ceil(tile) * heads * windows,
        true,
    )?;
    Ok(out)
}

/// `flash_attention` over independent windows in packed FP16 query, key and value buffers.
pub(crate) fn half_attention(
    device: &Device,
    [q, k, v]: [&Buffer; 3],
    [queries, keys, windows]: [usize; 3],
    heads: usize,
    kv_heads: usize,
    dim: usize,
    causal: bool,
) -> Result<Array> {
    if queries == 0 || keys == 0 || windows == 0 || (causal && queries > keys) {
        return Err(Error::new("invalid attention window dimensions".into()));
    }
    let out = Array::empty(device, queries * windows, heads * dim)?;
    let kernel = if !causal && (dim == 128 || dim == 64) {
        format!("mpp_attention_unmasked_{dim}")
    } else {
        format!("mpp_attention_{dim}")
    };
    device.run(
        &kernel,
        &[q, k, v, &out.buffer],
        &[
            keys as u32,
            heads as u32,
            kv_heads as u32,
            dim as u32,
            causal as u32,
            queries as u32,
        ],
        queries.div_ceil(TENSOR_ATTENTION_QUERIES) * heads * windows,
        true,
    )?;
    Ok(out)
}

/// A block's queries and keys in INT8, `[tokens, heads × dim]`, with one FP32 scale a token and
/// head, the queries' first.
pub(crate) struct QuantizedQueryKeys {
    pub(crate) query: Buffer,
    pub(crate) key: Buffer,
    pub(crate) scales: Buffer,
}

/// A block's query, key and value, `[tokens, heads × dim]` each, in FP16 for the attention on the
/// matrix units or in FP32 for the FP32 attention. The scores take INT8 queries and keys when
/// they are quantized.
pub struct AttentionInputs {
    pub(crate) query: Buffer,
    pub(crate) key: Buffer,
    pub(crate) value: Buffer,
    pub(crate) rows: usize,
    pub(crate) heads: usize,
    pub(crate) dim: usize,
    pub(crate) half: bool,
    pub(crate) quantized: Option<QuantizedQueryKeys>,
}

impl AttentionInputs {
    /// The inputs of FP32 arrays, converted to FP16 with `half`.
    pub fn from_arrays(
        query: &Array,
        key: &Array,
        value: &Array,
        heads: usize,
        half: bool,
    ) -> Result<Self> {
        if heads == 0
            || !query.cols.is_multiple_of(heads)
            || key.shape() != query.shape()
            || value.shape() != query.shape()
        {
            return Err(Error::new("invalid attention input shapes".into()));
        }
        let buffer = |x: &Array| {
            if half {
                x.to_half()
            } else {
                Ok(x.buffer.clone())
            }
        };
        Ok(Self {
            query: buffer(query)?,
            key: buffer(key)?,
            value: buffer(value)?,
            rows: query.rows,
            heads,
            dim: query.cols / heads,
            half,
            quantized: None,
        })
    }

    pub fn width(&self) -> usize {
        self.heads * self.dim
    }

    /// Dense attention of every row over every row.
    pub(crate) fn attend(&self) -> Result<Array> {
        self.attend_separately(1)
    }

    pub(crate) fn attend_separately(&self, windows: usize) -> Result<Array> {
        if windows == 0 || !self.rows.is_multiple_of(windows) || self.dim > 256 {
            return Err(Error::new("invalid dense attention windows".into()));
        }
        let rows = self.rows / windows;
        let device = &self.query.0.device;
        if let Some(quantized) = &self.quantized {
            if self.dim != 128 {
                return Err(Error::new("INT8 scores take heads of 128".into()));
            }
            let out = Array::empty(device, self.rows, self.width())?;
            device.run(
                "mpp_attention_int8_128",
                &[
                    &self.query,
                    &self.key,
                    &self.value,
                    &out.buffer,
                    &quantized.query,
                    &quantized.key,
                    &quantized.scales,
                ],
                &[
                    rows as u32,
                    self.heads as u32,
                    self.heads as u32,
                    self.dim as u32,
                    0,
                    rows as u32,
                    self.rows as u32,
                ],
                rows.div_ceil(TENSOR_ATTENTION_QUERIES) * self.heads * windows,
                true,
            )?;
            return Ok(out);
        }
        let attend = if self.half {
            half_attention
        } else {
            float_attention
        };
        attend(
            device,
            [&self.query, &self.key, &self.value],
            [rows, rows, windows],
            self.heads,
            self.heads,
            self.dim,
            false,
        )
    }

    /// Packs equal-sized rectangular windows and scatters their results back to the query rows.
    pub(crate) fn attend_windows(
        &self,
        (queries, query): (usize, &RowMap),
        (keys, key): (usize, &RowMap),
        output: &Array,
    ) -> Result<()> {
        let width = self.width();
        let stride = width * if self.half { 2 } else { 4 };
        if queries == 0
            || keys == 0
            || !query.len.is_multiple_of(queries)
            || !key.len.is_multiple_of(keys)
            || query.len / queries != key.len / keys
            || query.maximum >= self.rows
            || key.maximum >= self.rows
            || !stride.is_multiple_of(16)
            || output.shape() != [self.rows, width]
            || self.quantized.is_some()
        {
            return Err(Error::new("invalid attention windows".into()));
        }
        let device = output.device();
        let gather = |input, indices: &RowMap| -> Result<Buffer> {
            size(indices.len, width)?;
            let packed = device.scratch(indices.len * stride)?;
            let vectors = stride / 16;
            device.run(
                "gather_indexed_rows",
                &[input, &indices.buffer, &packed],
                &[indices.len as u32, vectors as u32],
                indices.len * vectors,
                false,
            )?;
            Ok(packed)
        };
        let q = gather(&self.query, query)?;
        let k = gather(&self.key, key)?;
        let v = gather(&self.value, key)?;
        let attend = if self.half {
            half_attention
        } else {
            float_attention
        };
        let attended = attend(
            device,
            [&q, &k, &v],
            [queries, keys, query.len / queries],
            self.heads,
            self.heads,
            self.dim,
            false,
        )?;
        let vectors = width / 4;
        device.run(
            "scatter_indexed_rows",
            &[&attended.buffer, &query.buffer, &output.buffer],
            &[query.len as u32, vectors as u32],
            query.len * vectors,
            false,
        )
    }
}

pub(crate) fn dtype_code(dtype: DType) -> Result<u32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::I8 => Ok(3),
        _ => Err(Error::new(format!(
            "unsupported Metal tensor dtype {dtype}"
        ))),
    }
}
pub(crate) fn convert(
    device: &Device,
    buffer: &Buffer,
    rows: usize,
    cols: usize,
    dtype: DType,
) -> Result<Array> {
    let count = size(rows, cols)? / 4;
    if count.checked_mul(dtype.size_in_bytes()) != Some(buffer.0.bytes) {
        return Err(Error::new(
            "weight shape does not match its allocation".into(),
        ));
    }

    if dtype == DType::F32 {
        return Ok(Array {
            buffer: buffer.clone(),
            rows,
            cols,
        });
    }

    let out = Array::empty(device, rows, cols)?;
    device.run(
        "convert_float",
        &[buffer, &out.buffer],
        &[out.len() as u32, dtype_code(dtype)?, 0],
        out.len(),
        false,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mmh3_core::numeric::{f32_to_bf16, f32_to_f16};

    /// `Packing::GatedPlain` matches `swiglu()` followed by `Packing::Plain` bit-for-bit across
    /// non-multiple-of-256 widths and both sides of the `PLAIN_KEEP` (4096) threshold.
    #[test]
    fn gated_plain_pack_matches_swiglu_then_pack() {
        let device = Device::new().unwrap();
        for cols in [300usize, 4096, 4097] {
            let rows = 5;
            let values: Vec<f32> = (0..rows * 2 * cols)
                .map(|i| ((i * 29 + 3) % 197) as f32 / 98.0 - 1.0)
                .collect();
            let x = Array::from_f32(&device, rows, 2 * cols, &values).unwrap();
            let gated = x.swiglu().unwrap();
            for precision in [LinearPrecision::Fp16, LinearPrecision::Int8] {
                let expected = gated.pack(Packing::Plain, precision).unwrap();
                let actual = x.pack(Packing::GatedPlain, precision).unwrap();
                assert_eq!(
                    actual.buffer.to_bytes().unwrap(),
                    expected.buffer.to_bytes().unwrap(),
                    "packed bytes mismatch (cols={cols})"
                );
                assert_eq!(
                    actual.scales.buffer.to_bytes().unwrap(),
                    expected.scales.buffer.to_bytes().unwrap(),
                    "scales mismatch (cols={cols})"
                );
            }
        }
    }

    #[test]
    fn output_rows_keep_their_product_lanes_and_kernel() {
        assert_eq!(PackedRows::discardable(127, 640), 0);
        assert_eq!(PackedRows::discardable(128, 192), 128);
        assert_eq!(PackedRows::discardable(128, 191), 0);
        assert_eq!(PackedRows::discardable(513, 514), 384);
        assert_eq!(PackedRows::discardable(0, 2), 0);
    }

    #[test]
    fn fused_qkv_requires_whole_tiles_and_preserves_the_unfused_precision() {
        for bad in [0, 1, 3, usize::MAX] {
            assert_eq!(QkvLayout::Interleaved64(bad).fused_width(64, 256), None);
        }
        let layout = QkvLayout::Interleaved64(32);
        assert_eq!(layout.fused_width(63, 2048), None);
        assert_eq!(layout.fused_width(64, 2048), Some(2048));
        let rows = i32::MAX as usize / (3 * 2048);
        assert_eq!(layout.fused_width(rows, 2048), Some(2048));
        assert_eq!(layout.fused_width(rows + 1, 2048), None);
        assert_eq!(
            QkvLayout::Planar128(16).fused_width(rows + 1, 2048),
            Some(2048)
        );
    }

    #[test]
    fn picture_qkv_matches_unfused_product_and_attention_inputs() {
        let device = Device::new().unwrap();
        if !device.supports_picture_qkv() {
            return;
        }
        const WIDTH: usize = PackedRows::PLAIN_NORM_WIDTH;
        const OUTPUTS: usize = WIDTH * 3;
        const EPSILON: f32 = 1e-5;
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * seed + 7) % 89) as f32 / 44.0 - 1.0)
                .collect()
        };
        let array = |rows, cols, seed| {
            Array::from_f32(&device, rows, cols, &fill(rows * cols, seed)).unwrap()
        };
        let weight = array(OUTPUTS, WIDTH, 19).to_half().unwrap();
        let bias = array(1, OUTPUTS, 29);
        let ones = Array::from_f32(&device, 1, 64, &[1.0; 64]).unwrap();
        for (rows, tiles, bias) in [
            (65, 1, None),
            (128, 1, Some(&bias)),
            (6, 3, None),
            (129, 3, Some(&bias)),
            (513, 3, None),
            (4097, 17, Some(&bias)),
        ] {
            let tokens = rows / tiles;
            let angles = array(tokens, 16, 13);
            let mut values = fill(rows * WIDTH, 23);
            for (row, slice) in values.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                let scale = (row % 11) as f32 * 0.37;
                for element in slice {
                    *element *= scale;
                }
            }
            let packed = Array::from_f32(&device, rows, WIDTH, &values)
                .unwrap()
                .pack(Packing::Plain, LinearPrecision::Fp16)
                .unwrap();
            let expected = packed
                .product_half(&weight, OUTPUTS, bias)
                .unwrap()
                .reshape(tokens, tiles * OUTPUTS)
                .unwrap()
                .attention_inputs(
                    tiles * 16,
                    (&ones, &ones),
                    EPSILON,
                    Some(&angles),
                    true,
                    true,
                    false,
                )
                .unwrap();
            let got = packed
                .picture_qkv(&weight, OUTPUTS, bias, &angles, tiles, EPSILON)
                .unwrap()
                .expect("picture QKV should handle supported geometry");
            assert_eq!((got.rows, got.heads, got.dim), (tokens, tiles * 16, 64));
            assert!(got.half && got.quantized.is_none());
            for (name, got, expected) in [
                ("query", got.query, expected.query),
                ("key", got.key, expected.key),
                ("value", got.value, expected.value),
            ] {
                assert!(
                    got.to_bytes().unwrap() == expected.to_bytes().unwrap(),
                    "{name} mismatch (rows={rows}, tiles={tiles})"
                );
            }
        }
        let x = array(6, WIDTH, 31);
        let packed = x.pack(Packing::Plain, LinearPrecision::Fp16).unwrap();
        let int8 = x.pack(Packing::Rotate, LinearPrecision::Int8).unwrap();
        for (input, angles, tiles) in [
            (&packed, array(2, 8, 7), 3),
            (&packed, array(6, 16, 7), 3),
            (&packed, array(1, 16, 7), 4),
            (&packed, array(2, 16, 7), 0),
            (&int8, array(2, 16, 7), 3),
        ] {
            assert!(
                input
                    .picture_qkv(&weight, OUTPUTS, None, &angles, tiles, EPSILON)
                    .unwrap()
                    .is_none()
            );
        }
    }

    /// Check the overlapping last tile, the second band and aligned and unaligned LoRA ranks.
    #[test]
    fn fused_qkv_matches_unfused_projection_and_attention_inputs() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        for layout in [QkvLayout::Planar128(3), QkvLayout::Interleaved64(6)] {
            check_fused_qkv(&device, layout);
        }
    }

    fn check_fused_qkv(device: &Device, layout: QkvLayout) {
        let (heads, dim) = layout.shape();
        let per_head = matches!(layout, QkvLayout::Interleaved64(_));
        let cols = 512;
        let inner = heads * dim;
        let outputs = 3 * inner;
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * seed + 7) % 89) as f32 / 44.0 - 1.0)
                .collect()
        };
        let weight_bytes: Vec<u8> = (0..outputs * cols)
            .map(|i| (((i * 19 + 5) % 251) as i32 - 125) as i8 as u8)
            .collect();
        let weight = device
            .alloc(weight_bytes.len(), Some(&weight_bytes))
            .unwrap();
        let out_scales = Array::from_f32(device, 1, outputs, &fill(outputs, 11)).unwrap();
        let bias = Array::from_f32(device, 1, outputs, &fill(outputs, 29)).unwrap();
        let q_norm = Array::from_f32(device, 1, dim, &fill(dim, 17)).unwrap();
        let k_norm = Array::from_f32(device, 1, dim, &fill(dim, 13)).unwrap();
        let read_bytes = |buf: &Buffer| -> Vec<u8> { buf.to_bytes().unwrap() };

        for (rows, pairs, use_bias, lora_rank) in [
            (64usize, 0usize, false, 0usize),
            (65, dim * 3 / 8, false, 0),
            (95, 1, true, 0),
            (96, dim / 4, false, 0),
            (97, dim / 4 + 1, true, 0),
            (100, dim / 2, true, 0),
            (127, dim / 2 - 1, false, 17),
            (128, dim * 3 / 8 - 1, true, 17),
            (129, dim * 3 / 8, true, 17),
            (192, dim * 3 / 8 + 1, false, 0),
            (193, dim * 3 / 8, true, 0),
            (513, dim * 3 / 8, false, 17),
            (150, dim * 3 / 8, false, 0),
            (150, dim * 3 / 8, true, 16),
            (150, dim * 3 / 8, false, 12),
            (1100, dim * 3 / 8, true, 0),
        ] {
            let x = Array::from_f32(device, rows, cols, &fill(rows * cols, 23)).unwrap();
            let packed = x.pack(Packing::Rotate, LinearPrecision::Int8).unwrap();
            let angles = (pairs > 0)
                .then(|| Array::from_f32(device, rows, pairs, &fill(rows * pairs, 7)).unwrap());
            let (mid_a, mid_b, up_buf) = if lora_rank > 0 {
                let mid_vals = fill(rows * lora_rank, 37);
                let up_vals: Vec<u8> = fill(outputs * lora_rank, 41)
                    .into_iter()
                    .flat_map(|v| f32_to_f16(v).to_le_bytes())
                    .collect();
                (
                    Some(Array::from_f32(device, rows, lora_rank, &mid_vals).unwrap()),
                    Some(Array::from_f32(device, rows, lora_rank, &mid_vals).unwrap()),
                    Some(device.alloc(up_vals.len(), Some(&up_vals)).unwrap()),
                )
            } else {
                (None, None, None)
            };
            let qkv = packed
                .product(
                    &weight,
                    outputs,
                    Finish {
                        scales: Some(&out_scales),
                        bias: use_bias.then_some(&bias),
                        addend: None,
                        lora: mid_a.map(|mid| Lora {
                            mid,
                            up: up_buf.as_ref().unwrap(),
                        }),
                        swiglu: None,
                    },
                )
                .unwrap();
            let expected = qkv
                .attention_inputs(
                    heads,
                    (&q_norm, &k_norm),
                    1e-5,
                    angles.as_ref(),
                    true,
                    per_head,
                    false,
                )
                .unwrap();
            let got = packed
                .qkv_attention_inputs(
                    &weight,
                    layout,
                    (&q_norm, &k_norm),
                    1e-5,
                    angles.as_ref(),
                    Finish {
                        scales: Some(&out_scales),
                        bias: use_bias.then_some(&bias),
                        addend: None,
                        lora: mid_b.map(|mid| Lora {
                            mid,
                            up: up_buf.as_ref().unwrap(),
                        }),
                        swiglu: None,
                    },
                )
                .unwrap();
            assert_eq!((got.rows, got.heads, got.dim), (rows, heads, dim));
            assert_eq!(
                read_bytes(&got.query),
                read_bytes(&expected.query),
                "query mismatch (dim={dim}, rows={rows}, pairs={pairs}, bias={use_bias}, rank={lora_rank})"
            );
            assert_eq!(
                read_bytes(&got.key),
                read_bytes(&expected.key),
                "key mismatch (dim={dim}, rows={rows}, pairs={pairs}, bias={use_bias}, rank={lora_rank})"
            );
            assert_eq!(
                read_bytes(&got.value),
                read_bytes(&expected.value),
                "value mismatch (dim={dim}, rows={rows}, pairs={pairs}, bias={use_bias}, rank={lora_rank})"
            );
        }
    }

    /// The fused pass gives what slicing the projection, normalizing, rotating and attending give
    /// one step at a time, in both precisions and with and without angles.
    #[test]
    fn attention_inputs_match_the_steps_they_fuse() {
        let device = Device::new().unwrap();
        let (rows, heads, dim, pairs) = (150, 3, 128, 48);
        let inner = heads * dim;
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * seed + 7) % 89) as f32 / 44.0 - 1.0)
                .collect()
        };
        let qkv = Array::from_f32(&device, rows, 3 * inner, &fill(rows * 3 * inner, 31)).unwrap();
        let q_norm = Array::from_f32(&device, 1, dim, &fill(dim, 17)).unwrap();
        let k_norm = Array::from_f32(&device, 1, dim, &fill(dim, 13)).unwrap();
        let angles = Array::from_f32(&device, rows, pairs, &fill(rows * pairs, 7)).unwrap();
        for angles in [None, Some(&angles)] {
            let step = |offset: usize, weight: &Array| {
                let x = qkv
                    .slice(0, rows, offset, inner)
                    .unwrap()
                    .reshape(rows * heads, dim)
                    .unwrap()
                    .norm(weight, 1e-5, false)
                    .unwrap()
                    .reshape(rows, inner)
                    .unwrap();
                angles.map_or(x.clone(), |angles| x.rope(heads, angles).unwrap())
            };
            let (q, k) = (step(0, &q_norm), step(inner, &k_norm));
            let v = qkv.slice(0, rows, 2 * inner, inner).unwrap();
            let per_head: Vec<f32> = {
                let values = qkv.to_f32().unwrap();
                (0..rows * 3 * inner)
                    .map(|i| {
                        let (row, rest) = (i / (3 * inner), i % (3 * inner));
                        let (head, tensor, d) = (rest / (3 * dim), rest / dim % 3, rest % dim);
                        values[row * 3 * inner + tensor * inner + head * dim + d]
                    })
                    .collect()
            };
            let per_head = Array::from_f32(&device, rows, 3 * inner, &per_head).unwrap();
            for half in [false, true]
                .into_iter()
                .take(1 + device.supports_tensor_ops() as usize)
            {
                let precision = if half {
                    AttentionPrecision::Fp16
                } else {
                    AttentionPrecision::Fp32
                };
                let expected = q
                    .attention_at(&k, &v, heads, heads, false, precision)
                    .unwrap()
                    .to_f32()
                    .unwrap();
                for (layout, input) in [(false, &qkv), (true, &per_head)] {
                    let got = input
                        .attention_inputs(
                            heads,
                            (&q_norm, &k_norm),
                            1e-5,
                            angles,
                            half,
                            layout,
                            false,
                        )
                        .unwrap()
                        .attend()
                        .unwrap()
                        .to_f32()
                        .unwrap();
                    let worst = got
                        .iter()
                        .zip(&expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    assert!(
                        worst < 1e-4,
                        "FP16 {half}, angles {}, per head {layout}: {worst}",
                        angles.is_some()
                    );
                }
                // INT8 scores round the queries and keys to 127 steps of each token's and head's
                // largest value, which moves the output further, but not far.
                if half {
                    let got = qkv
                        .attention_inputs(
                            heads,
                            (&q_norm, &k_norm),
                            1e-5,
                            angles,
                            true,
                            false,
                            true,
                        )
                        .unwrap()
                        .attend()
                        .unwrap()
                        .to_f32()
                        .unwrap();
                    let worst = got
                        .iter()
                        .zip(&expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    assert!(worst < 2e-2, "INT8, angles {}: {worst}", angles.is_some());
                }
            }
        }
    }

    #[test]
    fn packed_windows_use_their_own_quantised_keys_and_scales() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let (rows, heads, dim, windows) = (65, 2, 128, 3);
        let cols = heads * dim * 3;
        let data: Vec<_> = (0..rows * windows * cols)
            .map(|i| ((i * 37 + i / 103) % 253) as f32 * 0.0125 - 1.5)
            .collect();
        let norm = Array::from_f32(&device, 1, dim, &vec![1.0; dim]).unwrap();
        let attend = |data: &[f32], windows| {
            Array::from_f32(&device, data.len() / cols, cols, data)
                .unwrap()
                .attention_inputs(heads, (&norm, &norm), 1e-5, None, true, false, true)
                .unwrap()
                .attend_separately(windows)
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let joint = attend(&data, windows);
        for (window, output) in data
            .chunks_exact(rows * cols)
            .zip(joint.chunks_exact(rows * heads * dim))
        {
            assert!(output == attend(window, 1));
        }
    }

    #[test]
    fn shared_float_keys_keep_every_output_bit_across_heads_and_tail_queries() {
        let device = Device::shared().unwrap();
        let (heads, kv_heads, keys, dim) = (32, 4, 17, 128);
        let input = |rows: usize, cols: usize, salt: usize| {
            let data = (0..rows * cols)
                .map(|i| ((i * 29 + salt) % 197) as f32 / 37.0 - 2.0)
                .collect::<Vec<_>>();
            Array::from_f32(&device, rows, cols, &data).unwrap()
        };
        let k = input(keys, kv_heads * dim, 3);
        let v = input(keys, kv_heads * dim, 7);
        for rows in [64usize, 65, 95] {
            let q = input(rows, heads * dim, 5);
            let reference = Array::empty(&device, rows, heads * dim).unwrap();
            device
                .run(
                    "attention_128",
                    &[&q.buffer, &k.buffer, &v.buffer, &reference.buffer],
                    &[
                        keys as u32,
                        heads as u32,
                        kv_heads as u32,
                        dim as u32,
                        0,
                        rows as u32,
                    ],
                    rows.div_ceil(8) * heads,
                    true,
                )
                .unwrap();
            let output = q.attention(&k, &v, heads, kv_heads, false).unwrap();
            assert!(output.buffer.to_bytes().unwrap() == reference.buffer.to_bytes().unwrap());
        }
    }

    #[test]
    fn rectangular_attention_windows_stay_independent() {
        let device = Device::shared().unwrap();
        let (rows, heads) = (130, 16);
        let query_order: Vec<_> = (0..rows).rev().collect();
        let key_order: Vec<_> = (0..67).chain(63..130).collect();
        let queries = RowMap::new(&device, &query_order).unwrap();
        let keys = RowMap::new(&device, &key_order).unwrap();
        for (dim, half) in [(64, false), (128, false), (64, true), (128, true)] {
            if half && !device.supports_tensor_ops() {
                continue;
            }
            let width = heads * dim;
            // One head averages its window. The other selects opposite ends in the two windows,
            // so reusing the first window's queries for the second would change the result.
            let mut q = vec![0.0; rows * width];
            for (index, row) in q.chunks_exact_mut(width).enumerate() {
                row[dim..].fill(if index < 65 { 2.0 } else { -2.0 });
            }
            let query = Array::from_f32(&device, rows, width, &q).unwrap();
            let values: Vec<_> = (0..rows)
                .flat_map(|row| std::iter::repeat_n(row as f32, width))
                .collect();
            let value = Array::from_f32(&device, rows, width, &values).unwrap();
            let inputs = AttentionInputs::from_arrays(&query, &value, &value, heads, half).unwrap();
            let output = Array::empty(&device, rows, width).unwrap();
            inputs
                .attend_windows((65, &queries), (67, &keys), &output)
                .unwrap();
            for (index, row) in output.to_f32().unwrap().chunks_exact(width).enumerate() {
                let (mean, end) = if index < 65 {
                    (96.0, 129.0)
                } else {
                    (33.0, 0.0)
                };
                assert!(row[..dim].iter().all(|x| (x - mean).abs() < 1e-4));
                assert!(row[dim..].iter().all(|x| (x - end).abs() < 1e-4));
            }
        }
    }

    #[test]
    fn tensor_attention_matches_reference() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        // Ragged tiles on both sides, grouped heads, and both masks. With a slope, scores climb
        // key by key far past the margin the kernel lets a row's maximum grow before rescaling.
        for (rows, keys, heads, kv_heads, causal, slope) in [
            (150, 200, 4, 2, false, 0.0),
            (150, 150, 4, 2, true, 0.0),
            (1, 70, 2, 2, false, 0.0),
            (31, 33, 2, 1, false, 0.0),
            (32, 64, 2, 1, false, 0.0),
            (33, 96, 4, 2, false, 0.0),
            (96, 65, 4, 1, false, 0.0),
            (97, 129, 4, 1, false, 0.0),
            (64, 64, 1, 1, true, 0.0),
            (130, 300, 2, 1, false, 0.1),
            (200, 200, 2, 2, true, 0.1),
        ] {
            // 72 and 40 go in padded, to 96 and 64.
            for dim in [40, 64, 72, 96, 128] {
                let fill = |n: usize, seed: usize| -> Vec<f32> {
                    (0..n)
                        .map(|i| ((i * seed + 7) % 89) as f32 / 44.0 - 1.0)
                        .collect()
                };
                let q = fill(rows * heads * dim, 31);
                let mut k = fill(keys * kv_heads * dim, 17);
                // Every query has a positive first feature, so a key's score grows with its own.
                let q: Vec<f32> = q
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| if i % dim == 0 { 1.0 } else { x })
                    .collect();
                for (i, x) in k.iter_mut().enumerate() {
                    if i % dim == 0 {
                        *x += slope * (i / (kv_heads * dim)) as f32 * (dim as f32).sqrt();
                    }
                }
                let v = fill(keys * kv_heads * dim, 53);
                let got = Array::from_f32(&device, rows, heads * dim, &q)
                    .unwrap()
                    .attention_at(
                        &Array::from_f32(&device, keys, kv_heads * dim, &k).unwrap(),
                        &Array::from_f32(&device, keys, kv_heads * dim, &v).unwrap(),
                        heads,
                        kv_heads,
                        causal,
                        AttentionPrecision::Fp16,
                    )
                    .unwrap()
                    .to_f32()
                    .unwrap();

                for row in 0..rows {
                    for head in 0..heads {
                        let kh = head / (heads / kv_heads);
                        let seen = if causal { row + 1 } else { keys };
                        let scores: Vec<f64> = (0..seen)
                            .map(|t| {
                                (0..dim)
                                    .map(|c| {
                                        q[(row * heads + head) * dim + c] as f64
                                            * k[(t * kv_heads + kh) * dim + c] as f64
                                    })
                                    .sum::<f64>()
                                    / (dim as f64).sqrt()
                            })
                            .collect();
                        let top = scores.iter().cloned().fold(f64::MIN, f64::max);
                        let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                        let total: f64 = weights.iter().sum();
                        for c in 0..dim {
                            let expected = (0..seen)
                                .map(|t| weights[t] * v[(t * kv_heads + kh) * dim + c] as f64)
                                .sum::<f64>()
                                / total;
                            let actual = got[(row * heads + head) * dim + c] as f64;
                            assert!(
                                (actual - expected).abs() < 1e-2,
                                "{rows}×{keys}×{dim} causal {causal} slope {slope}: row {row} head {head} col {c}: {actual} != {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "real-model-size product timing; run alone on an idle GPU in release mode"]
    fn profile_packed_products() {
        use std::time::Instant;
        let device = Device::new().unwrap();
        eprintln!(
            "{}; includes input packing, weight expansion and scale restoration",
            device.name()
        );
        for (rows, outputs, cols) in [(1510, 21504, 5376), (1510, 5376, 14336), (1510, 5376, 7168)]
        {
            let input: Vec<f32> = (0..rows * cols)
                .map(|i| (i % 101) as f32 / 100.0 - 0.5)
                .collect();
            let x = Array::from_f32(&device, rows, cols, &input).unwrap();
            let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i % 256) as u8).collect();
            let weights = device.alloc(bytes.len(), Some(&bytes)).unwrap();

            for precision in [
                LinearPrecision::Fp32,
                LinearPrecision::MpsFp16,
                LinearPrecision::Fp16,
                LinearPrecision::Int8,
            ] {
                if matches!(precision, LinearPrecision::Fp16 | LinearPrecision::Int8)
                    && !device.supports_tensor_ops()
                {
                    continue;
                }

                let mut times = Vec::new();
                for trial in 0..6 {
                    device.synchronize().unwrap();
                    let start = Instant::now();
                    let result = x
                        .linear_int8(&weights, outputs, precision, Finish::default())
                        .unwrap();
                    device.synchronize().unwrap();
                    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                    std::hint::black_box(result);

                    if trial > 0 {
                        times.push(elapsed);
                    }
                }

                times.sort_by(f64::total_cmp);
                eprintln!(
                    "{precision:?} [{rows},{outputs},{cols}]: median {:.3} ms",
                    times[2]
                );
            }
        }
    }

    /// ConvRot is orthogonal, so rotating both sides of a product leaves the product alone. That
    /// is what lets a rank hold rotated weights and feed them the rotated activations the exchange
    /// delivers. Rotating one side alone would still run and still produce numbers.
    #[test]
    fn rotating_both_sides_of_a_product_leaves_it_alone() {
        let device = Device::new().unwrap();
        let (rows, cols, outputs) = (4usize, 512usize, 8usize);
        let x = Array::from_f32(
            &device,
            rows,
            cols,
            &(0..rows * cols)
                .map(|i| ((i * 31) % 251) as f32 / 251.0 - 0.5)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let w = Array::from_f32(
            &device,
            outputs,
            cols,
            &(0..outputs * cols)
                .map(|i| ((i * 17) % 173) as f32 / 173.0 - 0.5)
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let plain = x.linear(&w).unwrap().to_f32().unwrap();
        let both = x
            .rotate()
            .unwrap()
            .linear(&w.rotate().unwrap())
            .unwrap()
            .to_f32()
            .unwrap();
        let largest = plain.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (index, (&found, &want)) in both.iter().zip(plain.iter()).enumerate() {
            assert!(
                (found - want).abs() <= largest * 1e-5,
                "value {index}: {found} against {want}"
            );
        }

        // Rotating one side alone is a different product, which is the failure this guards.
        let one = x.rotate().unwrap().linear(&w).unwrap().to_f32().unwrap();
        assert!(
            one.iter()
                .zip(plain.iter())
                .any(|(&found, &want)| (found - want).abs() > largest * 1e-3),
            "rotating one side changed nothing, so this test proves nothing"
        );
    }

    /// Taking SwiGLU as the rows are packed is the same arithmetic as the swiglu kernel first.
    #[test]
    fn gating_while_packing_matches_gating_first() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let (rows, cols, outputs) = (37usize, 1280usize, 96usize);
        let x = Array::from_f32(
            &device,
            rows,
            2 * cols,
            &(0..rows * 2 * cols)
                .map(|i| ((i * 31) % 251) as f32 / 25.0 - 5.0)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i * 37 % 251) as u8).collect();
        let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
        for precision in [LinearPrecision::Int8, LinearPrecision::Fp16] {
            let first = x
                .swiglu()
                .unwrap()
                .rotate_linear_int8(&weight, outputs, precision, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();
            let fused = x
                .swiglu_rotate_linear_int8(&weight, outputs, precision, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();
            assert_eq!(first, fused, "{precision:?}");
        }
    }

    #[test]
    fn a_fused_product_only_indexes_the_gated_output() {
        use mmh3_core::dwd::{DIM, FFN, Grid};

        let grid = Grid {
            time: 37,
            height: 48,
            width: 84,
        };
        assert_eq!(grid.output_frames(), 124);
        let full = Finish::default();
        assert_eq!(full.packed_width(grid.rows(), DIM, 2 * FFN), None);
        for mode in [SwiGlu::Interleaved, SwiGlu::Halves] {
            let gated = Finish {
                swiglu: Some(mode),
                ..Default::default()
            };
            assert_eq!(gated.packed_width(grid.rows(), DIM, 2 * FFN), Some(FFN));
            assert_eq!(gated.packed_width(1 << 18, DIM, 2 * FFN), None);
            assert_eq!(gated.packed_width(1, 1 << 17, 2 * FFN), None);
            assert_eq!(gated.packed_width(1 << 20, DIM, 32), None);
        }
    }

    #[test]
    fn swiglu_of_two_halves_matches_a_separate_pass_with_and_without_lora() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        for (rows, outputs, cols, rank) in [
            (1, 288, 256, 0),
            (37, 96, 256, 20),
            (47, 576, 256, 17),
            (63, 288, 512, 0),
            (129, 64, 256, 17),
            (151, 160, 512, 32),
            (128, 256, 768, 0),
        ] {
            let array = |m, n| {
                let values: Vec<_> = (0..m * n)
                    .map(|i| ((i * 43 + 5) % 97) as f32 / 53.0 - 0.9)
                    .collect();
                Array::from_f32(&device, m, n, &values).unwrap()
            };
            let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i * 37 % 251) as u8).collect();
            let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
            let input = array(rows, cols)
                .pack(Packing::Rotate, LinearPrecision::Int8)
                .unwrap();
            let scales = Array::from_f32(
                &device,
                1,
                outputs,
                &(0..outputs)
                    .map(|i| (i % 7 + 1) as f32 * 0.001)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let bias = array(1, outputs);
            let bytes: Vec<_> = (0..outputs * rank)
                .flat_map(|i| f32_to_f16((i % 23) as f32 * 0.009).to_le_bytes())
                .collect();
            let up = (rank != 0).then(|| device.alloc(bytes.len(), Some(&bytes)).unwrap());
            let product = |swiglu| {
                input
                    .product(
                        &weight,
                        outputs,
                        Finish {
                            scales: Some(&scales),
                            bias: Some(&bias),
                            lora: up.as_ref().map(|up| Lora {
                                mid: array(rows, rank),
                                up,
                            }),
                            swiglu,
                            ..Default::default()
                        },
                    )
                    .unwrap()
            };
            let expected = product(None).swiglu().unwrap().to_f32().unwrap();
            let actual = product(Some(SwiGlu::Halves)).to_f32().unwrap();
            assert_eq!(actual.len(), rows * outputs / 2);
            assert!(actual.iter().all(|x| x.is_finite()));
            assert_eq!(actual, expected, "{rows} rows, rank {rank}");
        }
    }

    /// The INT8 product of a SwiGLU layer whose rows alternate 16 gates and their 16 up rows
    /// writes, to the bit, SwiGLU of the product of the layer as it was, whether its rows fill
    /// whole groups or not; so does swiglu_interleaved after the product without it.
    #[test]
    fn a_product_of_interleaved_rows_takes_swiglu_itself() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let (cols, outputs) = (1280usize, 96usize);
        let order: Vec<usize> = (0..outputs)
            .map(|row| {
                let (pair, k) = (row / 32, row % 32);
                (if k < 16 { 0 } else { outputs / 2 }) + pair * 16 + k % 16
            })
            .collect();
        let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i * 37 % 251) as u8).collect();
        let interleaved: Vec<u8> = order
            .iter()
            .flat_map(|&row| bytes[row * cols..(row + 1) * cols].to_vec())
            .collect();
        let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
        let reordered = device.alloc(bytes.len(), None).unwrap();
        device
            .run(
                "interleave_swiglu_rows",
                &[&weight, &reordered],
                &[outputs as u32, cols as u32],
                bytes.len(),
                false,
            )
            .unwrap();
        assert_eq!(reordered.to_bytes().unwrap(), interleaved);

        let vector = |values: Vec<f32>| Array::from_f32(&device, 1, outputs, &values).unwrap();
        let scale: Vec<f32> = (0..outputs)
            .map(|i| 0.01 + (i % 7) as f32 * 0.003)
            .collect();
        let bias: Vec<f32> = (0..outputs).map(|i| (i % 5) as f32 * 0.2 - 0.4).collect();
        let (scales, biases) = (vector(scale.clone()), vector(bias.clone()));
        let (scales_in, biases_in) = (
            vector(order.iter().map(|&row| scale[row]).collect()),
            vector(order.iter().map(|&row| bias[row]).collect()),
        );
        for rows in [37usize, 200] {
            let x = Array::from_f32(
                &device,
                rows,
                cols,
                &(0..rows * cols)
                    .map(|i| ((i * 31) % 251) as f32 / 25.0 - 5.0)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let finish = |scales, bias, swiglu| Finish {
                scales: Some(scales),
                bias: Some(bias),
                swiglu,
                ..Finish::default()
            };
            let expected = x
                .rotate_linear_int8(
                    &weight,
                    outputs,
                    LinearPrecision::Int8,
                    finish(&scales, &biases, None),
                )
                .unwrap()
                .swiglu()
                .unwrap()
                .to_f32()
                .unwrap();
            let fused = x
                .pack(Packing::Rotate, LinearPrecision::Int8)
                .unwrap()
                .product(
                    &reordered,
                    outputs,
                    finish(&scales_in, &biases_in, Some(SwiGlu::Interleaved)),
                )
                .unwrap()
                .to_f32()
                .unwrap();
            assert_eq!(fused, expected, "{rows} rows");
            let separate = x
                .rotate_linear_int8(
                    &reordered,
                    outputs,
                    LinearPrecision::Int8,
                    finish(&scales_in, &biases_in, None),
                )
                .unwrap()
                .swiglu_interleaved()
                .unwrap()
                .to_f32()
                .unwrap();
            assert_eq!(separate, expected, "{rows} rows");
        }
    }

    #[test]
    fn add_norm_pack_fp16_matches_the_three_passes() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let width = PackedRows::PLAIN_NORM_WIDTH;
        let rows = 8usize;
        let epsilon = 1e-5f32;
        let column_scale: Vec<f32> = (0..width)
            .map(|c| ((c * 37 + 11) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let weight_values: Vec<f32> = (0..width)
            .map(|c| ((c * 29 + 5) % 199) as f32 / 99.0 - 1.0)
            .collect();
        let mut x_values = vec![0.0f32; rows * width];
        let mut delta_values = vec![0.0f32; rows * width];
        for c in 0..width {
            // The second row cancels exactly even with non-uniform column scales.
            x_values[width + c] = column_scale[c];
            delta_values[width + c] = -1.0;
            x_values[2 * width + c] = -(c as f32 * 0.125 + 0.5);
            delta_values[2 * width + c] = -((c % 7) as f32 * 0.25);
            // Row 3 spans a wide finite range, from 2^-60 to 2^60.
            let magnitude = 2.0f32.powi(((c % 41) as i32 - 20) * 3);
            x_values[3 * width + c] = if c % 2 == 0 { magnitude } else { -magnitude };
            delta_values[3 * width + c] = if c % 3 == 0 {
                0.0
            } else {
                -x_values[3 * width + c] * 0.5
            };
            for r in 4..rows {
                let i = r * width + c;
                x_values[i] = ((i * (11 + 2 * r) + 7) % 89) as f32 / 44.0 - 1.0;
                delta_values[i] = ((i * (17 + 2 * r) + 5) % 97) as f32 / 48.0 - 1.0;
            }
        }
        let x = Array::from_f32(&device, rows, width, &x_values).unwrap();
        let delta = Array::from_f32(&device, rows, width, &delta_values).unwrap();
        let scale = Array::from_f32(&device, 1, width, &column_scale).unwrap();
        let weight = Array::from_f32(&device, 1, width, &weight_values).unwrap();
        let expected_hidden = x.add_scaled(&delta, &scale).unwrap();
        let expected_packed = expected_hidden
            .norm(&weight, epsilon, false)
            .unwrap()
            .pack(Packing::Plain, LinearPrecision::Fp16)
            .unwrap();
        let (hidden, packed) = x
            .add_norm_pack_fp16(&delta, &scale, &weight, epsilon)
            .unwrap();
        assert_eq!(
            hidden.buffer.to_bytes().unwrap(),
            expected_hidden.buffer.to_bytes().unwrap()
        );
        assert_eq!(
            packed.scales.buffer.to_bytes().unwrap(),
            expected_packed.scales.buffer.to_bytes().unwrap()
        );
        assert_eq!(
            packed.buffer.to_bytes().unwrap(),
            expected_packed.buffer.to_bytes().unwrap()
        );

        let short = Array::zeros(&device, 1, width / 2).unwrap();
        let narrow = Array::zeros(&device, rows, width / 2).unwrap();
        assert!(
            narrow
                .add_norm_pack_fp16(&narrow, &short, &short, epsilon)
                .is_err()
        );
        assert!(
            x.add_norm_pack_fp16(&scale, &scale, &weight, epsilon)
                .is_err()
        );
        assert!(
            x.add_norm_pack_fp16(&narrow, &scale, &weight, epsilon)
                .is_err()
        );
        assert!(
            x.add_norm_pack_fp16(&delta, &short, &weight, epsilon)
                .is_err()
        );
        assert!(
            x.add_norm_pack_fp16(&delta, &scale, &short, epsilon)
                .is_err()
        );
    }

    /// Adding, normalizing and packing in one pass gives what add_gated, norm_modulate and the
    /// packing product give in three. The residual is the same to the bit; the norm sums in
    /// another order, so a packed value can land on the other side of a rounding edge.
    #[test]
    fn adding_normalizing_and_packing_match_the_three_passes() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let (rows, width, outputs, chunks) = (37usize, 1280usize, 96usize, 6usize);
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * seed + 7) % 89) as f32 / 44.0 - 1.0)
                .collect()
        };
        let x = Array::from_f32(&device, rows, width, &fill(rows * width, 31)).unwrap();
        let delta = Array::from_f32(&device, rows, width, &fill(rows * width, 23)).unwrap();
        let weight = Array::from_f32(&device, 1, width, &fill(width, 17)).unwrap();
        let m = Array::from_f32(&device, 3, chunks * width, &fill(3 * chunks * width, 13)).unwrap();
        let gates =
            Array::from_f32(&device, 3, chunks * width, &fill(3 * chunks * width, 11)).unwrap();
        let map = RowMap::new(&device, &(0..rows).map(|row| row % 3).collect::<Vec<_>>()).unwrap();
        let bytes: Vec<u8> = (0..outputs * width).map(|i| (i * 37 % 251) as u8).collect();
        let layer = device.alloc(bytes.len(), Some(&bytes)).unwrap();
        for precision in [LinearPrecision::Int8, LinearPrecision::Fp16] {
            let hidden = x.add_gated(&delta, &gates, &map, 5).unwrap();
            let normed = hidden.norm_modulate(&weight, 1e-5, &m, &map, 0, 1).unwrap();
            let expected = normed
                .rotate_linear_int8(&layer, outputs, precision, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();
            let (fused_hidden, fused_normed, packed) = x
                .add_norm_pack(
                    Some((&delta, &gates, 5)),
                    &weight,
                    1e-5,
                    (&m, &map, 0, 1),
                    precision,
                    true,
                )
                .unwrap();
            assert_eq!(
                fused_hidden.unwrap().to_f32().unwrap(),
                hidden.to_f32().unwrap()
            );
            let close = |a: &[f32], b: &[f32], tolerance: f32| {
                let largest = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let worst = a
                    .iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    worst <= largest * tolerance,
                    "{precision:?}: {worst} of {largest}"
                );
            };
            close(
                &fused_normed.unwrap().to_f32().unwrap(),
                &normed.to_f32().unwrap(),
                1e-5,
            );
            let got = packed
                .product(&layer, outputs, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();
            close(&got, &expected, 1e-2);
        }
    }

    /// Normalizing and modulating in one pass is the same arithmetic as the two passes.
    #[test]
    fn normalizing_while_modulating_matches_the_two_passes() {
        let device = Device::new().unwrap();
        let (rows, width, chunks) = (9usize, 640usize, 6usize);
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * seed + 7) % 89) as f32 / 44.0 - 1.0)
                .collect()
        };
        let x = Array::from_f32(&device, rows, width, &fill(rows * width, 31)).unwrap();
        let weight = Array::from_f32(&device, 1, width, &fill(width, 17)).unwrap();
        let m = Array::from_f32(&device, 3, chunks * width, &fill(3 * chunks * width, 13)).unwrap();
        let map = RowMap::new(&device, &(0..rows).map(|row| row % 3).collect::<Vec<_>>()).unwrap();
        let two = x
            .norm(&weight, 1e-5, false)
            .unwrap()
            .modulate(&m, &map, 3, 4)
            .unwrap()
            .to_f32()
            .unwrap();
        let one = x
            .norm_modulate(&weight, 1e-5, &m, &map, 3, 4)
            .unwrap()
            .to_f32()
            .unwrap();
        assert_eq!(one, two);
    }

    /// Rotating as the rows are packed is the same arithmetic as rotating first: the Hadamard
    /// stages add the same values in the same order, so the products agree to the bit.
    #[test]
    fn rotating_while_packing_matches_rotating_first() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let (rows, cols, outputs) = (37usize, 1280usize, 96usize);
        let x = Array::from_f32(
            &device,
            rows,
            cols,
            &(0..rows * cols)
                .map(|i| ((i * 31) % 251) as f32 / 25.0 - 5.0)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i * 37 % 251) as u8).collect();
        let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
        for precision in [LinearPrecision::Int8, LinearPrecision::Fp16] {
            let first = x
                .rotate()
                .unwrap()
                .linear_int8(&weight, outputs, precision, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();
            let fused = x
                .rotate_linear_int8(&weight, outputs, precision, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();
            assert_eq!(first, fused, "{precision:?}");
        }
    }

    #[test]
    fn rotation_keeps_the_signs_and_rounding_of_each_lane() {
        let device = Device::new().unwrap();
        let cols = 256;
        let mut values = vec![0.0; cols * cols];
        for row in 0..cols {
            values[row * cols + row] = 1.0;
        }
        // Adding one epsilon to 2 rounds back to 2. Grouping two epsilons first
        // changes the row maximum and hence the scale used by both packers.
        for stride in [1, 4, 16, 64] {
            let pattern = [0.0, f32::EPSILON, 2.0, f32::EPSILON];
            for shift in 0..4 {
                values.extend((0..cols).map(|i| pattern[(i / stride + shift) % 4]));
            }
        }
        let input = Array::from_f32(&device, values.len() / cols, cols, &values).unwrap();
        let rotated = input.rotate().unwrap();
        for precision in [LinearPrecision::Fp16, LinearPrecision::Int8] {
            let expected = rotated.pack(Packing::Plain, precision).unwrap();
            let actual = input.pack(Packing::Rotate, precision).unwrap();
            assert_eq!(
                actual.buffer.to_bytes().unwrap(),
                expected.buffer.to_bytes().unwrap()
            );
            assert_eq!(
                actual.scales.buffer.to_bytes().unwrap(),
                expected.scales.buffer.to_bytes().unwrap()
            );
        }
    }

    #[test]
    fn rotate_pack_specializations_match_unfused_rotation_and_packing() {
        let device = Device::new().unwrap();
        for cols in [
            256usize, 2048, 2304, 5376, 7168, 7936, 8192, 8448, 14336, 16384, 16640,
        ] {
            let rows = 3;
            let values: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    if i < cols {
                        0.0
                    } else {
                        ((i * 29 + 7) % 197) as f32 / 98.0 - 1.0
                    }
                })
                .collect();
            let x = Array::from_f32(&device, rows, cols, &values).unwrap();
            let rotated = x.rotate().unwrap();
            for precision in [LinearPrecision::Fp16, LinearPrecision::Int8] {
                let expected = rotated.pack(Packing::Plain, precision).unwrap();
                let actual = x.pack(Packing::Rotate, precision).unwrap();
                assert_eq!(
                    actual.buffer.to_bytes().unwrap(),
                    expected.buffer.to_bytes().unwrap(),
                    "rotate packed bytes mismatch (cols={cols}, precision={precision:?})"
                );
                assert_eq!(
                    actual.scales.buffer.to_bytes().unwrap(),
                    expected.scales.buffer.to_bytes().unwrap(),
                    "rotate scales mismatch (cols={cols}, precision={precision:?})"
                );
            }
            let gated_values: Vec<f32> = (0..rows * 2 * cols)
                .map(|i| ((i * 31 + 3) % 193) as f32 / 96.0 - 1.0)
                .collect();
            let gx = Array::from_f32(&device, rows, 2 * cols, &gated_values).unwrap();
            let expected_rotated = gx.swiglu().unwrap().rotate().unwrap();
            for precision in [LinearPrecision::Fp16, LinearPrecision::Int8] {
                let expected = expected_rotated.pack(Packing::Plain, precision).unwrap();
                let actual = gx.pack(Packing::GatedRotate, precision).unwrap();
                assert_eq!(
                    actual.buffer.to_bytes().unwrap(),
                    expected.buffer.to_bytes().unwrap(),
                    "gated rotate packed bytes mismatch (cols={cols}, precision={precision:?})"
                );
                assert_eq!(
                    actual.scales.buffer.to_bytes().unwrap(),
                    expected.scales.buffer.to_bytes().unwrap(),
                    "gated rotate scales mismatch (cols={cols}, precision={precision:?})"
                );
            }
            let expected_int8 = rotated.pack(Packing::Plain, LinearPrecision::Int8).unwrap();
            let offset = 13usize;
            let mut sentinels = vec![0x71u8; rows * cols + offset + 9];
            let out_buf = device.alloc(sentinels.len(), Some(&sentinels)).unwrap();
            let out_scales = Array::empty(&device, rows, 1).unwrap();
            device
                .run(
                    "rotate_pack_int8",
                    &[&x.buffer, &out_buf, &out_scales.buffer],
                    &[cols as u32, 0, offset as u32],
                    rows,
                    true,
                )
                .unwrap();
            sentinels[offset..offset + rows * cols]
                .copy_from_slice(&expected_int8.buffer.to_bytes().unwrap());
            assert_eq!(
                out_buf.to_bytes().unwrap(),
                sentinels,
                "rotate_pack_int8 bytes mismatch (cols={cols})"
            );
            assert_eq!(
                out_scales.buffer.to_bytes().unwrap(),
                expected_int8.scales.buffer.to_bytes().unwrap(),
                "rotate_pack_int8 scales mismatch (cols={cols})"
            );
        }
    }

    #[test]
    fn packing_stored_rows_preserves_scales_and_neighbouring_ranges() {
        let device = Device::new().unwrap();
        for (rows, cols, direct) in [
            (63, 256, false),
            (64, 256, true),
            (64, 2048, true),
            (64, 2304, true),
            (65, 5376, true),
            (64, 14336, true),
            (64, 14592, false),
        ] {
            assert_eq!(PackedRows::direct_rotation(rows, cols), direct);
            let values = (0..rows * cols)
                .map(|i| {
                    if i < cols {
                        0.0
                    } else {
                        ((i * 41) % 173) as f32 / 37.0 - 2.0
                    }
                })
                .collect::<Vec<_>>();
            for dtype in [DType::F16, DType::BF16, DType::F32] {
                let bytes: Vec<u8> = match dtype {
                    DType::F16 => values
                        .iter()
                        .flat_map(|&v| f32_to_f16(v).to_ne_bytes())
                        .collect(),
                    DType::BF16 => values
                        .iter()
                        .flat_map(|&v| f32_to_bf16(v).to_ne_bytes())
                        .collect(),
                    _ => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                };
                let input = device.alloc(bytes.len(), Some(&bytes)).unwrap();
                let expected = convert(&device, &input, rows, cols, dtype)
                    .unwrap()
                    .rotate()
                    .unwrap()
                    .pack(Packing::Plain, LinearPrecision::Int8)
                    .unwrap();
                let packed = PackedRows::from_down(&device, &input, dtype, [rows, cols]).unwrap();
                let payload = expected.buffer.to_bytes().unwrap();
                let scales = expected.scales.buffer.to_bytes().unwrap();
                assert_eq!(packed.buffer.to_bytes().unwrap(), payload);
                assert_eq!(packed.scales.buffer.to_bytes().unwrap(), scales);
                let mut sentinels = vec![0x71; payload.len() + 22];
                let region = device.alloc(sentinels.len(), Some(&sentinels)).unwrap();
                let factors =
                    PackedRows::write_int8(&device, &input, dtype, [rows, cols], &region, 13)
                        .unwrap();
                sentinels[13..13 + payload.len()].copy_from_slice(&payload);
                assert_eq!(region.to_bytes().unwrap(), sentinels);
                assert_eq!(factors.buffer.to_bytes().unwrap(), scales);
            }
        }
    }

    #[test]
    fn packing_requires_whole_blocks_and_valid_storage() {
        let device = Device::new().unwrap();
        let input = device.alloc(256 * 2, None).unwrap();
        let out = device.alloc(256, None).unwrap();
        for (dtype, shape, offset) in [
            (DType::F16, [0, 256], 0),
            (DType::F16, [2, 128], 0),
            (DType::I8, [1, 512], 0),
            (DType::F32, [1, 256], 0),
            (DType::BF16, [1, 256], 1),
            (DType::F16, [1, 256], usize::MAX),
        ] {
            assert!(PackedRows::write_int8(&device, &input, dtype, shape, &out, offset).is_err());
        }
    }

    /// A LoRA's down projection runs on the rows the exchange delivers, which arrive rotated, so
    /// its weights are rotated to meet them. Both sides use the same quantized rows here, so the
    /// quantization cancels out of the comparison and what is left is the rotation alone: turning
    /// the rows back and using the plain weights has to give what the rotated weights give.
    #[test]
    fn an_adapter_meets_the_exchanged_rows_in_the_rotated_frame() {
        let device = Device::new().unwrap();
        let (rows, cols, rank, outputs) = (4usize, 512usize, 8usize, 16usize);
        let make = |r: usize, c: usize, step: usize, modulus: usize| {
            Array::from_f32(
                &device,
                r,
                c,
                &(0..r * c)
                    .map(|i| ((i * step) % modulus) as f32 / modulus as f32 - 0.5)
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let x = make(rows, cols, 31, 251);
        let down = make(rank, cols, 17, 173);
        let up = make(outputs, rank, 11, 97);

        // NOTE: both sides below go through the same quantization so that it cancels out and only
        // the rotation is under test. Do not turn this into a measurement of what quantizing
        // costs: ConvRot spreads a row towards its largest value, which helps real activations
        // and hurts flat values like these, so on this data it makes INT8 several times worse.
        let rotated = x.rotate().unwrap();
        let packed = device.alloc(rows * cols, None).unwrap();
        let scales = Array::empty(&device, rows, 1).unwrap();
        device
            .run(
                "pack_linear_input",
                &[&rotated.buffer, &packed, &scales.buffer],
                &[cols as u32, 1, 0],
                rows,
                true,
            )
            .unwrap();
        let delivered = Array::from_quantized(&device, &packed, &scales, rows, cols).unwrap();

        let through_rotated_weights = delivered
            .linear(&down.rotate().unwrap())
            .unwrap()
            .linear(&up)
            .unwrap()
            .to_f32()
            .unwrap();
        // The same rows turned back, against the weights as they are. ConvRot is its own inverse.
        let through_plain_weights = delivered
            .rotate()
            .unwrap()
            .linear(&down)
            .unwrap()
            .linear(&up)
            .unwrap()
            .to_f32()
            .unwrap();

        let largest = through_plain_weights
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        for (index, (&found, &want)) in through_rotated_weights
            .iter()
            .zip(through_plain_weights.iter())
            .enumerate()
        {
            assert!(
                (found - want).abs() <= largest * 1e-4,
                "value {index}: {found} against {want}, largest {largest}"
            );
        }

        // What the quantization costs, reported rather than asserted: it is the same INT8 the
        // exchange carries every row in, and CUDA's adapter consumes it too.
        let exact = x
            .linear(&down)
            .unwrap()
            .linear(&up)
            .unwrap()
            .to_f32()
            .unwrap();
        let worst = through_rotated_weights
            .iter()
            .zip(exact.iter())
            .fold(0.0f32, |m, (&found, &want)| m.max((found - want).abs()));
        eprintln!("quantization costs {worst:.6} of {largest:.6}");
    }

    #[test]
    fn packed_products_fit_signed_offsets_and_their_accumulators() {
        let fits = |m, n, k| product_fits(m, n, k, LinearPrecision::Int8);
        assert!(fits(63, 32_767, 65_536));
        assert!(!fits(63, 32_768, 65_536));
        assert!(!fits(32_768, 63, 65_536));
        assert!(!fits(32_768, 65_536, 256));
        assert!(!fits(usize::MAX, 2, 2));
        let max_depth = i32::MAX as usize / (127 * 128);
        assert!(fits(1, 32, max_depth));
        assert!(!fits(1, 32, max_depth + 1));
        assert!(product_fits(1, 32, max_depth + 1, LinearPrecision::Fp16));
    }

    /// The exchange carries a block's input already rotated and quantized, so a rank projecting a
    /// peer's rows works from INT8 values it did not produce. Every road has to agree about what
    /// those values mean, or two ranks would see two different sequences.
    #[test]
    fn a_quantized_input_projects_the_same_on_every_road() {
        let device = Device::new().unwrap();
        let (rows, cols, outputs) = (5usize, 128usize, 64usize);

        let values: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37) % 211) as f32 / 211.0 - 0.5)
            .collect();
        let x = Array::from_f32(&device, rows, cols, &values).unwrap();
        let packed = device.alloc(rows * cols, None).unwrap();
        let scales = Array::empty(&device, rows, 1).unwrap();
        device
            .run(
                "pack_linear_input",
                &[&x.buffer, &packed, &scales.buffer],
                &[cols as u32, 1, 0],
                rows,
                true,
            )
            .unwrap();

        let weight_bytes: Vec<u8> = (0..outputs * cols)
            .map(|i| (((i * 53) % 255) as i32 - 127) as i8 as u8)
            .collect();
        let weight = device
            .alloc(weight_bytes.len(), Some(&weight_bytes))
            .unwrap();

        // What the INT8 values mean: the integer product of a row and a column, times the row's
        // scale. Read the quantized rows back rather than recomputing what the kernel chose.
        let quantized: Vec<f32> = packed.to_f32().unwrap();
        let bytes: Vec<i8> = quantized
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .map(|byte| byte as i8)
            .collect();
        let row_scales = scales.to_f32().unwrap();
        let mut expected = Vec::with_capacity(rows * outputs);
        for row in 0..rows {
            for output in 0..outputs {
                let mut sum = 0i32;
                for column in 0..cols {
                    sum += bytes[row * cols + column] as i32
                        * weight_bytes[output * cols + column] as i8 as i32;
                }
                expected.push(sum as f32 * row_scales[row]);
            }
        }

        for precision in [
            LinearPrecision::Fp32,
            LinearPrecision::MpsFp16,
            LinearPrecision::Fp16,
            LinearPrecision::Int8,
        ] {
            if matches!(precision, LinearPrecision::Fp16 | LinearPrecision::Int8)
                && !device.supports_tensor_ops()
            {
                continue;
            }

            let found = Array::linear_quantized(
                &device,
                &packed,
                &scales,
                &weight,
                rows,
                cols,
                outputs,
                precision,
                Finish::default(),
            )
            .unwrap()
            .to_f32()
            .unwrap();
            let largest = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for (index, &want) in expected.iter().enumerate() {
                assert!(
                    (found[index] - want).abs() <= largest * 2e-3,
                    "{precision:?} at {index}: {} against {want}",
                    found[index]
                );
            }
        }
    }

    #[test]
    fn short_scaled_products_preserve_rows_and_output_scales() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }

        for (cols, outputs) in [(4352, 4096), (4096, 5184)] {
            let mut weights = vec![0u8; outputs * cols];
            let mut scales = vec![0.0; outputs];
            let mut bias = vec![0.0; outputs];
            for (n, row) in weights.chunks_exact_mut(cols).enumerate() {
                for (r, w) in row[..129].iter_mut().enumerate() {
                    *w = (17 * r + 29 * n) as u8;
                }
                row[cols - 1] = (n / 256) as u8;
                scales[n] = (1 + n % 5) as f32 / 8.0;
                bias[n] = n as f32 / 4.0;
            }
            let weight = device.alloc(weights.len(), Some(&weights)).unwrap();
            let scale = Array::from_f32(&device, 1, outputs, &scales).unwrap();
            let offset = Array::from_f32(&device, 1, outputs, &bias).unwrap();

            // A power-of-two scale keeps the expected values exact, including the final depth.
            for rows in [1, 32, 33, 63, 64, 65, 127, 128, 129] {
                let mut input = vec![0.0; rows * cols];
                let row_scale = |r: usize| if r.is_multiple_of(2) { 0.5 } else { 1.0 };
                for (r, row) in input.chunks_exact_mut(cols).enumerate() {
                    row[r] = 127.0 * row_scale(r);
                    row[cols - 1] = -3.0 * row_scale(r);
                }
                let x = Array::from_f32(&device, rows, cols, &input).unwrap();
                let add_bias = !rows.is_multiple_of(2);
                let finish = Finish {
                    scales: Some(&scale),
                    bias: add_bias.then_some(&offset),
                    ..Default::default()
                };
                let actual = x
                    .linear_int8(&weight, outputs, LinearPrecision::Int8, finish)
                    .unwrap()
                    .to_f32()
                    .unwrap();
                for (r, row) in actual.chunks_exact(outputs).enumerate() {
                    for (n, w) in weights.chunks_exact(cols).enumerate() {
                        let sum = 127 * i32::from(w[r] as i8) - 3 * i32::from(w[cols - 1] as i8);
                        let mut expected = sum as f32 * row_scale(r) * scales[n];
                        if add_bias {
                            expected += bias[n];
                        }
                        assert_eq!(
                            row[n].to_bits(),
                            expected.to_bits(),
                            "row {r}/{rows}, output {n}/{outputs}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn full_int8_depths_accumulate_the_right_columns() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }

        // A row maximum of 127 makes the scale exactly one. Pick a different column in
        // each depth so swapping fragments or dropping either product changes the sum.
        let cols = 512;
        let other = |r| (r + 257) % cols;
        let mut input = vec![0.0; cols * cols];
        for r in 0..cols {
            input[r * cols + r] = 127.0;
            input[r * cols + other(r)] = -63.0;
        }
        let x = Array::from_f32(&device, cols, cols, &input).unwrap();
        for outputs in [97, 161] {
            let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i * 29 % 263) as u8).collect();
            let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
            let actual = x
                .linear_int8(&weight, outputs, LinearPrecision::Int8, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap();

            for (r, row) in actual.chunks_exact(outputs).enumerate() {
                for (n, w) in bytes.chunks_exact(cols).enumerate() {
                    let expected = 127 * i32::from(w[r] as i8) - 63 * i32::from(w[other(r)] as i8);
                    assert_eq!(row[n], expected as f32, "row {r}, output {n}/{outputs}");
                }
            }
        }
    }

    #[test]
    fn tensor_ops_match_independent_quantized_products() {
        use mmh3_core::numeric::f16_to_f32;
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }

        for (rows, outputs, cols) in [
            (3, 5, 37),
            (65, 73, 257),
            (3, 7, 5376),
            (1, 32, 256),
            (13, 300, 512),
            (19, 259, 512),
            (47, 544, 512),
            (63, 257, 256),
            (64, 32, 256),
            (65, 64, 512),
            (129, 73, 256),
            (257, 128, 256),
            (65, 129, 256),
            (129, 193, 256),
            (64, 257, 256),
            (65, 257, 256),
        ] {
            let input: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    let r = i / cols;
                    if r == 0 && rows > 1 {
                        0.0
                    } else {
                        let range = if r == 1 { 1e8 } else { 1e-8 };
                        (((i * 19 + 7) % 997) as f32 - 498.0) / 498.0 * range
                    }
                })
                .collect();
            let weights: Vec<i8> = (0..outputs * cols).map(|i| (i * 29 % 263) as i8).collect();
            let bytes: Vec<u8> = weights.iter().map(|&v| v as u8).collect();
            let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
            let x = Array::from_f32(&device, rows, cols, &input).unwrap();

            for precision in [
                LinearPrecision::Fp16,
                LinearPrecision::Int8,
                LinearPrecision::MpsFp16,
            ] {
                let actual = x
                    .linear_int8(&weight, outputs, precision, Finish::default())
                    .unwrap()
                    .to_f32()
                    .unwrap();
                let mut error = 0.0;
                let mut norm = 0.0;
                for r in 0..rows {
                    let maximum = input[r * cols..(r + 1) * cols]
                        .iter()
                        .fold(0.0f32, |a, v| a.max(v.abs()));
                    let scale = if maximum == 0.0 { 1.0 } else { maximum };
                    for n in 0..outputs {
                        let mut expected = 0.0f64;
                        let mut reference = 0.0f64;
                        let mut magnitude = 0.0f64;
                        for k in 0..cols {
                            let normalized = input[r * cols + k] / scale;
                            let q = if precision == LinearPrecision::Int8 {
                                (normalized * 127.0).clamp(-127.0, 127.0).round_ties_even()
                            } else {
                                f16_to_f32(f32_to_f16(normalized))
                            };

                            let term = q as f64 * weights[n * cols + k] as f64;
                            expected += term;
                            magnitude += term.abs();
                            reference += input[r * cols + k] as f64 * weights[n * cols + k] as f64;
                        }

                        let multiplier = if precision == LinearPrecision::Int8 {
                            scale / 127.0
                        } else {
                            scale
                        };

                        expected *= multiplier as f64;
                        magnitude *= multiplier as f64;
                        let value = actual[r * outputs + n] as f64;
                        assert!(value.is_finite());
                        assert!(
                            (value - expected).abs() <= magnitude * 3e-6 + 1e-15,
                            "{precision:?} [{rows},{outputs},{cols}] [{r},{n}]: {value} != {expected}"
                        );
                        error += (value - reference).powi(2);
                        norm += reference.powi(2);
                    }
                }

                let relative = (error / norm).sqrt();
                eprintln!("{precision:?} [{rows},{outputs},{cols}]: relative L2 {relative:.6}");
                assert!(
                    relative
                        < if precision == LinearPrecision::Int8 {
                            0.02
                        } else {
                            0.001
                        }
                );
            }
        }
    }

    /// The INT8 product's finish, which runs on its registers: the outputs' scales, a bias, an
    /// addend and a LoRA of a rank that does not fill a fragment, over tiles its edges cut.
    #[test]
    fn the_int8_product_finishes_as_the_host_would() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        for (rows, outputs, cols, rank) in [
            (150, 200, 272, 20),
            (31, 267, 256, 20),
            (64, 259, 256, 16),
            (129, 193, 256, 17),
            (131, 97, 512, 19),
        ] {
            check_finish(&device, rows, outputs, cols, rank);
        }
    }

    fn check_finish(device: &Device, rows: usize, outputs: usize, cols: usize, rank: usize) {
        let fill = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * seed + 7) % 89) as f32 / 44.0 - 1.0)
                .collect()
        };
        let x = Array::from_f32(device, rows, cols, &fill(rows * cols, 31)).unwrap();
        let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i * 37 % 251) as u8).collect();
        let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
        let plain = x
            .linear_int8(&weight, outputs, LinearPrecision::Int8, Finish::default())
            .unwrap()
            .to_f32()
            .unwrap();

        let (output_scales, bias) = (fill(outputs, 13), fill(outputs, 11));
        let (addend, mid, up) = (
            fill(rows * outputs, 17),
            fill(rows * rank, 19),
            fill(outputs * rank, 23),
        );
        let upload =
            |values: &[f32], r: usize, c: usize| Array::from_f32(device, r, c, values).unwrap();
        let up_bytes: Vec<u8> = up
            .iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect();
        let up_buffer = device.alloc(up_bytes.len(), Some(&up_bytes)).unwrap();
        let (scales_array, bias_array) = (
            upload(&output_scales, 1, outputs),
            upload(&bias, 1, outputs),
        );
        let finished = x
            .linear_int8(
                &weight,
                outputs,
                LinearPrecision::Int8,
                Finish {
                    scales: Some(&scales_array),
                    bias: Some(&bias_array),
                    addend: Some(upload(&addend, rows, outputs)),
                    lora: Some(Lora {
                        mid: upload(&mid, rows, rank),
                        up: &up_buffer,
                    }),
                    swiglu: None,
                },
            )
            .unwrap()
            .to_f32()
            .unwrap();

        let half = |v: f32| mmh3_core::numeric::f16_to_f32(f32_to_f16(v));
        let mut worst = 0.0f32;
        for r in 0..rows {
            for n in 0..outputs {
                let lora: f32 = (0..rank)
                    .map(|k| mid[r * rank + k] * half(up[n * rank + k]))
                    .sum();
                let expected = plain[r * outputs + n] * output_scales[n]
                    + bias[n]
                    + lora
                    + addend[r * outputs + n];
                worst = worst
                    .max((finished[r * outputs + n] - expected).abs() / expected.abs().max(1.0));
            }
        }
        // The LoRA's FP32 products on the matrix units round the mantissas of `mid` about as
        // FP16 does, though not its range.
        assert!(worst < 2e-3, "{worst}");
    }

    #[test]
    fn int8_products_write_each_element_once_at_tile_edges() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }

        check_edges(&device, 129, 256, &[]);
        for rows in [1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64] {
            check_edges(&device, rows, 512, &[(255, -1.0), (256, 2.0), (511, 1.0)]);
        }
    }

    fn check_edges(device: &Device, rows: usize, cols: usize, edges: &[(usize, f32)]) {
        // The 127 fixes the row scale at one. The signed markers distinguish the ends of
        // two depths. Even the smallest gate saturates and its product fits in 24 bits.
        let mut input = vec![0.0; rows * cols];
        for r in 0..rows {
            input[r * cols + r] = 127.0;
            for &(c, value) in edges {
                input[r * cols + c] = value;
            }
        }
        let x = Array::from_f32(device, rows, cols, &input).unwrap();
        let weight = |n: usize, r: usize| (1 + (n * 7 + r * (11 + n)) % 541 % 31) as u8;
        for (outputs, add, halves) in [
            (160, false, false),
            (160, true, false),
            (193, true, false),
            (160, false, true),
        ] {
            let width = if halves { outputs / 2 } else { outputs };
            let bytes: Vec<_> = (0..outputs * cols)
                .map(|i| weight(i / cols, i % cols))
                .collect();
            let w = device.alloc(bytes.len(), Some(&bytes)).unwrap();
            let finish = Finish {
                addend: add.then(|| {
                    Array::from_f32(device, rows, width, &vec![1.0; rows * width]).unwrap()
                }),
                swiglu: halves.then_some(SwiGlu::Halves),
                ..Default::default()
            };
            let result = x
                .linear_int8(&w, outputs, LinearPrecision::Int8, finish)
                .unwrap()
                .to_f32()
                .unwrap();
            assert_eq!(result.len(), rows * width);
            for (i, &actual) in result.iter().enumerate() {
                let (r, n) = (i / width, i % width);
                let product = |j| {
                    let at = |k| f32::from(weight(j, k));
                    127.0 * at(r) + edges.iter().map(|&(k, v)| v * at(k)).sum::<f32>()
                };
                let expected = if halves {
                    product(n) * product(n + width)
                } else {
                    product(n) + f32::from(u8::from(add))
                };
                assert_eq!(
                    actual, expected,
                    "{rows} rows, {outputs} outputs, add={add}, halves={halves}, [{r}, {n}]"
                );
            }
        }
    }

    /// The INT8 product's tiles are 128 rows of eight SIMD groups, so rows past the first 64 of
    /// a tile are another group's. A product that ran on too few groups left them unwritten.
    #[test]
    fn the_int8_product_covers_whole_tiles() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let (rows, outputs, cols) = (300usize, 384usize, 512usize);
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7919 % 2001) as f32) / 1000.0 - 1.0)
            .collect();
        let x = Array::from_f32(&device, rows, cols, &values).unwrap();
        let bytes: Vec<u8> = (0..outputs * cols).map(|i| (i * 131 % 251) as u8).collect();
        let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
        let product = |precision| {
            x.linear_int8(&weight, outputs, precision, Finish::default())
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let (int8, fp16) = (
            product(LinearPrecision::Int8),
            product(LinearPrecision::Fp16),
        );
        let largest = fp16.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = int8
            .iter()
            .zip(&fp16)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst <= largest * 0.02, "{worst} of {largest}");
    }

    #[test]
    fn plain_fp16_weights_product_matches_the_general_kernel() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }

        let cols = 256;
        let values = |len, step| {
            (0..len)
                .map(|i: usize| ((i * step + 7) % 251) as f32 / 31.0 - 4.0)
                .collect::<Vec<_>>()
        };
        for (rows, outputs) in [(2usize, 33usize), (129, 193)] {
            let mut input = values(rows * cols, 37usize);
            input[..cols].fill(0.0);
            let x = Array::from_f32(&device, rows, cols, &input).unwrap();
            let packed = x.pack(Packing::Plain, LinearPrecision::Fp16).unwrap();
            let weight = Array::from_f32(&device, outputs, cols, &values(outputs * cols, 53))
                .unwrap()
                .to_half()
                .unwrap();
            let bias = Array::from_f32(&device, 1, outputs, &values(outputs, 17)).unwrap();
            for bias in [None, Some(&bias)] {
                let reference = Array::empty(&device, rows, outputs).unwrap();
                let scales = &packed.scales.buffer;
                let b = bias.map_or(scales, |v| &v.buffer);
                let flags = Finish {
                    bias,
                    ..Default::default()
                }
                .flags();
                let band = product_band(rows, outputs, cols);
                let groups = rows.div_ceil(PRODUCT_TILE.0) * outputs.div_ceil(PRODUCT_TILE.1);
                let buffers = [
                    &packed.buffer,
                    &weight,
                    &reference.buffer,
                    scales,
                    scales,
                    b,
                    scales,
                    scales,
                ];
                device
                    .run(
                        "mpp_fp16_weights",
                        &buffers,
                        &[rows as u32, outputs as u32, cols as u32, flags, 0, band],
                        groups,
                        true,
                    )
                    .unwrap();
                let actual = packed.product_half(&weight, outputs, bias).unwrap();
                let expected = reference.to_f32().unwrap();
                let got = actual.to_f32().unwrap();
                assert_eq!(got.len(), expected.len());
                for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{rows}x{outputs}, flags {flags}, element {i}"
                    );
                }
                assert!(expected.iter().any(|&v| v < 0.0));
                if let Some(bias) = bias {
                    assert_eq!(expected[..outputs], bias.to_f32().unwrap());
                } else {
                    assert!(expected[..outputs].iter().all(|&v| v == 0.0));
                }
            }
        }
    }

    #[test]
    fn packed_products_match_dense_across_partial_slabs() {
        let device = Device::new().unwrap();
        // More than 64 encoders with one-row slabs crosses a batch boundary.
        let (rows, outputs, cols) = (7, 73, 37);
        let values: Vec<_> = (0..outputs * cols).map(|i| (i % 17) as f32 - 8.0).collect();
        let input: Vec<_> = (0..rows * cols).map(|i| (i % 13) as f32 / 16.0).collect();
        let x = Array::from_f32(&device, rows, cols, &input).unwrap();
        let dense = Array::from_f32(&device, outputs, cols, &values).unwrap();
        let expected = x.linear(&dense).unwrap().to_f32().unwrap();

        for dtype in [DType::F16, DType::BF16, DType::I8] {
            let bytes: Vec<u8> = match dtype {
                DType::F16 => values
                    .iter()
                    .flat_map(|&v| f32_to_f16(v).to_ne_bytes())
                    .collect(),
                DType::BF16 => values
                    .iter()
                    .flat_map(|&v| f32_to_bf16(v).to_ne_bytes())
                    .collect(),
                _ => values.iter().map(|&v| v as i8 as u8).collect(),
            };

            let weight = device.alloc(bytes.len(), Some(&bytes)).unwrap();
            for slab in [1, 4, 13, 32] {
                let actual = x
                    .linear_packed_slab(&weight, outputs, dtype, slab)
                    .unwrap()
                    .to_f32()
                    .unwrap();
                assert_eq!(actual, expected, "{dtype:?}, slab={slab}");
            }
        }
    }

    #[test]
    fn metal_specializations_exist_and_match_reference_bit_for_bit() {
        let device = Device::new().unwrap();

        // Dispatching a base ops.metal kernel with `groups = false` and `threads = groups * 256`
        // bypasses `specializedDispatch` (`guard groups`) while executing the exact same 256-thread
        // threadgroups of the unspecialized base kernel, giving a genuine bit-for-bit reference.

        // 1. attention_inputs_64_16_tiled (both FP16/FP32 and planar/interleaved)
        let (tokens, heads, dim, pairs) = (5, 7, 64, 16);
        let qkv_data: Vec<f32> = (0..tokens * 3 * heads * dim)
            .map(|i| ((i * 37 + 11) % 251) as f32 * 0.02 - 2.5)
            .collect();
        let qn_data: Vec<f32> = (0..dim).map(|i| 0.5 + (i % 13) as f32 * 0.1).collect();
        let kn_data: Vec<f32> = (0..dim).map(|i| 1.2 - (i % 11) as f32 * 0.07).collect();
        let ang_data: Vec<f32> = (0..tokens * pairs)
            .map(|i| (i as f32) * 0.17 - 1.3)
            .collect();
        let qkv = Array::from_f32(&device, tokens, 3 * heads * dim, &qkv_data).unwrap();
        let q_norm = Array::from_f32(&device, 1, dim, &qn_data).unwrap();
        let k_norm = Array::from_f32(&device, 1, dim, &kn_data).unwrap();
        let angles = Array::from_f32(&device, tokens, pairs, &ang_data).unwrap();
        let dummy = device.alloc(4, None).unwrap();
        let head_chunks = (3 * heads).div_ceil(8);
        for half_out in [false, true] {
            let elem_bytes = if half_out { 2 } else { 4 };
            let out_bytes = tokens * heads * dim * elem_bytes;
            for interleaved in [false, true] {
                let params = [
                    heads as u32,
                    pairs as u32,
                    u32::from(half_out),
                    1e-5f32.to_bits(),
                    dim as u32,
                    u32::from(interleaved),
                    0,
                    tokens as u32,
                ];
                let (qb, kb, vb) = (
                    device.alloc(out_bytes, None).unwrap(),
                    device.alloc(out_bytes, None).unwrap(),
                    device.alloc(out_bytes, None).unwrap(),
                );
                let (q0, k0, v0) = (
                    device.alloc(out_bytes, None).unwrap(),
                    device.alloc(out_bytes, None).unwrap(),
                    device.alloc(out_bytes, None).unwrap(),
                );
                let (q1, k1, v1) = (
                    device.alloc(out_bytes, None).unwrap(),
                    device.alloc(out_bytes, None).unwrap(),
                    device.alloc(out_bytes, None).unwrap(),
                );
                // Unspecialized base ops.metal kernel via groups = false
                device
                    .run(
                        "attention_inputs",
                        &[
                            &qkv.buffer,
                            &q_norm.buffer,
                            &k_norm.buffer,
                            &angles.buffer,
                            &qb,
                            &kb,
                            &vb,
                            &dummy,
                            &dummy,
                            &dummy,
                        ],
                        &params,
                        tokens * 256,
                        false,
                    )
                    .unwrap();
                // Public dispatch (routes through specializedDispatch)
                device
                    .run(
                        "attention_inputs",
                        &[
                            &qkv.buffer,
                            &q_norm.buffer,
                            &k_norm.buffer,
                            &angles.buffer,
                            &q0,
                            &k0,
                            &v0,
                            &dummy,
                            &dummy,
                            &dummy,
                        ],
                        &params,
                        tokens,
                        true,
                    )
                    .unwrap();
                // Direct specialized kernel dispatch (proves kernel is compiled and exposed)
                device
                    .run(
                        "attention_inputs_64_16_tiled",
                        &[
                            &qkv.buffer,
                            &q_norm.buffer,
                            &k_norm.buffer,
                            &angles.buffer,
                            &q1,
                            &k1,
                            &v1,
                            &dummy,
                            &dummy,
                            &dummy,
                        ],
                        &params,
                        tokens * head_chunks,
                        true,
                    )
                    .unwrap();
                let (base_q, base_k, base_v) = (
                    qb.to_bytes().unwrap(),
                    kb.to_bytes().unwrap(),
                    vb.to_bytes().unwrap(),
                );
                assert_eq!(q0.to_bytes().unwrap(), base_q);
                assert_eq!(k0.to_bytes().unwrap(), base_k);
                assert_eq!(v0.to_bytes().unwrap(), base_v);
                assert_eq!(q1.to_bytes().unwrap(), base_q);
                assert_eq!(k1.to_bytes().unwrap(), base_k);
                assert_eq!(v1.to_bytes().unwrap(), base_v);
                // Verify Array::attention_inputs matches the unspecialized base kernel bit-for-bit.
                let via_api = qkv
                    .attention_inputs(
                        heads,
                        (&q_norm, &k_norm),
                        1e-5,
                        Some(&angles),
                        half_out,
                        interleaved,
                        false,
                    )
                    .unwrap();
                assert_eq!(via_api.query.to_bytes().unwrap(), base_q);
                assert_eq!(via_api.key.to_bytes().unwrap(), base_k);
                assert_eq!(via_api.value.to_bytes().unwrap(), base_v);
            }
        }

        // 2. video_encoder_norm_partials_fast / _512 / _1024 (including 64 and fallback 384)
        for (channels, direct) in [
            (32usize, Some("video_encoder_norm_partials_fast")),
            (64, Some("video_encoder_norm_partials_fast")),
            (128, Some("video_encoder_norm_partials_fast")),
            (256, Some("video_encoder_norm_partials_fast")),
            (384, None),
            (512, Some("video_encoder_norm_partials_512")),
            (1024, Some("video_encoder_norm_partials_1024")),
        ] {
            let (frames, pixels) = (2usize, 1031usize);
            let chunks = pixels.div_ceil(1024);
            let mut half_data = Vec::with_capacity(frames * pixels * channels * 2);
            for i in 0..(frames * pixels * channels) {
                let h = f32_to_f16(((i * 19 + 7) % 199) as f32 * 0.03 - 3.0);
                half_data.extend_from_slice(&h.to_le_bytes());
            }
            let x = device.alloc(half_data.len(), Some(&half_data)).unwrap();
            let out_bytes = frames * chunks * 32 * 2 * 4;
            let pb = device.alloc(out_bytes, None).unwrap();
            let p0 = device.alloc(out_bytes, None).unwrap();
            let params = [pixels as u32, channels as u32, chunks as u32];
            // Unspecialized base ops.metal kernel via groups = false
            device
                .run(
                    "video_encoder_norm_partials",
                    &[&x, &pb],
                    &params,
                    frames * chunks * 256,
                    false,
                )
                .unwrap();
            // Public dispatch (routes through specializedDispatch for power-of-two channels)
            device
                .run(
                    "video_encoder_norm_partials",
                    &[&x, &p0],
                    &params,
                    frames * chunks,
                    true,
                )
                .unwrap();
            let base_bytes = pb.to_bytes().unwrap();
            assert_eq!(
                p0.to_bytes().unwrap(),
                base_bytes,
                "public channels={channels}"
            );
            if let Some(kernel) = direct {
                let p1 = device.alloc(out_bytes, None).unwrap();
                device
                    .run(kernel, &[&x, &p1], &params, frames * chunks, true)
                    .unwrap();
                assert_eq!(
                    p1.to_bytes().unwrap(),
                    base_bytes,
                    "direct channels={channels}"
                );
            }
        }

        // 3. pack_linear_input_wide (2048 < cols <= 4096, gated=0/1, int8=0/1)
        for cols in [2049usize, 3072, 4096] {
            let rows = 5usize;
            for gated in [0u32, 1] {
                let in_cols = cols * if gated == 1 { 2 } else { 1 };
                let x_data: Vec<f32> = (0..rows * in_cols)
                    .map(|i| ((i * 23 + 5) % 211) as f32 * 0.04 - 4.0)
                    .collect();
                let x = Array::from_f32(&device, rows, in_cols, &x_data).unwrap();
                for int8 in [0u32, 1] {
                    let elem = if int8 == 1 { 1 } else { 2 };
                    let (pb, sb) = (
                        device.alloc(rows * cols * elem, None).unwrap(),
                        device.alloc(rows * 4, None).unwrap(),
                    );
                    let (p0, s0) = (
                        device.alloc(rows * cols * elem, None).unwrap(),
                        device.alloc(rows * 4, None).unwrap(),
                    );
                    let (p1, s1) = (
                        device.alloc(rows * cols * elem, None).unwrap(),
                        device.alloc(rows * 4, None).unwrap(),
                    );
                    let params = [cols as u32, int8, gated];
                    // Unspecialized base ops.metal kernel via groups = false
                    device
                        .run(
                            "pack_linear_input",
                            &[&x.buffer, &pb, &sb],
                            &params,
                            rows * 256,
                            false,
                        )
                        .unwrap();
                    // Public dispatch (routes through specializedDispatch)
                    device
                        .run(
                            "pack_linear_input",
                            &[&x.buffer, &p0, &s0],
                            &params,
                            rows,
                            true,
                        )
                        .unwrap();
                    // Direct specialized kernel dispatch
                    device
                        .run(
                            "pack_linear_input_wide",
                            &[&x.buffer, &p1, &s1],
                            &params,
                            rows,
                            true,
                        )
                        .unwrap();
                    let (base_p, base_s) = (pb.to_bytes().unwrap(), sb.to_bytes().unwrap());
                    assert_eq!(
                        p0.to_bytes().unwrap(),
                        base_p,
                        "public cols={cols} gated={gated} int8={int8}"
                    );
                    assert_eq!(
                        s0.to_bytes().unwrap(),
                        base_s,
                        "public scales cols={cols} gated={gated} int8={int8}"
                    );
                    assert_eq!(
                        p1.to_bytes().unwrap(),
                        base_p,
                        "direct cols={cols} gated={gated} int8={int8}"
                    );
                    assert_eq!(
                        s1.to_bytes().unwrap(),
                        base_s,
                        "direct scales cols={cols} gated={gated} int8={int8}"
                    );
                }
            }
        }
    }
}
