//! Resident ConvRot weights. A group of 32 signed bytes shares two endpoints.

use super::Weights;
use crate::{Buffer, Device, Error, Result, streaming::Stream};
use mmh3_core::{
    safetensors::{DType, SafeTensors},
    streaming::{Arrangement, Files},
};
use std::collections::HashMap;

impl Weights {
    pub(crate) fn load_int4(file: &SafeTensors, prefix: &str) -> Result<Self> {
        let mut matrices = Vec::new();
        let mut bytes = 0usize;
        for info in file.tensors() {
            let Some(name) = info.name.strip_prefix(prefix) else {
                continue;
            };
            if name.starts_with("blocks.") && info.dtype == DType::I8 {
                matrices.push((name, info));
                bytes = bytes.saturating_add(Int4::bytes(info.byte_count()));
            } else {
                bytes = bytes.saturating_add(info.byte_count());
            }
        }
        if matrices.is_empty() {
            return Err(Error::new(
                "INT4 needs a DiT with INT8 ConvRot blocks".into(),
            ));
        }
        let mut files = Files::default();
        let mut units = Vec::with_capacity(matrices.len());
        for &(name, info) in &matrices {
            let mut unit = crate::streaming::unit(name);
            unit.insert(
                name,
                info.dtype,
                info.shape.clone(),
                vec![files.piece(file, info)],
                Arrangement::Contiguous,
            );
            units.push(unit);
        }
        // Reuse the streaming reader's bounded regions. Mapping every source matrix into
        // the page cache here would briefly need more memory than loading the original DiT.
        let order = 0..units.len();
        let mut stream = Stream::new("INT8 matrices", files, units, order.clone().collect());
        let staging = stream.staging_bytes();
        if !crate::streaming::fits(bytes.saturating_add(staging))? {
            return Err(Error::out_of_memory(format!(
                "the packed DiT ({bytes} bytes) and its loading buffers ({staging} bytes) do not fit in the GPU's share of memory"
            )));
        }
        let names: std::collections::HashSet<_> = matrices.iter().map(|&(name, _)| name).collect();
        let mut weights = Self::load_leaving(file, prefix, |_| true, |name| names.contains(name))?;
        let mut pass = stream.pass(&weights, order)?;
        let mut packed = HashMap::with_capacity(matrices.len());
        for (index, (name, _)) in matrices.into_iter().enumerate() {
            pass.enter(index)?;
            let matrix = Int4::pack(&weights.device, &weights.weight(name)?.buffer)?;
            packed.insert(name.to_owned(), matrix);
            pass.leave();
        }
        drop(pass);
        weights.device.synchronize()?;
        weights.int4 = packed;
        Ok(weights)
    }
}

pub(super) struct Int4 {
    codes: Buffer,
    endpoints: Buffer,
    count: usize,
}

impl Int4 {
    pub(super) fn allocated_bytes(&self) -> usize {
        self.codes.0.reserved + self.endpoints.0.reserved
    }

    fn bytes(count: usize) -> usize {
        count / 2 + count / 16
    }

    fn pack(device: &Device, source: &Buffer) -> Result<Self> {
        let count = source.0.bytes;
        if count == 0 || !count.is_multiple_of(32) || count > u32::MAX as usize {
            return Err(Error::new(format!("invalid INT4 matrix length {count}")));
        }
        let codes = device.alloc(count / 2, None)?;
        let endpoints = device.alloc(count / 16, None)?;
        device.run(
            "pack_int4_weights",
            &[source, &codes, &endpoints],
            &[count as u32],
            count,
            false,
        )?;
        Ok(Self {
            codes,
            endpoints,
            count,
        })
    }

    pub(super) fn unpack(&self, device: &Device) -> Result<Buffer> {
        let target = device.scratch(self.count)?;
        device.run(
            "unpack_int4_weights",
            &[&self.codes, &self.endpoints, &target],
            &[(self.count / 8) as u32],
            self.count / 8,
            false,
        )?;
        Ok(target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_packed_layer_keeps_its_scales_and_takes_a_replacement_in_full() {
        let path = std::env::temp_dir().join(format!("mmh3-int4-{}", std::process::id()));
        let quant = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
        let header = format!(
            r#"{{
            "dit.blocks.0.linear.weight": {{"dtype":"I8","shape":[1,256],"data_offsets":[0,256]}},
            "dit.blocks.0.linear.weight_scale": {{"dtype":"F32","shape":[1],"data_offsets":[256,260]}},
            "dit.blocks.0.linear.comfy_quant": {{"dtype":"U8","shape":[{}],"data_offsets":[260,{}]}}
        }}"#,
            quant.len(),
            260 + quant.len()
        );
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        let values: Vec<u8> = (0..=255).collect();
        bytes.extend(&values);
        bytes.extend(0.125f32.to_le_bytes());
        bytes.extend(quant);
        std::fs::write(&path, &bytes).unwrap();
        let file = SafeTensors::open(&path).unwrap();
        let mut weights = Weights::load_int4(&file, "dit.").unwrap();
        let name = "blocks.0.linear.weight";
        assert!(!weights.tensors.contains_key(name));
        let packed = &weights.int4[name];
        let unpacked: usize = weights
            .tensors
            .values()
            .map(|weight| weight.buffer.0.reserved)
            .sum();
        assert_eq!(
            weights.fixed_bytes(),
            unpacked + packed.codes.0.reserved + packed.endpoints.0.reserved
        );
        assert_eq!(weights.shape(name).unwrap(), [1, 256]);
        assert_eq!(
            weights.host("blocks.0.linear.weight_scale").unwrap().data,
            [0.125]
        );
        let read = |weights: &Weights| weights.weight(name).unwrap().buffer.to_bytes().unwrap();
        assert_ne!(read(&weights), values);
        let info = file.get("dit.blocks.0.linear.weight").unwrap();
        weights.replace(name, &file, info).unwrap();
        assert!(weights.int4.is_empty());
        assert_eq!(read(&weights), values);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn every_group_rounds_to_the_nearest_of_its_own_sixteen_levels() {
        let device = Device::new().unwrap();
        let mut data = vec![0x80; 32];
        data.extend([127; 32]);
        data.extend([0; 32]);
        data.extend((0..256).map(|i| (i * 17) as u8));
        data.extend([0x80, 127].repeat(16));
        data.extend((0..32).map(|i| (i % 5 - 4) as u8));
        let source = device.alloc(data.len(), Some(&data)).unwrap();
        let packed = Int4::pack(&device, &source).unwrap();
        assert_eq!(Int4::bytes(data.len()), data.len() / 32 * 18);
        let bytes = packed.unpack(&device).unwrap().to_bytes().unwrap();
        let mut expected = Vec::new();
        for group in data.as_chunks::<32>().0 {
            let signed = group.iter().map(|&b| i32::from(b as i8));
            let low = signed.clone().min().unwrap();
            let range = signed.clone().max().unwrap() - low;
            for v in signed {
                let code = ((v - low) * 15 + range / 2) / range.max(1);
                expected.push((low + (code * range + 7) / 15) as u8);
            }
        }
        assert_eq!(bytes, expected);
        assert!(Int4::pack(&device, &device.alloc(31, None).unwrap()).is_err());
    }
}
