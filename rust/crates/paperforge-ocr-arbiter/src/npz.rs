//! Pure-Rust minimal ZIP + NumPy `.npy` (v1/v2/v3) loader for `.npz` bundles.
//!
//! - Stored ZIP entries are sliced zero-copy from a shared `Arc<[u8]>`.
//! - Deflated ZIP entries are inflated via `flate2::read::DeflateDecoder`.
//! - Supports `<f4`, `<f8`, `<i2`, `<i4`, `<i8`, `<u1`, `|b1`, `<U*`, and `|S*`.
//! - All reads use safe explicit little-endian decoding (alignment-independent).

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use flate2::read::DeflateDecoder;
use thiserror::Error;

const EOCD_SIG: u32 = 0x0605_4b50;
const CD_SIG: u32 = 0x0201_4b50;
const LFH_SIG: u32 = 0x0403_4b50;
const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

#[derive(Debug, Error)]
pub enum NpzError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid ZIP archive: {0}")]
    InvalidZip(String),
    #[error("unsupported ZIP compression method {method} for entry `{name}`")]
    UnsupportedCompression { name: String, method: u16 },
    #[error("deflate error for entry `{name}`: {source}")]
    Deflate {
        name: String,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid NPY header for `{name}`: {detail}")]
    InvalidNpy { name: String, detail: String },
    #[error("unsupported NPY dtype `{dtype}` for `{name}`")]
    UnsupportedDType { name: String, dtype: String },
    #[error("missing key `{0}` in NPZ archive")]
    MissingKey(String),
    #[error("dtype mismatch for `{name}`: expected {expected}, got {actual}")]
    DTypeMismatch {
        name: String,
        expected: &'static str,
        actual: String,
    },
    #[error("shape/size mismatch for `{name}`: {detail}")]
    ShapeMismatch { name: String, detail: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F64,
    I16,
    I32,
    I64,
    U8,
    Bool,
    /// Fixed-width UTF-32 little-endian string (`<U<chars>`).
    Unicode {
        chars: usize,
    },
    /// Fixed-width raw byte string (`|S<len>`).
    Bytes {
        len: usize,
    },
}

impl DType {
    pub fn itemsize(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::F64 | DType::I64 => 8,
            DType::I16 => 2,
            DType::U8 | DType::Bool => 1,
            DType::Unicode { chars } => chars * 4,
            DType::Bytes { len } => len,
        }
    }

    pub fn descr(self) -> String {
        match self {
            DType::F32 => "<f4".to_string(),
            DType::F64 => "<f8".to_string(),
            DType::I16 => "<i2".to_string(),
            DType::I32 => "<i4".to_string(),
            DType::I64 => "<i8".to_string(),
            DType::U8 => "|u1".to_string(),
            DType::Bool => "|b1".to_string(),
            DType::Unicode { chars } => format!("<U{chars}"),
            DType::Bytes { len } => format!("|S{len}"),
        }
    }
}

#[derive(Debug, Clone)]
enum BackingBytes {
    Shared {
        buf: Arc<[u8]>,
        start: usize,
        end: usize,
    },
    Owned(Vec<u8>),
}

impl BackingBytes {
    fn as_slice(&self) -> &[u8] {
        match self {
            BackingBytes::Shared { buf, start, end } => &buf[*start..*end],
            BackingBytes::Owned(v) => v.as_slice(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct NpyArray {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    fortran_order: bool,
    data: BackingBytes,
}

impl NpyArray {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn is_fortran_order(&self) -> bool {
        self.fortran_order
    }

    pub fn raw_bytes(&self) -> &[u8] {
        self.data.as_slice()
    }

    pub fn len(&self) -> usize {
        self.shape.iter().copied().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_zero_copy(&self) -> bool {
        matches!(self.data, BackingBytes::Shared { .. })
    }

    fn maybe_to_c_order<T: Copy>(&self, mut vals: Vec<T>) -> Vec<T> {
        if !self.fortran_order || self.shape.len() <= 1 || vals.len() <= 1 {
            return vals;
        }
        // Fast path for 2D column-major `[rows, cols]` -> row-major `[rows, cols]`.
        if self.shape.len() == 2 {
            let rows = self.shape[0];
            let cols = self.shape[1];
            let mut out = Vec::with_capacity(vals.len());
            for r in 0..rows {
                for c in 0..cols {
                    out.push(vals[c * rows + r]);
                }
            }
            return out;
        }
        // General N-D Fortran-order -> C-order conversion.
        let n = vals.len();
        let rank = self.shape.len();
        let mut f_strides = vec![1usize; rank];
        for d in 1..rank {
            f_strides[d] = f_strides[d - 1] * self.shape[d - 1];
        }
        let mut out = Vec::with_capacity(n);
        let mut coords = vec![0usize; rank];
        for _ in 0..n {
            let mut f_idx = 0usize;
            for d in 0..rank {
                f_idx += coords[d] * f_strides[d];
            }
            out.push(vals[f_idx]);
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < self.shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        vals.clear();
        out
    }

    pub fn to_f32_vec(&self) -> Result<Vec<f32>, NpzError> {
        if self.dtype != DType::F32 {
            return Err(NpzError::DTypeMismatch {
                name: self.name.clone(),
                expected: "<f4",
                actual: self.dtype.descr(),
            });
        }
        let (chunks, _) = self.data.as_slice().as_chunks::<4>();
        let out = chunks.iter().copied().map(f32::from_le_bytes).collect();
        Ok(self.maybe_to_c_order(out))
    }

    pub fn to_f64_vec(&self) -> Result<Vec<f64>, NpzError> {
        if self.dtype != DType::F64 {
            return Err(NpzError::DTypeMismatch {
                name: self.name.clone(),
                expected: "<f8",
                actual: self.dtype.descr(),
            });
        }
        let (chunks, _) = self.data.as_slice().as_chunks::<8>();
        let out = chunks.iter().copied().map(f64::from_le_bytes).collect();
        Ok(self.maybe_to_c_order(out))
    }

    pub fn to_i16_vec(&self) -> Result<Vec<i16>, NpzError> {
        if self.dtype != DType::I16 {
            return Err(NpzError::DTypeMismatch {
                name: self.name.clone(),
                expected: "<i2",
                actual: self.dtype.descr(),
            });
        }
        let (chunks, _) = self.data.as_slice().as_chunks::<2>();
        let out = chunks.iter().copied().map(i16::from_le_bytes).collect();
        Ok(self.maybe_to_c_order(out))
    }

    pub fn to_i32_vec(&self) -> Result<Vec<i32>, NpzError> {
        if self.dtype != DType::I32 {
            return Err(NpzError::DTypeMismatch {
                name: self.name.clone(),
                expected: "<i4",
                actual: self.dtype.descr(),
            });
        }
        let (chunks, _) = self.data.as_slice().as_chunks::<4>();
        let out = chunks.iter().copied().map(i32::from_le_bytes).collect();
        Ok(self.maybe_to_c_order(out))
    }

    pub fn to_i64_vec(&self) -> Result<Vec<i64>, NpzError> {
        if self.dtype != DType::I64 {
            return Err(NpzError::DTypeMismatch {
                name: self.name.clone(),
                expected: "<i8",
                actual: self.dtype.descr(),
            });
        }
        let (chunks, _) = self.data.as_slice().as_chunks::<8>();
        let out = chunks.iter().copied().map(i64::from_le_bytes).collect();
        Ok(self.maybe_to_c_order(out))
    }

    pub fn to_u8_vec(&self) -> Result<Vec<u8>, NpzError> {
        if self.dtype != DType::U8 {
            return Err(NpzError::DTypeMismatch {
                name: self.name.clone(),
                expected: "|u1",
                actual: self.dtype.descr(),
            });
        }
        Ok(self.maybe_to_c_order(self.data.as_slice().to_vec()))
    }

    pub fn to_bool_vec(&self) -> Result<Vec<bool>, NpzError> {
        if self.dtype != DType::Bool {
            return Err(NpzError::DTypeMismatch {
                name: self.name.clone(),
                expected: "|b1",
                actual: self.dtype.descr(),
            });
        }
        Ok(self.maybe_to_c_order(self.data.as_slice().iter().map(|&b| b != 0).collect()))
    }

    /// Decode `<U*` (UTF-32 LE) or `|S*` (raw ASCII/Latin-1 bytes) into `Vec<String>`.
    /// Trailing NUL padding is stripped to match NumPy's string array semantics.
    pub fn to_strings(&self) -> Result<Vec<String>, NpzError> {
        let bytes = self.data.as_slice();
        match self.dtype {
            DType::Unicode { chars } => {
                let stride = chars * 4;
                if stride == 0 {
                    return Ok(vec![String::new(); self.len()]);
                }
                let mut out = Vec::with_capacity(self.len());
                for elem in bytes.chunks_exact(stride) {
                    let mut end = chars;
                    while end > 0 {
                        let off = (end - 1) * 4;
                        let cp = u32::from_le_bytes([
                            elem[off],
                            elem[off + 1],
                            elem[off + 2],
                            elem[off + 3],
                        ]);
                        if cp == 0 {
                            end -= 1;
                        } else {
                            break;
                        }
                    }
                    let mut s = String::with_capacity(end);
                    for i in 0..end {
                        let off = i * 4;
                        let cp = u32::from_le_bytes([
                            elem[off],
                            elem[off + 1],
                            elem[off + 2],
                            elem[off + 3],
                        ]);
                        match char::from_u32(cp) {
                            Some(ch) => s.push(ch),
                            None => s.push(char::REPLACEMENT_CHARACTER),
                        }
                    }
                    out.push(s);
                }
                Ok(out)
            }
            DType::Bytes { len } => {
                if len == 0 {
                    return Ok(vec![String::new(); self.len()]);
                }
                let mut out = Vec::with_capacity(self.len());
                for elem in bytes.chunks_exact(len) {
                    let mut end = elem.len();
                    while end > 0 && elem[end - 1] == 0 {
                        end -= 1;
                    }
                    let slice = &elem[..end];
                    let s = match std::str::from_utf8(slice) {
                        Ok(valid) => valid.to_string(),
                        Err(_) => slice.iter().map(|&b| b as char).collect(),
                    };
                    out.push(s);
                }
                Ok(out)
            }
            other => Err(NpzError::DTypeMismatch {
                name: self.name.clone(),
                expected: "<U* or |S*",
                actual: other.descr(),
            }),
        }
    }

    pub fn scalar_i32(&self) -> Result<i32, NpzError> {
        let vals = self.to_i32_vec()?;
        if vals.len() != 1 {
            return Err(NpzError::ShapeMismatch {
                name: self.name.clone(),
                detail: format!("expected 1 element, got {}", vals.len()),
            });
        }
        Ok(vals[0])
    }

    pub fn scalar_f32(&self) -> Result<f32, NpzError> {
        let vals = self.to_f32_vec()?;
        if vals.len() != 1 {
            return Err(NpzError::ShapeMismatch {
                name: self.name.clone(),
                detail: format!("expected 1 element, got {}", vals.len()),
            });
        }
        Ok(vals[0])
    }
}

#[derive(Debug)]
pub struct NpzArchive {
    arrays: BTreeMap<String, NpyArray>,
}

impl NpzArchive {
    pub fn open(path: &Path) -> Result<Self, NpzError> {
        let bytes = fs::read(path)?;
        Self::from_bytes(bytes)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, NpzError> {
        let shared: Arc<[u8]> = Arc::from(bytes.into_boxed_slice());
        Self::from_arc(shared)
    }

    pub fn from_arc(shared: Arc<[u8]>) -> Result<Self, NpzError> {
        let buf = shared.as_ref();
        let (cd_offset, cd_size, entry_count) = parse_eocd(buf)?;
        let cd_end = cd_offset
            .checked_add(cd_size)
            .ok_or_else(|| NpzError::InvalidZip("central directory offset overflow".to_string()))?;
        if cd_end > buf.len() {
            return Err(NpzError::InvalidZip(
                "central directory extends past EOF".to_string(),
            ));
        }

        let mut arrays = BTreeMap::new();
        let mut pos = cd_offset;
        for _ in 0..entry_count {
            if pos + 46 > buf.len() {
                return Err(NpzError::InvalidZip(
                    "truncated central directory entry".to_string(),
                ));
            }
            let sig = read_u32_le(buf, pos);
            if sig != CD_SIG {
                return Err(NpzError::InvalidZip(format!(
                    "bad central directory signature 0x{sig:08x} at {pos}"
                )));
            }
            let method = read_u16_le(buf, pos + 10);
            let comp_size_u32 = read_u32_le(buf, pos + 20);
            let uncomp_size_u32 = read_u32_le(buf, pos + 24);
            let fname_len = read_u16_le(buf, pos + 28) as usize;
            let extra_len = read_u16_le(buf, pos + 30) as usize;
            let comment_len = read_u16_le(buf, pos + 32) as usize;
            let lfh_offset_u32 = read_u32_le(buf, pos + 42);

            if comp_size_u32 == u32::MAX
                || uncomp_size_u32 == u32::MAX
                || lfh_offset_u32 == u32::MAX
            {
                return Err(NpzError::InvalidZip(
                    "ZIP64 archives are not supported by minimal reader".to_string(),
                ));
            }
            let name_start = pos + 46;
            let name_end = name_start + fname_len;
            let next_pos = name_end + extra_len + comment_len;
            if next_pos > buf.len() {
                return Err(NpzError::InvalidZip(
                    "central directory entry overflows buffer".to_string(),
                ));
            }
            let raw_name = std::str::from_utf8(&buf[name_start..name_end])
                .map_err(|e| NpzError::InvalidZip(format!("non-UTF8 entry name: {e}")))?;
            pos = next_pos;

            if raw_name.ends_with('/') {
                continue;
            }
            let lfh_off = lfh_offset_u32 as usize;
            if lfh_off + 30 > buf.len() {
                return Err(NpzError::InvalidZip(format!(
                    "truncated local file header for `{raw_name}`"
                )));
            }
            if read_u32_le(buf, lfh_off) != LFH_SIG {
                return Err(NpzError::InvalidZip(format!(
                    "bad local file header signature for `{raw_name}`"
                )));
            }
            let lfh_fname_len = read_u16_le(buf, lfh_off + 26) as usize;
            let lfh_extra_len = read_u16_le(buf, lfh_off + 28) as usize;
            let data_start = lfh_off + 30 + lfh_fname_len + lfh_extra_len;
            let comp_size = comp_size_u32 as usize;
            let uncomp_size = uncomp_size_u32 as usize;
            let data_end = data_start.checked_add(comp_size).ok_or_else(|| {
                NpzError::InvalidZip(format!("entry `{raw_name}` offset overflow"))
            })?;
            if data_end > buf.len() {
                return Err(NpzError::InvalidZip(format!(
                    "entry `{raw_name}` data extends past EOF"
                )));
            }

            if !raw_name.ends_with(".npy") {
                continue;
            }
            let key = raw_name
                .strip_suffix(".npy")
                .unwrap_or(raw_name)
                .to_string();

            let npy = match method {
                0 => {
                    if comp_size != uncomp_size {
                        return Err(NpzError::InvalidZip(format!(
                            "stored entry `{raw_name}` comp_size ({comp_size}) != uncomp_size ({uncomp_size})"
                        )));
                    }
                    parse_npy_shared(&key, Arc::clone(&shared), data_start, data_end)?
                }
                8 => {
                    let mut decoder = DeflateDecoder::new(&buf[data_start..data_end]);
                    let mut inflated = Vec::with_capacity(uncomp_size);
                    decoder
                        .read_to_end(&mut inflated)
                        .map_err(|source| NpzError::Deflate {
                            name: key.clone(),
                            source,
                        })?;
                    if inflated.len() != uncomp_size {
                        return Err(NpzError::InvalidZip(format!(
                            "inflated entry `{raw_name}` length {} != expected {uncomp_size}",
                            inflated.len()
                        )));
                    }
                    parse_npy_owned(&key, inflated)?
                }
                other => {
                    return Err(NpzError::UnsupportedCompression {
                        name: key,
                        method: other,
                    });
                }
            };
            arrays.insert(key, npy);
        }

        Ok(Self { arrays })
    }

    pub fn len(&self) -> usize {
        self.arrays.len()
    }

    pub fn is_empty(&self) -> bool {
        self.arrays.is_empty()
    }

    pub fn contains(&self, key: &str) -> bool {
        self.arrays.contains_key(key)
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.arrays.keys().map(String::as_str)
    }

    pub fn get(&self, key: &str) -> Option<&NpyArray> {
        self.arrays.get(key)
    }

    pub fn require(&self, key: &str) -> Result<&NpyArray, NpzError> {
        self.arrays
            .get(key)
            .ok_or_else(|| NpzError::MissingKey(key.to_string()))
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &NpyArray)> {
        self.arrays.iter().map(|(k, v)| (k.as_str(), v))
    }
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn parse_eocd(buf: &[u8]) -> Result<(usize, usize, usize), NpzError> {
    if buf.len() < 22 {
        return Err(NpzError::InvalidZip(
            "file too small to contain EOCD".to_string(),
        ));
    }
    let min_pos = buf.len().saturating_sub(22 + 65535);
    let mut pos = buf.len() - 22;
    loop {
        if read_u32_le(buf, pos) == EOCD_SIG {
            let comment_len = read_u16_le(buf, pos + 20) as usize;
            if pos + 22 + comment_len == buf.len() {
                let entry_count = read_u16_le(buf, pos + 10) as usize;
                let cd_size = read_u32_le(buf, pos + 12) as usize;
                let cd_offset = read_u32_le(buf, pos + 16) as usize;
                return Ok((cd_offset, cd_size, entry_count));
            }
        }
        if pos == min_pos {
            break;
        }
        pos -= 1;
    }
    Err(NpzError::InvalidZip(
        "EOCD record not found in ZIP archive".to_string(),
    ))
}

fn parse_npy_header(
    name: &str,
    bytes: &[u8],
) -> Result<(DType, Vec<usize>, bool, usize), NpzError> {
    if bytes.len() < 10 || &bytes[..6] != NPY_MAGIC {
        return Err(NpzError::InvalidNpy {
            name: name.to_string(),
            detail: "missing \\x93NUMPY magic".to_string(),
        });
    }
    let major = bytes[6];
    let _minor = bytes[7];
    let (header_len, header_start): (usize, usize) = match major {
        1 => (read_u16_le(bytes, 8) as usize, 10),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(NpzError::InvalidNpy {
                    name: name.to_string(),
                    detail: "truncated v2/v3 header length".to_string(),
                });
            }
            (read_u32_le(bytes, 8) as usize, 12)
        }
        other => {
            return Err(NpzError::InvalidNpy {
                name: name.to_string(),
                detail: format!("unsupported NPY format version {other}"),
            });
        }
    };
    let payload_start =
        header_start
            .checked_add(header_len)
            .ok_or_else(|| NpzError::InvalidNpy {
                name: name.to_string(),
                detail: "header length overflow".to_string(),
            })?;
    if payload_start > bytes.len() {
        return Err(NpzError::InvalidNpy {
            name: name.to_string(),
            detail: "header extends past entry end".to_string(),
        });
    }
    let header_bytes = &bytes[header_start..payload_start];
    let header_str = if major >= 3 {
        std::str::from_utf8(header_bytes).map_err(|e| NpzError::InvalidNpy {
            name: name.to_string(),
            detail: format!("invalid UTF-8 in v3 header: {e}"),
        })?
    } else {
        std::str::from_utf8(header_bytes).map_err(|e| NpzError::InvalidNpy {
            name: name.to_string(),
            detail: format!("invalid ASCII/UTF-8 in header: {e}"),
        })?
    };

    let (descr, fortran_order, shape) = parse_header_dict(name, header_str)?;
    let dtype = parse_dtype(name, &descr)?;
    let num_elems = shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| NpzError::ShapeMismatch {
            name: name.to_string(),
            detail: "element count overflow".to_string(),
        })
    })?;
    let expected_bytes =
        num_elems
            .checked_mul(dtype.itemsize())
            .ok_or_else(|| NpzError::ShapeMismatch {
                name: name.to_string(),
                detail: "byte length overflow".to_string(),
            })?;
    let actual_bytes = bytes.len() - payload_start;
    if actual_bytes != expected_bytes {
        return Err(NpzError::ShapeMismatch {
            name: name.to_string(),
            detail: format!(
                "expected {expected_bytes} bytes for shape {shape:?} dtype {}, got {actual_bytes}",
                dtype.descr()
            ),
        });
    }
    Ok((dtype, shape, fortran_order, payload_start))
}

fn parse_npy_shared(
    name: &str,
    shared: Arc<[u8]>,
    start: usize,
    end: usize,
) -> Result<NpyArray, NpzError> {
    let (dtype, shape, fortran_order, payload_rel) = parse_npy_header(name, &shared[start..end])?;
    Ok(NpyArray {
        name: name.to_string(),
        dtype,
        shape,
        fortran_order,
        data: BackingBytes::Shared {
            buf: shared,
            start: start + payload_rel,
            end,
        },
    })
}

fn parse_npy_owned(name: &str, mut inflated: Vec<u8>) -> Result<NpyArray, NpzError> {
    let (dtype, shape, fortran_order, payload_rel) = parse_npy_header(name, &inflated)?;
    let payload = inflated.split_off(payload_rel);
    Ok(NpyArray {
        name: name.to_string(),
        dtype,
        shape,
        fortran_order,
        data: BackingBytes::Owned(payload),
    })
}

fn parse_dtype(name: &str, descr: &str) -> Result<DType, NpzError> {
    match descr {
        "<f4" | "=f4" | "f4" => Ok(DType::F32),
        "<f8" | "=f8" | "f8" => Ok(DType::F64),
        "<i2" | "=i2" | "i2" => Ok(DType::I16),
        "<i4" | "=i4" | "i4" => Ok(DType::I32),
        "<i8" | "=i8" | "i8" => Ok(DType::I64),
        "<u1" | "|u1" | "=u1" | "u1" => Ok(DType::U8),
        "|b1" | "=b1" | "b1" | "?" => Ok(DType::Bool),
        _ => {
            if let Some(rest) = descr
                .strip_prefix("<U")
                .or_else(|| descr.strip_prefix("=U"))
                .or_else(|| descr.strip_prefix('U'))
            {
                let chars = rest
                    .parse::<usize>()
                    .map_err(|_| NpzError::UnsupportedDType {
                        name: name.to_string(),
                        dtype: descr.to_string(),
                    })?;
                return Ok(DType::Unicode { chars });
            }
            if let Some(rest) = descr
                .strip_prefix("|S")
                .or_else(|| descr.strip_prefix("=S"))
                .or_else(|| descr.strip_prefix('S'))
            {
                let len = rest
                    .parse::<usize>()
                    .map_err(|_| NpzError::UnsupportedDType {
                        name: name.to_string(),
                        dtype: descr.to_string(),
                    })?;
                return Ok(DType::Bytes { len });
            }
            Err(NpzError::UnsupportedDType {
                name: name.to_string(),
                dtype: descr.to_string(),
            })
        }
    }
}

fn parse_header_dict(name: &str, header: &str) -> Result<(String, bool, Vec<usize>), NpzError> {
    let err = |msg: &str| NpzError::InvalidNpy {
        name: name.to_string(),
        detail: msg.to_string(),
    };
    let s = header.trim();
    let inner = s
        .strip_prefix('{')
        .and_then(|x| x.strip_suffix('}'))
        .ok_or_else(|| err("header is not a Python dict"))?;

    let mut descr: Option<String> = None;
    let mut fortran_order: Option<bool> = None;
    let mut shape: Option<Vec<usize>> = None;

    let bytes = inner.as_bytes();
    let mut i = 0;
    let skip_ws = |idx: &mut usize| {
        while *idx < bytes.len() && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };

    while i < bytes.len() {
        skip_ws(&mut i);
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b',' {
            i += 1;
            continue;
        }
        let key = parse_py_str(inner, &mut i).map_err(|_| err("invalid dict key"))?;
        skip_ws(&mut i);
        if i >= bytes.len() || bytes[i] != b':' {
            return Err(err("expected `:` after dict key"));
        }
        i += 1;
        skip_ws(&mut i);
        match key.as_str() {
            "descr" => {
                let val = parse_py_str(inner, &mut i).map_err(|_| err("invalid descr value"))?;
                descr = Some(val);
            }
            "fortran_order" => {
                if inner[i..].starts_with("True") {
                    fortran_order = Some(true);
                    i += 4;
                } else if inner[i..].starts_with("False") {
                    fortran_order = Some(false);
                    i += 5;
                } else {
                    return Err(err("invalid fortran_order boolean"));
                }
            }
            "shape" => {
                if i >= bytes.len() || bytes[i] != b'(' {
                    return Err(err("shape must start with `(`"));
                }
                i += 1;
                let mut dims = Vec::new();
                loop {
                    skip_ws(&mut i);
                    if i >= bytes.len() {
                        return Err(err("unterminated shape tuple"));
                    }
                    if bytes[i] == b')' {
                        i += 1;
                        break;
                    }
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == start {
                        return Err(err("expected integer in shape tuple"));
                    }
                    let dim = inner[start..i]
                        .parse::<usize>()
                        .map_err(|_| err("shape dimension overflow"))?;
                    dims.push(dim);
                    skip_ws(&mut i);
                    if i < bytes.len() && bytes[i] == b',' {
                        i += 1;
                    } else if i < bytes.len() && bytes[i] == b')' {
                        i += 1;
                        break;
                    } else {
                        return Err(err("expected `,` or `)` in shape tuple"));
                    }
                }
                shape = Some(dims);
            }
            other => {
                return Err(err(&format!("unexpected header key `{other}`")));
            }
        }
    }

    Ok((
        descr.ok_or_else(|| err("missing `descr`"))?,
        fortran_order.ok_or_else(|| err("missing `fortran_order`"))?,
        shape.ok_or_else(|| err("missing `shape`"))?,
    ))
}

fn parse_py_str(s: &str, idx: &mut usize) -> Result<String, ()> {
    let bytes = s.as_bytes();
    if *idx >= bytes.len() {
        return Err(());
    }
    let quote = bytes[*idx];
    if quote != b'\'' && quote != b'"' {
        return Err(());
    }
    *idx += 1;
    let start = *idx;
    while *idx < bytes.len() && bytes[*idx] != quote {
        if bytes[*idx] == b'\\' {
            *idx += 1;
        }
        *idx += 1;
    }
    if *idx >= bytes.len() {
        return Err(());
    }
    let out = s[start..*idx].to_string();
    *idx += 1;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_npy_v1(descr: &str, shape: &[usize], payload: &[u8]) -> Vec<u8> {
        let shape_str = match shape.len() {
            0 => "()".to_string(),
            1 => format!("({},)", shape[0]),
            _ => format!(
                "({})",
                shape
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        let mut dict =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(' ');
        }
        dict.push('\n');
        let mut out = Vec::with_capacity(10 + dict.len() + payload.len());
        out.extend_from_slice(NPY_MAGIC);
        out.push(1);
        out.push(0);
        out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn build_npy_v2(descr: &str, shape: &[usize], payload: &[u8]) -> Vec<u8> {
        let shape_str = format!(
            "({})",
            shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
        let mut dict =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
        while (12 + dict.len() + 1) % 64 != 0 {
            dict.push(' ');
        }
        dict.push('\n');
        let mut out = Vec::with_capacity(12 + dict.len() + payload.len());
        out.extend_from_slice(NPY_MAGIC);
        out.push(2);
        out.push(0);
        out.extend_from_slice(&(dict.len() as u32).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        let mut cd = Vec::new();
        for (name, data) in entries {
            let lfh_off = body.len() as u32;
            let nb = name.as_bytes();
            let sz = data.len() as u32;
            body.extend_from_slice(&LFH_SIG.to_le_bytes());
            body.extend_from_slice(&20u16.to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes()); // store
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(&0u32.to_le_bytes()); // crc unused
            body.extend_from_slice(&sz.to_le_bytes());
            body.extend_from_slice(&sz.to_le_bytes());
            body.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(nb);
            body.extend_from_slice(data);

            cd.extend_from_slice(&CD_SIG.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&lfh_off.to_le_bytes());
            cd.extend_from_slice(nb);
        }
        let cd_off = body.len() as u32;
        let cd_sz = cd.len() as u32;
        body.extend_from_slice(&cd);
        body.extend_from_slice(&EOCD_SIG.to_le_bytes());
        body.extend_from_slice(&0u16.to_le_bytes());
        body.extend_from_slice(&0u16.to_le_bytes());
        body.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        body.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        body.extend_from_slice(&cd_sz.to_le_bytes());
        body.extend_from_slice(&cd_off.to_le_bytes());
        body.extend_from_slice(&0u16.to_le_bytes());
        body
    }

    #[test]
    fn roundtrip_all_dtypes_and_zero_copy() {
        let f32_bytes: Vec<u8> = [1.5f32, -2.25f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let f64_bytes: Vec<u8> = [3.125f64].into_iter().flat_map(f64::to_le_bytes).collect();
        let i16_bytes: Vec<u8> = [-1i16, 42i16]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let i32_bytes: Vec<u8> = [7i32].into_iter().flat_map(i32::to_le_bytes).collect();
        let i64_bytes: Vec<u8> = [-9999999999i64]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        let u8_bytes = vec![0u8, 128u8, 255u8];
        let b1_bytes = vec![0u8, 1u8, 2u8];
        // <U3: "ab\0", "中\0\0"
        let mut u3_bytes = Vec::new();
        for cp in [b'a' as u32, b'b' as u32, 0, '中' as u32, 0, 0] {
            u3_bytes.extend_from_slice(&cp.to_le_bytes());
        }
        // |S4: "hi\0\0", "rust"
        let s4_bytes = b"hi\0\0rust".to_vec();

        let n_f32 = build_npy_v1("<f4", &[2], &f32_bytes);
        let n_f64 = build_npy_v2("<f8", &[1], &f64_bytes);
        let n_i16 = build_npy_v1("<i2", &[2], &i16_bytes);
        let n_i32 = build_npy_v1("<i4", &[1], &i32_bytes);
        let n_i64 = build_npy_v1("<i8", &[1], &i64_bytes);
        let n_u8 = build_npy_v1("|u1", &[3], &u8_bytes);
        let n_b1 = build_npy_v1("|b1", &[3], &b1_bytes);
        let n_u3 = build_npy_v1("<U3", &[2], &u3_bytes);
        let n_s4 = build_npy_v1("|S4", &[2], &s4_bytes);

        let zip = build_stored_zip(&[
            ("a_f32.npy", &n_f32),
            ("b_f64.npy", &n_f64),
            ("c_i16.npy", &n_i16),
            ("d_i32.npy", &n_i32),
            ("e_i64.npy", &n_i64),
            ("f_u8.npy", &n_u8),
            ("g_b1.npy", &n_b1),
            ("h_u3.npy", &n_u3),
            ("i_s4.npy", &n_s4),
        ]);
        let arc = NpzArchive::from_bytes(zip).expect("parse npz");
        assert_eq!(arc.len(), 9);
        assert!(arc.require("a_f32").unwrap().is_zero_copy());
        assert_eq!(
            arc.require("a_f32").unwrap().to_f32_vec().unwrap(),
            vec![1.5, -2.25]
        );
        assert_eq!(
            arc.require("b_f64").unwrap().to_f64_vec().unwrap(),
            vec![3.125]
        );
        assert_eq!(
            arc.require("c_i16").unwrap().to_i16_vec().unwrap(),
            vec![-1, 42]
        );
        assert_eq!(arc.require("d_i32").unwrap().to_i32_vec().unwrap(), vec![7]);
        assert_eq!(
            arc.require("e_i64").unwrap().to_i64_vec().unwrap(),
            vec![-9999999999]
        );
        assert_eq!(
            arc.require("f_u8").unwrap().to_u8_vec().unwrap(),
            vec![0, 128, 255]
        );
        assert_eq!(
            arc.require("g_b1").unwrap().to_bool_vec().unwrap(),
            vec![false, true, true]
        );
        assert_eq!(
            arc.require("h_u3").unwrap().to_strings().unwrap(),
            vec!["ab", "中"]
        );
        assert_eq!(
            arc.require("i_s4").unwrap().to_strings().unwrap(),
            vec!["hi", "rust"]
        );
    }

    #[test]
    fn loads_real_arbiter_bundle_all_119_keys() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let npz_path =
            manifest_dir.join("../../../src/paperforge_ocr/arbiter/models/ocr_arbiter_heads.npz");
        if !npz_path.is_file() {
            return;
        }
        let arc = NpzArchive::open(&npz_path).expect("load ocr_arbiter_heads.npz");
        assert_eq!(arc.len(), 119);
        let vocab = arc
            .require("seam1_vocab_terms")
            .unwrap()
            .to_strings()
            .unwrap();
        assert_eq!(vocab.len(), 2000);
        let mc_vocab = arc
            .require("seam1_mc_vocab_terms")
            .unwrap()
            .to_strings()
            .unwrap();
        assert_eq!(mc_vocab.len(), 1200);
    }
}
