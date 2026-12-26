//! Dynamic ONNX Runtime C API MobileNetV3-Small backbone + PIL-exact bilinear resize.
//!
//! - Zero C++ build scripts and zero static-link bloat: loads `onnxruntime.dll` /
//!   `libonnxruntime.so` / `libonnxruntime.dylib` dynamically via `libloading`
//!   (`OrtGetApiBase` -> `GetApi`).
//! - Search order: explicit `ort_lib` -> `PAPERFORGE_ORT_LIB` -> exe sibling -> system lib name.
//! - Implements PIL `Image.Resampling.BILINEAR`-compatible separable resize (22-bit
//!   fixed-point weights matching Pillow `Resampling.c`) + fused RGB->CHW ImageNet norm.
//! - Configurable LRU page feature-map cache (default 128 pages ~= 9.4 MB, 8x Python's 16).

use std::collections::{HashMap, VecDeque};
use std::env;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;

use libloading::{Library, Symbol};
use serde::Serialize;
use thiserror::Error;

pub const BACKBONE_INPUT_H: usize = 512;
pub const BACKBONE_INPUT_W: usize = 384;
pub const BACKBONE_CHANNELS: usize = 96;
pub const BACKBONE_FEAT_H: usize = 16;
pub const BACKBONE_FEAT_W: usize = 12;
pub const DEFAULT_MAX_CACHED_PAGES: usize = 128;

pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

const DEFAULT_INPUT_NAME: &str = "image";
const DEFAULT_OUTPUT_NAME: &str = "feat";

// ORT C API enum constants verified against `onnxruntime_c_api.h`.
const ORT_LOGGING_LEVEL_WARNING: c_int = 2;
const ORT_ENABLE_ALL: c_int = 99;
const ORT_ARENA_ALLOCATOR: c_int = 1;
const ORT_MEM_TYPE_DEFAULT: c_int = 0;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;

// Exact `struct OrtApi` function-pointer slot indices (frozen since ORT 1.0, verified on v1.18.1).
const SLOT_GET_ERROR_MESSAGE: usize = 2;
const SLOT_CREATE_ENV: usize = 3;
const SLOT_CREATE_SESSION: usize = 7;
const SLOT_CREATE_SESSION_FROM_ARRAY: usize = 8;
const SLOT_RUN: usize = 9;
const SLOT_CREATE_SESSION_OPTIONS: usize = 10;
const SLOT_SET_GRAPH_OPT_LEVEL: usize = 23;
const SLOT_SET_INTRA_OP_THREADS: usize = 24;
const SLOT_SET_INTER_OP_THREADS: usize = 25;
const SLOT_SESSION_GET_INPUT_TYPE_INFO: usize = 33;
const SLOT_CREATE_TENSOR_WITH_DATA: usize = 49;
const SLOT_GET_TENSOR_MUTABLE_DATA: usize = 51;
const SLOT_CAST_TYPE_INFO_TO_TENSOR_INFO: usize = 55;
const SLOT_GET_DIMENSIONS_COUNT: usize = 61;
const SLOT_GET_DIMENSIONS: usize = 62;
const SLOT_GET_TENSOR_ELEMENT_COUNT: usize = 64;
const SLOT_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
const SLOT_CREATE_CPU_MEMORY_INFO: usize = 69;
const SLOT_RELEASE_ENV: usize = 92;
const SLOT_RELEASE_STATUS: usize = 93;
const SLOT_RELEASE_MEMORY_INFO: usize = 94;
const SLOT_RELEASE_SESSION: usize = 95;
const SLOT_RELEASE_VALUE: usize = 96;
const SLOT_RELEASE_TYPE_INFO: usize = 98;
const SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO: usize = 99;
const SLOT_RELEASE_SESSION_OPTIONS: usize = 100;

const PRECISION_BITS: i32 = 22;
const PRECISION_SCALE: f64 = (1i64 << PRECISION_BITS) as f64;
const PRECISION_HALF: i64 = 1i64 << (PRECISION_BITS - 1);

#[cfg(windows)]
type OrtChar = u16;
#[cfg(not(windows))]
type OrtChar = c_char;

#[repr(C)]
struct OrtApiBase {
    get_api: unsafe extern "system" fn(version: u32) -> *const *const c_void,
    get_version_string: unsafe extern "system" fn() -> *const c_char,
}

#[derive(Debug, Error)]
pub enum BackboneError {
    #[error("ONNX Runtime library could not be located")]
    OrtNotFound,
    #[error("failed to load ONNX Runtime library `{path}`: {detail}")]
    OrtLoad { path: String, detail: String },
    #[error("ONNX Runtime error in {stage}: {message}")]
    OrtCall {
        stage: &'static str,
        message: String,
    },
    #[error("model file not found: {0}")]
    ModelNotFound(String),
    #[error("invalid RGB image buffer: {0}")]
    InvalidImage(String),
    #[error("unexpected model output shape/size: expected {expected} floats, got {actual}")]
    UnexpectedOutput { expected: usize, actual: usize },
}

#[derive(Debug, Clone, Serialize)]
pub struct OrtLibInfo {
    pub path: String,
    pub version: String,
}

#[derive(Debug, Clone)]
pub struct OnnxOptions {
    pub ort_lib_path: Option<PathBuf>,
    pub intra_op_threads: Option<i32>,
    pub max_cached_pages: usize,
    pub input_name: String,
    pub output_name: String,
}

impl Default for OnnxOptions {
    fn default() -> Self {
        Self {
            ort_lib_path: None,
            intra_op_threads: None,
            max_cached_pages: DEFAULT_MAX_CACHED_PAGES,
            input_name: DEFAULT_INPUT_NAME.to_string(),
            output_name: DEFAULT_OUTPUT_NAME.to_string(),
        }
    }
}

/// Contiguous spatial feature map `[channels, feat_h, feat_w]` (default `[96, 16, 12]`).
#[derive(Debug, Clone)]
pub struct FeatureMap {
    pub channels: usize,
    pub feat_h: usize,
    pub feat_w: usize,
    pub data: Vec<f32>,
}

impl FeatureMap {
    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

fn platform_lib_name() -> &'static str {
    if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

/// Search order: explicit `ort_lib` -> `PAPERFORGE_ORT_LIB` -> exe sibling -> system lib name.
pub fn resolve_ort_library_path(explicit_lib: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit_lib {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        return None;
    }
    if let Ok(env_p) = env::var("PAPERFORGE_ORT_LIB") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
            return None;
        }
    }
    let lib_name = platform_lib_name();
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join(lib_name);
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    Some(PathBuf::from(lib_name))
}

unsafe fn load_ort_library(path: &Path) -> Result<Library, libloading::Error> {
    #[cfg(windows)]
    {
        use libloading::os::windows::Library as WinLibrary;
        // LOAD_WITH_ALTERED_SEARCH_PATH (0x08) ensures sibling provider DLLs resolve from ORT dir.
        let win_lib = if path.is_absolute() {
            WinLibrary::load_with_flags(path, 0x0000_0008)?
        } else {
            WinLibrary::new(path)?
        };
        Ok(win_lib.into())
    }
    #[cfg(not(windows))]
    {
        Library::new(path)
    }
}

struct OrtApiFns {
    _library: Library,
    version: String,
    path: String,
    table: *const *const c_void,
}

// SAFETY: OrtApi function pointer table is immutable for the lifetime of `_library`.
unsafe impl Send for OrtApiFns {}
unsafe impl Sync for OrtApiFns {}

impl OrtApiFns {
    fn load(explicit_lib: Option<&Path>) -> Result<Self, BackboneError> {
        let lib_path = resolve_ort_library_path(explicit_lib).ok_or(BackboneError::OrtNotFound)?;
        let path_str = lib_path.display().to_string();
        let library =
            unsafe { load_ort_library(&lib_path) }.map_err(|e| BackboneError::OrtLoad {
                path: path_str.clone(),
                detail: e.to_string(),
            })?;
        let get_base: Symbol<unsafe extern "system" fn() -> *const OrtApiBase> =
            unsafe { library.get(b"OrtGetApiBase\0") }.map_err(|e| BackboneError::OrtLoad {
                path: path_str.clone(),
                detail: format!("missing OrtGetApiBase: {e}"),
            })?;
        let base_ptr = unsafe { get_base() };
        if base_ptr.is_null() {
            return Err(BackboneError::OrtLoad {
                path: path_str,
                detail: "OrtGetApiBase() returned null".to_string(),
            });
        }
        let base = unsafe { &*base_ptr };
        let version_ptr = unsafe { (base.get_version_string)() };
        let version = if version_ptr.is_null() {
            "unknown".to_string()
        } else {
            unsafe { CStr::from_ptr(version_ptr) }
                .to_string_lossy()
                .into_owned()
        };

        // Slots 0..100 are ABI-frozen since ORT 1.0; probe conservative API versions.
        let mut table = ptr::null();
        for &req_ver in &[14u32, 11, 10, 1] {
            let p = unsafe { (base.get_api)(req_ver) };
            if !p.is_null() {
                table = p;
                break;
            }
        }
        if table.is_null() {
            return Err(BackboneError::OrtLoad {
                path: path_str,
                detail: "GetApi returned null for versions 14/11/10/1".to_string(),
            });
        }

        Ok(Self {
            _library: library,
            version,
            path: path_str,
            table,
        })
    }

    #[inline]
    unsafe fn slot<T: Copy>(&self, idx: usize) -> T {
        let ptr = *self.table.add(idx);
        std::mem::transmute_copy::<*const c_void, T>(&ptr)
    }

    unsafe fn check_status(
        &self,
        status: *mut c_void,
        stage: &'static str,
    ) -> Result<(), BackboneError> {
        if status.is_null() {
            return Ok(());
        }
        let get_msg: unsafe extern "system" fn(*const c_void) -> *const c_char =
            self.slot(SLOT_GET_ERROR_MESSAGE);
        let release: unsafe extern "system" fn(*mut c_void) = self.slot(SLOT_RELEASE_STATUS);
        let msg_ptr = get_msg(status);
        let msg = if msg_ptr.is_null() {
            "unknown ORT error".to_string()
        } else {
            CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
        };
        release(status);
        Err(BackboneError::OrtCall {
            stage,
            message: msg,
        })
    }
}

/// Probe whether ONNX Runtime can be loaded and return its path & version string.
pub fn probe_ort_library(explicit_lib: Option<&Path>) -> Option<OrtLibInfo> {
    let api = OrtApiFns::load(explicit_lib).ok()?;
    Some(OrtLibInfo {
        path: api.path,
        version: api.version,
    })
}

#[cfg(windows)]
fn to_ort_path(path: &Path) -> Result<Vec<OrtChar>, BackboneError> {
    use std::os::windows::ffi::OsStrExt;
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    wide.push(0);
    Ok(wide)
}

#[cfg(not(windows))]
fn to_ort_path(path: &Path) -> Result<Vec<OrtChar>, BackboneError> {
    let cs =
        CString::new(path.to_string_lossy().as_bytes()).map_err(|e| BackboneError::OrtCall {
            stage: "model_path",
            message: e.to_string(),
        })?;
    Ok(cs
        .into_bytes_with_nul()
        .into_iter()
        .map(|b| b as c_char)
        .collect())
}

struct PageFeatureCache {
    capacity: usize,
    map: HashMap<usize, FeatureMap>,
    order: VecDeque<usize>,
}

impl PageFeatureCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, page: usize) -> Option<&FeatureMap> {
        if !self.map.contains_key(&page) {
            return None;
        }
        if let Some(pos) = self.order.iter().position(|&p| p == page) {
            self.order.remove(pos);
        }
        self.order.push_back(page);
        self.map.get(&page)
    }

    fn insert(&mut self, page: usize, feat: FeatureMap) {
        if self.capacity == 0 {
            return;
        }
        if let Some(pos) = self.order.iter().position(|&p| p == page) {
            self.order.remove(pos);
        }
        self.map.insert(page, feat);
        self.order.push_back(page);
        while self.order.len() > self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.map.remove(&evicted);
            }
        }
    }

    fn len(&self) -> usize {
        self.map.len()
    }
}

/// Dynamic ONNX Runtime session for `mobilenetv3_small_s16.onnx` with LRU feature-map cache.
pub struct OnnxBackbone {
    api: OrtApiFns,
    env: *mut c_void,
    session: *mut c_void,
    mem_info: *mut c_void,
    input_name: CString,
    output_name: CString,
    supports_dynamic_batch: bool,
    cache: PageFeatureCache,
}

// SAFETY: ORT `OrtSession::Run` and `OrtEnv` are thread-safe for concurrent inference;
// `&mut self` methods serialize cache access.
unsafe impl Send for OnnxBackbone {}

impl Drop for OnnxBackbone {
    fn drop(&mut self) {
        unsafe {
            let rel_mem: unsafe extern "system" fn(*mut c_void) =
                self.api.slot(SLOT_RELEASE_MEMORY_INFO);
            let rel_sess: unsafe extern "system" fn(*mut c_void) =
                self.api.slot(SLOT_RELEASE_SESSION);
            let rel_env: unsafe extern "system" fn(*mut c_void) = self.api.slot(SLOT_RELEASE_ENV);
            if !self.mem_info.is_null() {
                rel_mem(self.mem_info);
            }
            if !self.session.is_null() {
                rel_sess(self.session);
            }
            if !self.env.is_null() {
                rel_env(self.env);
            }
        }
    }
}

enum OnnxModelSource<'a> {
    Path(&'a Path),
    Bytes(&'a [u8]),
}

impl OnnxBackbone {
    pub fn load(model_path: &Path, opts: OnnxOptions) -> Result<Self, BackboneError> {
        if !model_path.is_file() {
            return Err(BackboneError::ModelNotFound(
                model_path.display().to_string(),
            ));
        }
        Self::load_source(OnnxModelSource::Path(model_path), opts)
    }

    /// Load an ONNX model directly from in-memory bytes via ORT `CreateSessionFromArray` (zero disk I/O).
    pub fn load_from_memory(model_bytes: &[u8], opts: OnnxOptions) -> Result<Self, BackboneError> {
        if model_bytes.is_empty() {
            return Err(BackboneError::ModelNotFound(
                "<in-memory ONNX buffer is empty>".to_string(),
            ));
        }
        Self::load_source(OnnxModelSource::Bytes(model_bytes), opts)
    }

    /// Load the compile-time embedded MobileNetV3-Small visual backbone directly from memory.
    pub fn load_embedded(opts: OnnxOptions) -> Result<Self, BackboneError> {
        Self::load_from_memory(crate::EMBEDDED_ARBITER_BACKBONE_ONNX, opts)
    }

    fn load_source(source: OnnxModelSource<'_>, opts: OnnxOptions) -> Result<Self, BackboneError> {
        let api = OrtApiFns::load(opts.ort_lib_path.as_deref())?;
        let input_name =
            CString::new(opts.input_name.as_str()).map_err(|e| BackboneError::OrtCall {
                stage: "input_name",
                message: e.to_string(),
            })?;
        let output_name =
            CString::new(opts.output_name.as_str()).map_err(|e| BackboneError::OrtCall {
                stage: "output_name",
                message: e.to_string(),
            })?;

        let log_id = CString::new("paperforge-ocr-rs").unwrap();
        let mut env: *mut c_void = ptr::null_mut();
        let mut sess_opts: *mut c_void = ptr::null_mut();
        let mut session: *mut c_void = ptr::null_mut();
        let mut mem_info: *mut c_void = ptr::null_mut();

        unsafe {
            let create_env: unsafe extern "system" fn(
                c_int,
                *const c_char,
                *mut *mut c_void,
            ) -> *mut c_void = api.slot(SLOT_CREATE_ENV);
            api.check_status(
                create_env(ORT_LOGGING_LEVEL_WARNING, log_id.as_ptr(), &mut env),
                "CreateEnv",
            )?;

            let rel_env: unsafe extern "system" fn(*mut c_void) = api.slot(SLOT_RELEASE_ENV);
            let create_so: unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void =
                api.slot(SLOT_CREATE_SESSION_OPTIONS);
            if let Err(e) = api.check_status(create_so(&mut sess_opts), "CreateSessionOptions") {
                rel_env(env);
                return Err(e);
            }
            let rel_so: unsafe extern "system" fn(*mut c_void) =
                api.slot(SLOT_RELEASE_SESSION_OPTIONS);

            let intra = opts.intra_op_threads.unwrap_or_else(|| {
                let cpus = std::thread::available_parallelism()
                    .map(|n| n.get() as i32)
                    .unwrap_or(2);
                (cpus / 2).clamp(1, 4)
            });
            let set_intra: unsafe extern "system" fn(*mut c_void, c_int) -> *mut c_void =
                api.slot(SLOT_SET_INTRA_OP_THREADS);
            let set_inter: unsafe extern "system" fn(*mut c_void, c_int) -> *mut c_void =
                api.slot(SLOT_SET_INTER_OP_THREADS);
            let set_opt: unsafe extern "system" fn(*mut c_void, c_int) -> *mut c_void =
                api.slot(SLOT_SET_GRAPH_OPT_LEVEL);

            if let Err(e) = api
                .check_status(set_intra(sess_opts, intra), "SetIntraOpNumThreads")
                .and_then(|_| api.check_status(set_inter(sess_opts, 1), "SetInterOpNumThreads"))
                .and_then(|_| {
                    api.check_status(
                        set_opt(sess_opts, ORT_ENABLE_ALL),
                        "SetSessionGraphOptimizationLevel",
                    )
                })
            {
                rel_so(sess_opts);
                rel_env(env);
                return Err(e);
            }

            let create_res = match source {
                OnnxModelSource::Path(model_path) => {
                    let model_path_os = to_ort_path(model_path)?;
                    let create_sess: unsafe extern "system" fn(
                        *const c_void,
                        *const OrtChar,
                        *const c_void,
                        *mut *mut c_void,
                    ) -> *mut c_void = api.slot(SLOT_CREATE_SESSION);
                    api.check_status(
                        create_sess(env, model_path_os.as_ptr(), sess_opts, &mut session),
                        "CreateSession",
                    )
                }
                OnnxModelSource::Bytes(model_bytes) => {
                    let create_sess_mem: unsafe extern "system" fn(
                        *const c_void,
                        *const c_void,
                        usize,
                        *const c_void,
                        *mut *mut c_void,
                    )
                        -> *mut c_void = api.slot(SLOT_CREATE_SESSION_FROM_ARRAY);
                    api.check_status(
                        create_sess_mem(
                            env,
                            model_bytes.as_ptr().cast::<c_void>(),
                            model_bytes.len(),
                            sess_opts,
                            &mut session,
                        ),
                        "CreateSessionFromArray",
                    )
                }
            };
            if let Err(e) = create_res {
                rel_so(sess_opts);
                rel_env(env);
                return Err(e);
            }
            rel_so(sess_opts);

            let create_cpu_mem: unsafe extern "system" fn(
                c_int,
                c_int,
                *mut *mut c_void,
            ) -> *mut c_void = api.slot(SLOT_CREATE_CPU_MEMORY_INFO);
            if let Err(e) = api.check_status(
                create_cpu_mem(ORT_ARENA_ALLOCATOR, ORT_MEM_TYPE_DEFAULT, &mut mem_info),
                "CreateCpuMemoryInfo",
            ) {
                let rel_sess: unsafe extern "system" fn(*mut c_void) =
                    api.slot(SLOT_RELEASE_SESSION);
                rel_sess(session);
                rel_env(env);
                return Err(e);
            }

            let supports_dynamic_batch = probe_dynamic_batch(&api, session);

            Ok(Self {
                api,
                env,
                session,
                mem_info,
                input_name,
                output_name,
                supports_dynamic_batch,
                cache: PageFeatureCache::new(opts.max_cached_pages),
            })
        }
    }

    pub fn ort_version(&self) -> &str {
        &self.api.version
    }

    pub fn ort_path(&self) -> &str {
        &self.api.path
    }

    pub fn supports_dynamic_batch(&self) -> bool {
        self.supports_dynamic_batch
    }

    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    pub fn cache_capacity(&self) -> usize {
        self.cache.capacity
    }

    pub fn cached_feature_map(&mut self, page: usize) -> Option<&FeatureMap> {
        self.cache.get(page)
    }

    pub fn cache_feature_map(&mut self, page: usize, feat: FeatureMap) {
        self.cache.insert(page, feat);
    }

    /// Run batched inference on a contiguous `[batch, 3, 512, 384]` `f32` CHW tensor.
    /// Automatically dispatches native dynamic batch if supported by the ONNX graph,
    /// otherwise slices `batch_size=1` chunks sequentially with zero extra input copies.
    pub fn run_chw_batch(
        &self,
        chw_batch: &[f32],
        batch: usize,
        chunk_size: usize,
    ) -> Result<Vec<FeatureMap>, BackboneError> {
        if batch == 0 {
            return Ok(Vec::new());
        }
        let per_img = 3 * BACKBONE_INPUT_H * BACKBONE_INPUT_W;
        if chw_batch.len() != batch * per_img {
            return Err(BackboneError::InvalidImage(format!(
                "expected {} floats for batch={batch}, got {}",
                batch * per_img,
                chw_batch.len()
            )));
        }

        let effective_chunk = if self.supports_dynamic_batch {
            chunk_size.max(1)
        } else {
            1
        };

        let mut results = Vec::with_capacity(batch);
        let mut start = 0;
        while start < batch {
            let end = (start + effective_chunk).min(batch);
            let sub_batch = end - start;
            let slice = &chw_batch[start * per_img..end * per_img];
            let chunk_feats = self.run_single_call(slice, sub_batch)?;
            results.extend(chunk_feats);
            start = end;
        }
        Ok(results)
    }

    fn run_single_call(
        &self,
        chw_slice: &[f32],
        batch: usize,
    ) -> Result<Vec<FeatureMap>, BackboneError> {
        let shape: [i64; 4] = [
            batch as i64,
            3,
            BACKBONE_INPUT_H as i64,
            BACKBONE_INPUT_W as i64,
        ];
        let byte_len = std::mem::size_of_val(chw_slice);
        let mut input_val: *mut c_void = ptr::null_mut();
        let mut output_val: *mut c_void = ptr::null_mut();

        unsafe {
            let create_tensor: unsafe extern "system" fn(
                *const c_void,
                *mut c_void,
                usize,
                *const i64,
                usize,
                c_int,
                *mut *mut c_void,
            ) -> *mut c_void = self.api.slot(SLOT_CREATE_TENSOR_WITH_DATA);
            let rel_val: unsafe extern "system" fn(*mut c_void) = self.api.slot(SLOT_RELEASE_VALUE);

            self.api.check_status(
                create_tensor(
                    self.mem_info,
                    chw_slice.as_ptr() as *mut c_void,
                    byte_len,
                    shape.as_ptr(),
                    shape.len(),
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    &mut input_val,
                ),
                "CreateTensorWithDataAsOrtValue",
            )?;

            let in_names = [self.input_name.as_ptr()];
            let out_names = [self.output_name.as_ptr()];
            let in_vals = [input_val as *const c_void];
            let mut out_vals = [output_val];

            let run_fn: unsafe extern "system" fn(
                *mut c_void,
                *const c_void,
                *const *const c_char,
                *const *const c_void,
                usize,
                *const *const c_char,
                usize,
                *mut *mut c_void,
            ) -> *mut c_void = self.api.slot(SLOT_RUN);

            let run_res = self.api.check_status(
                run_fn(
                    self.session,
                    ptr::null(),
                    in_names.as_ptr(),
                    in_vals.as_ptr(),
                    1,
                    out_names.as_ptr(),
                    1,
                    out_vals.as_mut_ptr(),
                ),
                "Run",
            );
            rel_val(input_val);
            run_res?;
            output_val = out_vals[0];

            let extract_res = (|| -> Result<Vec<FeatureMap>, BackboneError> {
                let get_ts: unsafe extern "system" fn(
                    *const c_void,
                    *mut *mut c_void,
                ) -> *mut c_void = self.api.slot(SLOT_GET_TENSOR_TYPE_AND_SHAPE);
                let rel_ts: unsafe extern "system" fn(*mut c_void) =
                    self.api.slot(SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO);
                let get_elem_count: unsafe extern "system" fn(
                    *const c_void,
                    *mut usize,
                ) -> *mut c_void = self.api.slot(SLOT_GET_TENSOR_ELEMENT_COUNT);
                let get_dim_cnt: unsafe extern "system" fn(
                    *const c_void,
                    *mut usize,
                ) -> *mut c_void = self.api.slot(SLOT_GET_DIMENSIONS_COUNT);
                let get_dims: unsafe extern "system" fn(
                    *const c_void,
                    *mut i64,
                    usize,
                ) -> *mut c_void = self.api.slot(SLOT_GET_DIMENSIONS);
                let get_data: unsafe extern "system" fn(
                    *mut c_void,
                    *mut *mut c_void,
                ) -> *mut c_void = self.api.slot(SLOT_GET_TENSOR_MUTABLE_DATA);

                let mut ts_info: *mut c_void = ptr::null_mut();
                self.api
                    .check_status(get_ts(output_val, &mut ts_info), "GetTensorTypeAndShape")?;

                let meta_res = (|| -> Result<(usize, usize, usize, usize), BackboneError> {
                    let mut elem_cnt = 0usize;
                    self.api.check_status(
                        get_elem_count(ts_info, &mut elem_cnt),
                        "GetTensorShapeElementCount",
                    )?;
                    let mut ndims = 0usize;
                    self.api
                        .check_status(get_dim_cnt(ts_info, &mut ndims), "GetDimensionsCount")?;
                    let mut dims = vec![0i64; ndims];
                    self.api.check_status(
                        get_dims(ts_info, dims.as_mut_ptr(), ndims),
                        "GetDimensions",
                    )?;
                    let (c, fh, fw) = if dims.len() == 4 {
                        (
                            dims[1].max(0) as usize,
                            dims[2].max(0) as usize,
                            dims[3].max(0) as usize,
                        )
                    } else {
                        (BACKBONE_CHANNELS, BACKBONE_FEAT_H, BACKBONE_FEAT_W)
                    };
                    let expected = batch * c * fh * fw;
                    if elem_cnt != expected {
                        return Err(BackboneError::UnexpectedOutput {
                            expected,
                            actual: elem_cnt,
                        });
                    }
                    Ok((c, fh, fw, elem_cnt))
                })();
                rel_ts(ts_info);
                let (c, fh, fw, elem_cnt) = meta_res?;

                let mut data_ptr: *mut c_void = ptr::null_mut();
                self.api
                    .check_status(get_data(output_val, &mut data_ptr), "GetTensorMutableData")?;
                let slice = std::slice::from_raw_parts(data_ptr as *const f32, elem_cnt);
                let per_out = c * fh * fw;
                let mut out = Vec::with_capacity(batch);
                for b in 0..batch {
                    out.push(FeatureMap {
                        channels: c,
                        feat_h: fh,
                        feat_w: fw,
                        data: slice[b * per_out..(b + 1) * per_out].to_vec(),
                    });
                }
                Ok(out)
            })();

            rel_val(output_val);
            extract_res
        }
    }
}

unsafe fn probe_dynamic_batch(api: &OrtApiFns, session: *mut c_void) -> bool {
    let get_in_ti: unsafe extern "system" fn(
        *const c_void,
        usize,
        *mut *mut c_void,
    ) -> *mut c_void = api.slot(SLOT_SESSION_GET_INPUT_TYPE_INFO);
    let cast_ti: unsafe extern "system" fn(*const c_void, *mut *const c_void) -> *mut c_void =
        api.slot(SLOT_CAST_TYPE_INFO_TO_TENSOR_INFO);
    let get_dim_cnt: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
        api.slot(SLOT_GET_DIMENSIONS_COUNT);
    let get_dims: unsafe extern "system" fn(*const c_void, *mut i64, usize) -> *mut c_void =
        api.slot(SLOT_GET_DIMENSIONS);
    let rel_ti: unsafe extern "system" fn(*mut c_void) = api.slot(SLOT_RELEASE_TYPE_INFO);

    let mut ti: *mut c_void = ptr::null_mut();
    if api
        .check_status(get_in_ti(session, 0, &mut ti), "SessionGetInputTypeInfo")
        .is_err()
        || ti.is_null()
    {
        return false;
    }
    let mut tensor_info: *const c_void = ptr::null();
    let dynamic = if api
        .check_status(cast_ti(ti, &mut tensor_info), "CastTypeInfoToTensorInfo")
        .is_ok()
        && !tensor_info.is_null()
    {
        let mut ndims = 0usize;
        if api
            .check_status(get_dim_cnt(tensor_info, &mut ndims), "GetDimensionsCount")
            .is_ok()
            && ndims >= 1
        {
            let mut dims = vec![0i64; ndims];
            if api
                .check_status(
                    get_dims(tensor_info, dims.as_mut_ptr(), ndims),
                    "GetDimensions",
                )
                .is_ok()
            {
                dims[0] <= 0
            } else {
                false
            }
        } else {
            false
        }
    } else {
        false
    };
    rel_ti(ti);
    dynamic
}

#[derive(Debug, Clone)]
struct KernelCoeffs {
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
    ksize: usize,
}

/// Precompute PIL-exact bilinear filter weights (22-bit fixed-point, matching Pillow `Resampling.c`).
fn precompute_pil_bilinear_coeffs(in_size: usize, out_size: usize) -> KernelCoeffs {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 1.0 * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut weights = vec![0_i32; out_size * ksize];
    let mut f_buf = vec![0.0_f64; ksize];

    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize).min(in_size as isize) as usize;
        let count = xmax.saturating_sub(xmin);
        bounds.push((xmin, count));

        let mut ww = 0.0_f64;
        for (x, slot) in f_buf.iter_mut().enumerate().take(count) {
            let dist = ((x + xmin) as f64 - center + 0.5) / filterscale;
            let w = (1.0 - dist.abs()).max(0.0);
            *slot = w;
            ww += w;
        }
        let dst = &mut weights[xx * ksize..(xx + 1) * ksize];
        if ww > 0.0 {
            for (x, &w) in f_buf.iter().enumerate().take(count) {
                let norm_w = w / ww;
                let fixed = if norm_w < 0.0 {
                    (-0.5 + norm_w * PRECISION_SCALE) as i32
                } else {
                    (0.5 + norm_w * PRECISION_SCALE) as i32
                };
                dst[x] = fixed;
            }
        }
    }

    KernelCoeffs {
        bounds,
        weights,
        ksize,
    }
}

#[inline]
fn clip8(v: i64) -> u8 {
    if v <= 0 {
        0
    } else if v >= 255 {
        255
    } else {
        v as u8
    }
}

/// Exact PIL `Image.Resampling.BILINEAR` separable RGB resize (`u8` H -> `u8` V).
pub fn resize_bilinear_pil(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    src_stride: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<u8>, BackboneError> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(BackboneError::InvalidImage(
            "zero dimension in resize_bilinear_pil".to_string(),
        ));
    }
    if src_stride < src_w * 3 || src_rgb.len() < (src_h - 1) * src_stride + src_w * 3 {
        return Err(BackboneError::InvalidImage(format!(
            "source RGB buffer too small for {src_w}x{src_h} stride={src_stride}: len={}",
            src_rgb.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        let mut out = vec![0u8; dst_w * dst_h * 3];
        for y in 0..src_h {
            let s = &src_rgb[y * src_stride..y * src_stride + src_w * 3];
            let d = &mut out[y * dst_w * 3..(y + 1) * dst_w * 3];
            d.copy_from_slice(s);
        }
        return Ok(out);
    }

    let tmp_w = dst_w;
    let tmp_buf: Vec<u8>;
    let h_slice: &[u8];
    let h_stride: usize;

    if src_w != dst_w {
        let kc_x = precompute_pil_bilinear_coeffs(src_w, dst_w);
        let mut buf = vec![0u8; src_h * tmp_w * 3];
        for y in 0..src_h {
            let row_in = &src_rgb[y * src_stride..y * src_stride + src_w * 3];
            let row_out = &mut buf[y * tmp_w * 3..(y + 1) * tmp_w * 3];
            for xx in 0..tmp_w {
                let (xmin, count) = kc_x.bounds[xx];
                let w_row = &kc_x.weights[xx * kc_x.ksize..xx * kc_x.ksize + count];
                let mut r = PRECISION_HALF;
                let mut g = PRECISION_HALF;
                let mut b = PRECISION_HALF;
                for (i, &w) in w_row.iter().enumerate() {
                    let wi = w as i64;
                    let off = (xmin + i) * 3;
                    r += row_in[off] as i64 * wi;
                    g += row_in[off + 1] as i64 * wi;
                    b += row_in[off + 2] as i64 * wi;
                }
                let doff = xx * 3;
                row_out[doff] = clip8(r >> PRECISION_BITS);
                row_out[doff + 1] = clip8(g >> PRECISION_BITS);
                row_out[doff + 2] = clip8(b >> PRECISION_BITS);
            }
        }
        tmp_buf = buf;
        h_slice = &tmp_buf;
        h_stride = tmp_w * 3;
    } else {
        tmp_buf = Vec::new();
        h_slice = src_rgb;
        h_stride = src_stride;
    }

    if src_h == dst_h {
        if !tmp_buf.is_empty() {
            return Ok(tmp_buf);
        }
        let mut out = vec![0u8; dst_w * dst_h * 3];
        for y in 0..dst_h {
            out[y * dst_w * 3..(y + 1) * dst_w * 3]
                .copy_from_slice(&h_slice[y * h_stride..y * h_stride + dst_w * 3]);
        }
        return Ok(out);
    }

    let kc_y = precompute_pil_bilinear_coeffs(src_h, dst_h);
    let mut out = vec![0u8; dst_h * dst_w * 3];
    for yy in 0..dst_h {
        let (ymin, count) = kc_y.bounds[yy];
        let w_row = &kc_y.weights[yy * kc_y.ksize..yy * kc_y.ksize + count];
        let row_out = &mut out[yy * dst_w * 3..(yy + 1) * dst_w * 3];
        for xx in 0..dst_w {
            let mut r = PRECISION_HALF;
            let mut g = PRECISION_HALF;
            let mut b = PRECISION_HALF;
            let xoff = xx * 3;
            for (i, &w) in w_row.iter().enumerate() {
                let wi = w as i64;
                let off = (ymin + i) * h_stride + xoff;
                r += h_slice[off] as i64 * wi;
                g += h_slice[off + 1] as i64 * wi;
                b += h_slice[off + 2] as i64 * wi;
            }
            row_out[xoff] = clip8(r >> PRECISION_BITS);
            row_out[xoff + 1] = clip8(g >> PRECISION_BITS);
            row_out[xoff + 2] = clip8(b >> PRECISION_BITS);
        }
    }
    Ok(out)
}

/// Resize RGB image using PIL-exact BILINEAR to `(BACKBONE_INPUT_W, BACKBONE_INPUT_H)` and write
/// ImageNet-normalized CHW `[3, 512, 384]` `f32` directly into `dst`.
pub fn preprocess_rgb_to_chw(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    src_stride: usize,
    dst: &mut [f32],
) -> Result<(), BackboneError> {
    let hw = BACKBONE_INPUT_H * BACKBONE_INPUT_W;
    if dst.len() != 3 * hw {
        return Err(BackboneError::InvalidImage(format!(
            "dst CHW buffer must have len {}, got {}",
            3 * hw,
            dst.len()
        )));
    }
    let (resized_buf, rgb_slice, rgb_stride) =
        if src_w == BACKBONE_INPUT_W && src_h == BACKBONE_INPUT_H {
            (Vec::new(), src_rgb, src_stride)
        } else {
            let buf = resize_bilinear_pil(
                src_rgb,
                src_w,
                src_h,
                src_stride,
                BACKBONE_INPUT_W,
                BACKBONE_INPUT_H,
            )?;
            (buf, &[][..], BACKBONE_INPUT_W * 3)
        };
    let active = if resized_buf.is_empty() {
        rgb_slice
    } else {
        resized_buf.as_slice()
    };
    if rgb_stride < BACKBONE_INPUT_W * 3
        || active.len() < (BACKBONE_INPUT_H - 1) * rgb_stride + BACKBONE_INPUT_W * 3
    {
        return Err(BackboneError::InvalidImage(
            "RGB buffer too small after resize".to_string(),
        ));
    }

    let (ch0, rest) = dst.split_at_mut(hw);
    let (ch1, ch2) = rest.split_at_mut(hw);
    let inv255 = 1.0_f32 / 255.0_f32;
    let (mr, mg, mb) = (IMAGENET_MEAN[0], IMAGENET_MEAN[1], IMAGENET_MEAN[2]);
    let (sr, sg, sb) = (IMAGENET_STD[0], IMAGENET_STD[1], IMAGENET_STD[2]);

    for y in 0..BACKBONE_INPUT_H {
        let src_row = &active[y * rgb_stride..y * rgb_stride + BACKBONE_INPUT_W * 3];
        let row_off = y * BACKBONE_INPUT_W;
        for x in 0..BACKBONE_INPUT_W {
            let p = x * 3;
            let o = row_off + x;
            ch0[o] = (src_row[p] as f32 * inv255 - mr) / sr;
            ch1[o] = (src_row[p + 1] as f32 * inv255 - mg) / sg;
            ch2[o] = (src_row[p + 2] as f32 * inv255 - mb) / sb;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pil_bilinear_identity_and_imagenet_norm() {
        let w = BACKBONE_INPUT_W;
        let h = BACKBONE_INPUT_H;
        let mut rgb = vec![0u8; w * h * 3];
        for i in (0..rgb.len()).step_by(3) {
            rgb[i] = 255;
            rgb[i + 1] = 128;
            rgb[i + 2] = 0;
        }
        let mut chw = vec![0.0_f32; 3 * w * h];
        preprocess_rgb_to_chw(&rgb, w, h, w * 3, &mut chw).unwrap();
        let hw = w * h;
        assert!((chw[0] - (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]).abs() < 1e-5);
        assert!((chw[hw] - (128.0 / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1]).abs() < 1e-5);
        assert!((chw[2 * hw] - (0.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2]).abs() < 1e-5);
    }

    #[test]
    fn cache_lru_capacity_evicts_oldest() {
        let mut cache = PageFeatureCache::new(2);
        let mk = |v: f32| FeatureMap {
            channels: 1,
            feat_h: 1,
            feat_w: 1,
            data: vec![v],
        };
        cache.insert(1, mk(1.0));
        cache.insert(2, mk(2.0));
        assert_eq!(cache.get(1).unwrap().data[0], 1.0); // refresh 1
        cache.insert(3, mk(3.0)); // evicts 2
        assert!(cache.get(2).is_none());
        assert_eq!(cache.get(1).unwrap().data[0], 1.0);
        assert_eq!(cache.get(3).unwrap().data[0], 3.0);
    }

    #[test]
    fn embedded_onnx_loads_via_create_session_from_array_when_ort_available() {
        assert!(!crate::EMBEDDED_ARBITER_BACKBONE_ONNX.is_empty());
        if probe_ort_library(None).is_none() {
            return;
        }
        let backbone =
            OnnxBackbone::load_embedded(OnnxOptions::default()).expect("load embedded ONNX");
        let chw = vec![0.0_f32; 3 * BACKBONE_INPUT_H * BACKBONE_INPUT_W];
        let feats = backbone
            .run_chw_batch(&chw, 1, 1)
            .expect("run embedded ONNX inference");
        assert_eq!(feats.len(), 1);
        assert_eq!(feats[0].channels, BACKBONE_CHANNELS);
        assert_eq!(feats[0].feat_h, BACKBONE_FEAT_H);
        assert_eq!(feats[0].feat_w, BACKBONE_FEAT_W);
    }
}
