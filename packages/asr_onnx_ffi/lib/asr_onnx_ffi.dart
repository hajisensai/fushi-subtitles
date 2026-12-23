/// `fushi_asr_core` 的纯 Dart ONNX Runtime 后端。
///
/// 给没有 Flutter 引擎的宿主用（CLI / 服务端）。装配：
///
/// ```dart
/// final service = AsrTranscriptionService(
///   backend: const AsrIsolateBackend(buildFactory: buildFfiOnnxFactory),
///   // 对素材的断言，没有默认值：混音素材（动画/影视）用 mixedAudio，
///   // 干净朗读（有声书/口述）才用 cleanSpeech。见 AsrAudioProfile。
///   audioProfile: AsrAudioProfile.mixedAudio,
/// );
/// ```
///
/// 动态库解析顺序：本进程已绑定的那份 > `OrtRuntime.selectCore` 选中的那份 >
/// `ASR_ONNXRUNTIME_LIB` > 按需下载的托管副本 > 可执行文件同级 > 系统搜索路径
/// （前两条是**进程级**的，见 `src/ort_process_state.dart`）。Windows 上缺库时
/// `ensureOrtRuntime()` 会按需下载（见 `src/ort_provisioning.dart`）。
///
/// Windows GPU：DirectML 走 DirectML 版 core（`selectCore`）；CUDA 走随包 CPU core +
/// 运行时注册的官方 CUDA 插件 EP（`CudaPluginEp`，含空闲显存回收）。显卡探测：
/// DXGI 适配器与显存预算（`queryGpuDeviceMemory`）、NVIDIA 驱动（`CudaDriver.probe`）。
library;

export 'src/reusing_onnx_session_factory.dart' show ReusingOnnxSessionFactory;

export 'src/cuda_driver.dart' show CudaDevice, CudaDriver, CudaProbe;
export 'src/cuda_plugin_ep.dart'
    show
        CudaPluginEp,
        CudaRegistration,
        CudaRelease,
        CudaSessionLease,
        kCudaIdleReleaseDefault,
        kCudaIdleReleaseEnv,
        kCudaPluginEpName,
        kCudaPluginLibraryFileName;
export 'src/ffi_onnx_session.dart'
    show FfiOnnxSession, OnnxSessionInputResolver;
export 'src/gpu_adapters.dart'
    show
        GpuAdapterInfo,
        GpuAdapterSelection,
        GpuDeviceMemory,
        enumerateGpuAdapters,
        kNvidiaPciVendorId,
        pickGpuMemoryAdapter,
        queryGpuDeviceMemory;
export 'src/ort_process_state.dart' show OrtStateSnapshot;
export 'src/ffi_onnx_session_factory.dart'
    show FfiOnnxSessionFactory, buildFfiOnnxFactory;
export 'src/directml_runtime.dart'
    show DirectMlResolution, DirectMlRuntime, kDirectMlRequiredVersion;
export 'src/ort_runtime.dart'
    show
        OrtCoreSelection,
        OrtException,
        OrtRuntime,
        OrtRuntimeInfo,
        OrtRuntimeUnavailable,
        kOrtApiVersion,
        readNativeCString;
export 'src/ort_provisioning.dart'
    show
        OrtProvisionCorrupt,
        OrtProvisionUnsupported,
        adoptOrtManagedRuntimeDir,
        ensureOrtRuntime,
        extractOrtNative,
        findUsableOrtRuntime,
        kOrtPackageVersion,
        ortPackageUrl,
        ortRuntimeIdentifier,
        resolveOrtManagedDir,
        verifyOrtPackage;
