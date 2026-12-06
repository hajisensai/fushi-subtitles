/// NVIDIA 驱动 API（`nvcuda.dll`）探测：有哪些 CUDA 设备、驱动支持到哪个 CUDA
/// 版本、设备 LUID，以及释放主上下文。
///
/// **不需要** CUDA 运行库（cudart / cuBLAS / cuDNN）已下载——宿主用它在提供约
/// 1 GB 的 CUDA 环境下载之前判断值不值得（驱动版本、计算能力）。只从
/// `%SystemRoot%\System32` 装载：显卡驱动把 `nvcuda.dll` 装在那里，PATH 上别处的
/// 同名副本不能被捡到。
///
/// 只有 Windows：CUDA 插件 EP 这条路（`cuda_plugin_ep.dart`）只在 Windows 上走；
/// 其它平台回 [CudaProbe.unsupported]。
library;

import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:path/path.dart' as p;

/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` / `_MINOR`。
const int _kCuAttrComputeCapabilityMajor = 75;
const int _kCuAttrComputeCapabilityMinor = 76;

/// 一张 CUDA 设备（驱动 API 回报，与 ORT 无关）。
class CudaDevice {
  const CudaDevice({
    required this.index,
    required this.name,
    required this.computeMajor,
    required this.computeMinor,
    required this.totalMemBytes,
  });

  /// CUDA 设备序号（`cuDeviceGet` 的 ordinal）。与 DXGI 适配器序号不一定一致
  /// （多卡 / 笔记本 Optimus）。
  final int index;
  final String name;
  final int computeMajor;
  final int computeMinor;
  final int totalMemBytes;

  /// 计算能力合成一个整数便于比较，如 sm_89 -> 89、sm_120 -> 120。
  int get smVersion => computeMajor * 10 + computeMinor;

  @override
  String toString() =>
      'CudaDevice($index, $name, sm_$computeMajor$computeMinor, '
      '${totalMemBytes ~/ (1024 * 1024)} MiB)';
}

/// [CudaDriver.probe] 的结果。
class CudaProbe {
  const CudaProbe({
    required this.driverVersion,
    required this.devices,
    this.error,
  });

  /// 平台没有这项查询（非 Windows）时的结果。
  const CudaProbe.unsupported()
      : driverVersion = null,
        devices = const <CudaDevice>[],
        error = 'CUDA probe is not supported on this platform';

  /// `cuDriverGetVersion`（如 13000 = CUDA 13.0）；没有 NVIDIA 驱动时 null。
  final int? driverVersion;
  final List<CudaDevice> devices;

  /// 第一处失败（没装驱动、`cuInit` 失败……）；null 表示驱动完整作答。
  final String? error;

  @override
  String toString() =>
      'CudaProbe(driver=$driverVersion, devices=$devices, error=$error)';
}

/// `nvcuda.dll` 的驱动 API。
abstract final class CudaDriver {
  /// 问驱动有哪些设备。没有驱动 / 没有 N 卡是正常回答（[CudaProbe.error] 说明），
  /// 不抛。
  static CudaProbe probe() {
    if (!Platform.isWindows) return const CudaProbe.unsupported();
    final _NvCuda? cu = _NvCuda.instance;
    if (cu == null) {
      return const CudaProbe(
        driverVersion: null,
        devices: <CudaDevice>[],
        error: 'nvcuda.dll not found (no NVIDIA driver)',
      );
    }
    return using((Arena arena) {
      final Pointer<Int32> outInt = arena<Int32>();
      int? driver;
      if (cu.driverGetVersion(outInt) == 0) driver = outInt.value;
      int rc = cu.init(0);
      if (rc != 0) {
        // 100 = CUDA_ERROR_NO_DEVICE：有驱动、没有可用的 N 卡。
        return CudaProbe(
            driverVersion: driver,
            devices: const <CudaDevice>[],
            error: cu.describe('cuInit', rc));
      }
      rc = cu.deviceGetCount(outInt);
      if (rc != 0) {
        return CudaProbe(
            driverVersion: driver,
            devices: const <CudaDevice>[],
            error: cu.describe('cuDeviceGetCount', rc));
      }
      final int count = outInt.value;
      final List<CudaDevice> devices = <CudaDevice>[];
      String? firstError;
      final Pointer<Uint8> name = arena<Uint8>(256);
      final Pointer<Size> total = arena<Size>();
      final Pointer<Int32> major = arena<Int32>();
      final Pointer<Int32> minor = arena<Int32>();
      for (int i = 0; i < count; i++) {
        rc = cu.deviceGet(outInt, i);
        if (rc != 0) {
          firstError ??= cu.describe('cuDeviceGet', rc);
          continue;
        }
        final int device = outInt.value;
        name.asTypedList(256).fillRange(0, 256, 0);
        final String deviceName =
            cu.deviceGetName(name.cast(), 255, device) == 0
                ? _cString(name, 256)
                : '';
        major.value = 0;
        minor.value = 0;
        cu.deviceGetAttribute(major, _kCuAttrComputeCapabilityMajor, device);
        cu.deviceGetAttribute(minor, _kCuAttrComputeCapabilityMinor, device);
        total.value = 0;
        final int totalMem =
            cu.deviceTotalMem(total, device) == 0 ? total.value : 0;
        devices.add(CudaDevice(
          index: i,
          name: deviceName,
          computeMajor: major.value,
          computeMinor: minor.value,
          totalMemBytes: totalMem,
        ));
      }
      return CudaProbe(
          driverVersion: driver, devices: devices, error: firstError);
    });
  }

  /// CUDA 设备 [ordinal] 的 LUID（8 字节按小端拼成的 64 位整数，与
  /// `GpuAdapterInfo.luid` 同口径）；拿不到返回 null。
  static int? deviceLuid(int ordinal) {
    if (!Platform.isWindows) return null;
    final _NvCuda? cu = _NvCuda.instance;
    final _CuDeviceGetLuid? getLuid = cu?.deviceGetLuid;
    if (cu == null || getLuid == null) return null;
    return using((Arena arena) {
      // cuInit 幂等；CUDA EP 通常已经初始化过驱动。
      if (cu.init(0) != 0) return null;
      final Pointer<Int32> device = arena<Int32>();
      if (cu.deviceGet(device, ordinal) != 0) return null;
      final Pointer<Uint8> raw = arena<Uint8>(8);
      final Pointer<Uint32> nodeMask = arena<Uint32>();
      if (getLuid(raw.cast(), nodeMask, device.value) != 0) return null;
      return ByteData.sublistView(Uint8List.fromList(raw.asTypedList(8)))
          .getInt64(0, Endian.little);
    });
  }

  /// 对每张设备 `cuDevicePrimaryCtxReset_v2`。cudart 持有主上下文直到进程结束，
  /// 卸掉 CUDA 插件库本身不还显存（实测约 180 MiB 显存 + 850 MiB 提交内存），
  /// 重置主上下文才回到注册前的基线。返回第一处错误；成功返回 null。
  static String? resetPrimaryContexts() {
    if (!Platform.isWindows) return 'CUDA is not supported on this platform';
    final _NvCuda? cu = _NvCuda.instance;
    if (cu == null) return 'nvcuda.dll not found';
    final _CuDevicePrimaryCtxReset? reset = cu.primaryCtxReset;
    if (reset == null) {
      return 'nvcuda.dll is missing cuDevicePrimaryCtxReset_v2';
    }
    return using((Arena arena) {
      int rc = cu.init(0);
      if (rc != 0) return cu.describe('cuInit', rc);
      final Pointer<Int32> outInt = arena<Int32>();
      rc = cu.deviceGetCount(outInt);
      if (rc != 0) return cu.describe('cuDeviceGetCount', rc);
      final int count = outInt.value;
      String? firstError;
      for (int i = 0; i < count; i++) {
        rc = cu.deviceGet(outInt, i);
        if (rc == 0) rc = reset(outInt.value);
        if (rc != 0) firstError ??= cu.describe('cuDevicePrimaryCtxReset', rc);
      }
      return firstError;
    });
  }
}

String _cString(Pointer<Uint8> bytes, int max) {
  int n = 0;
  while (n < max && bytes[n] != 0) {
    n++;
  }
  return String.fromCharCodes(bytes.asTypedList(n));
}

typedef _CuDeviceGetLuid = int Function(Pointer<Char>, Pointer<Uint32>, int);
typedef _CuDevicePrimaryCtxReset = int Function(int);

class _NvCuda {
  _NvCuda._(DynamicLibrary lib)
      : init = lib.lookupFunction<Int32 Function(Uint32), int Function(int)>(
            'cuInit'),
        driverGetVersion = lib.lookupFunction<Int32 Function(Pointer<Int32>),
            int Function(Pointer<Int32>)>('cuDriverGetVersion'),
        deviceGetCount = lib.lookupFunction<Int32 Function(Pointer<Int32>),
            int Function(Pointer<Int32>)>('cuDeviceGetCount'),
        deviceGet = lib.lookupFunction<Int32 Function(Pointer<Int32>, Int32),
            int Function(Pointer<Int32>, int)>('cuDeviceGet'),
        deviceGetName = lib.lookupFunction<
            Int32 Function(Pointer<Char>, Int32, Int32),
            int Function(Pointer<Char>, int, int)>('cuDeviceGetName'),
        deviceGetAttribute = lib.lookupFunction<
            Int32 Function(Pointer<Int32>, Int32, Int32),
            int Function(Pointer<Int32>, int, int)>('cuDeviceGetAttribute'),
        deviceTotalMem = lib.lookupFunction<
            Int32 Function(Pointer<Size>, Int32),
            int Function(Pointer<Size>, int)>('cuDeviceTotalMem_v2'),
        getErrorName = _optional(
            lib,
            (DynamicLibrary l) => l.lookupFunction<
                Int32 Function(Int32, Pointer<Pointer<Char>>),
                int Function(int, Pointer<Pointer<Char>>)>('cuGetErrorName')),
        deviceGetLuid = _optional(
            lib,
            (DynamicLibrary l) => l.lookupFunction<
                Int32 Function(Pointer<Char>, Pointer<Uint32>, Int32),
                _CuDeviceGetLuid>('cuDeviceGetLuid')),
        primaryCtxReset = _optional(
            lib,
            (DynamicLibrary l) => l.lookupFunction<Int32 Function(Int32),
                _CuDevicePrimaryCtxReset>('cuDevicePrimaryCtxReset_v2'));

  static _NvCuda? _cached;
  static bool _tried = false;

  static _NvCuda? get instance {
    if (_tried) return _cached;
    _tried = true;
    final String root = Platform.environment['SystemRoot'] ?? r'C:\Windows';
    try {
      _cached = _NvCuda._(
          DynamicLibrary.open(p.windows.join(root, 'System32', 'nvcuda.dll')));
    } catch (_) {
      // 没装驱动 / 驱动缺核心入口：都按「没有 CUDA」答。
      _cached = null;
    }
    return _cached;
  }

  static T? _optional<T>(DynamicLibrary lib, T Function(DynamicLibrary) look) {
    try {
      return look(lib);
    } catch (_) {
      return null;
    }
  }

  final int Function(int) init;
  final int Function(Pointer<Int32>) driverGetVersion;
  final int Function(Pointer<Int32>) deviceGetCount;
  final int Function(Pointer<Int32>, int) deviceGet;
  final int Function(Pointer<Char>, int, int) deviceGetName;
  final int Function(Pointer<Int32>, int, int) deviceGetAttribute;
  final int Function(Pointer<Size>, int) deviceTotalMem;
  final int Function(int, Pointer<Pointer<Char>>)? getErrorName;
  final _CuDeviceGetLuid? deviceGetLuid;
  final _CuDevicePrimaryCtxReset? primaryCtxReset;

  String describe(String what, int code) {
    final int Function(int, Pointer<Pointer<Char>>)? name = getErrorName;
    if (name == null) return '$what failed: $code';
    return using((Arena arena) {
      final Pointer<Pointer<Char>> out = arena<Pointer<Char>>();
      if (name(code, out) == 0 && out.value != nullptr) {
        return '$what failed: $code (${out.value.cast<Utf8>().toDartString()})';
      }
      return '$what failed: $code';
    });
  }
}
