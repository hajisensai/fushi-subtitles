/// Windows 显卡（DXGI 适配器）枚举与显存预算查询。
///
/// 两个消费方：
/// - [FfiOnnxSessionFactory.deviceMemoryBudgetBytes]：静态桶表的显存门
///   （`asr_encoder_buckets.dart`）。静态融合图把全部中间张量一次性分配并常驻，
///   装不下不会报错而是溢出到主机内存、吞吐崩塌，所以这个数是桶表能不能开大的
///   唯一依据；
/// - 宿主的自动档：「有没有硬件 D3D12 适配器」决定走 DirectML 还是留 CPU。
///
/// 选哪块卡（[pickGpuMemoryAdapter]，纯函数）：
/// - 显式给了序号 → 就是那块 DXGI 适配器；
/// - 本进程注册了 CUDA 插件 EP（GPU 会话跑在 N 卡上）→ 按 CUDA 设备 0 的 LUID
///   匹配 DXGI 适配器，匹配不上取第一块 PCI vendor 0x10DE 的硬件适配器，再不行才
///   适配器 0。混合显卡笔记本上适配器 0 通常是核显，它的「本地显存」是系统内存
///   切出的一片，拿它给 N 卡算批大小会把独显撑爆；
/// - 其余 → 适配器 0（DirectML 的设备 0 就是它）。
///
/// COM 调用全走 vtable 偏移（`dxgi.h` / `dxgi1_4.h`，SDK 10.0.26100 核对）：
/// IUnknown 0 QueryInterface / 2 Release；IDXGIFactory1 12 EnumAdapters1；
/// IDXGIAdapter1 10 GetDesc1；IDXGIAdapter3 14 QueryVideoMemoryInfo。
library;

import 'dart:ffi';
import 'dart:io';

import 'package:ffi/ffi.dart';

import 'package:fushi_asr_onnx_ffi/src/cuda_driver.dart';
import 'package:fushi_asr_onnx_ffi/src/ort_process_state.dart';

/// NVIDIA 的 PCI vendor id。
const int kNvidiaPciVendorId = 0x10DE;

/// `DXGI_ADAPTER_FLAG_SOFTWARE`（WARP / Microsoft Basic Render Driver）。
const int _kDxgiAdapterFlagSoftware = 2;

/// 一块 DXGI 适配器。
class GpuAdapterInfo {
  const GpuAdapterInfo({
    required this.index,
    required this.description,
    required this.vendorId,
    required this.luid,
    required this.isSoftware,
    required this.dedicatedVideoMemory,
    this.budget,
    this.currentUsage,
  });

  /// DXGI 枚举序号（`EnumAdapters1` 的 index；DirectML 的 device id）。
  final int index;
  final String description;
  final int vendorId;

  /// `AdapterLuid` 按小端拼成的 64 位整数（低 32 位 LowPart，高 32 位 HighPart）。
  final int luid;
  final bool isSoftware;
  final int dedicatedVideoMemory;

  /// `QueryVideoMemoryInfo(LOCAL).Budget`；适配器不支持 IDXGIAdapter3 时 null。
  final int? budget;
  final int? currentUsage;

  @override
  String toString() => 'GpuAdapterInfo($index, $description, '
      'vendor=0x${vendorId.toRadixString(16)}, software=$isSoftware, '
      'budget=$budget)';
}

/// 显存预算按哪条规则选中的适配器。
enum GpuAdapterSelection {
  /// 调用方显式给了序号。
  explicit,

  /// 按 CUDA 设备 0 的 LUID 匹配。
  cudaLuid,

  /// LUID 没配上，取第一块 NVIDIA 硬件适配器。
  cudaVendor,

  /// 适配器 0。
  defaultAdapter,
}

/// 一次显存预算查询的结果。
class GpuDeviceMemory {
  const GpuDeviceMemory({required this.adapter, required this.selection});

  final GpuAdapterInfo adapter;
  final GpuAdapterSelection selection;

  bool get isSoftware => adapter.isSoftware;

  /// 本进程可分配上限；未知时 null。
  int? get budget => adapter.budget;

  @override
  String toString() => 'GpuDeviceMemory(${selection.name}: $adapter)';
}

/// 选显存预算要看的那块适配器（纯函数，见文件头）。[adapters] 按 DXGI 枚举序；
/// 返回的适配器必须带 budget（查不了显存的那块不能当答案）。
GpuDeviceMemory? pickGpuMemoryAdapter(
  List<GpuAdapterInfo> adapters, {
  int? explicitIndex,
  bool cudaActive = false,
  int? cudaLuid,
}) {
  GpuDeviceMemory? answer(GpuAdapterInfo? a, GpuAdapterSelection selection) =>
      a == null || a.budget == null
          ? null
          : GpuDeviceMemory(adapter: a, selection: selection);
  GpuAdapterInfo? at(int index) {
    for (final GpuAdapterInfo a in adapters) {
      if (a.index == index) return a;
    }
    return null;
  }

  if (explicitIndex != null) {
    return answer(at(explicitIndex), GpuAdapterSelection.explicit);
  }
  if (cudaActive) {
    if (cudaLuid != null) {
      for (final GpuAdapterInfo a in adapters) {
        if (a.luid == cudaLuid && a.budget != null) {
          return answer(a, GpuAdapterSelection.cudaLuid);
        }
      }
    }
    for (final GpuAdapterInfo a in adapters) {
      if (a.vendorId == kNvidiaPciVendorId &&
          !a.isSoftware &&
          a.budget != null) {
        return answer(a, GpuAdapterSelection.cudaVendor);
      }
    }
  }
  return answer(at(0), GpuAdapterSelection.defaultAdapter);
}

/// 本进程 GPU 会话所在那块卡的显存预算（见文件头的选卡规则）。[adapterIndex]
/// 非 null 时就是那块 DXGI 适配器。非 Windows / DXGI 不可用 / 那块卡查不了显存
/// 都返回 null——调用方按「未知」处理，**不当成 0**。不绑定 ORT。
GpuDeviceMemory? queryGpuDeviceMemory({int? adapterIndex}) {
  if (!Platform.isWindows) return null;
  final List<GpuAdapterInfo> adapters = enumerateGpuAdapters();
  if (adapters.isEmpty) return null;
  final bool cudaActive = adapterIndex == null &&
      OrtProcessState.locked((OrtSharedState s) => s.cudaRegistered);
  return pickGpuMemoryAdapter(
    adapters,
    explicitIndex: adapterIndex,
    cudaActive: cudaActive,
    cudaLuid: cudaActive ? CudaDriver.deviceLuid(0) : null,
  );
}

/// 枚举本机 DXGI 适配器（含显存预算）。非 Windows、DXGI 不可用时返回空表；
/// 单块适配器查不了显存时它照样在表里，只是 budget 为 null。
List<GpuAdapterInfo> enumerateGpuAdapters() {
  if (!Platform.isWindows) return const <GpuAdapterInfo>[];
  return _Dxgi.instance?.enumerate() ?? const <GpuAdapterInfo>[];
}

// ---- DXGI over dart:ffi ---------------------------------------------------

final class _Guid extends Struct {
  @Uint32()
  external int data1;
  @Uint16()
  external int data2;
  @Uint16()
  external int data3;
  @Array(8)
  external Array<Uint8> data4;
}

final class _AdapterDesc1 extends Struct {
  @Array(128)
  external Array<Uint16> description;
  @Uint32()
  external int vendorId;
  @Uint32()
  external int deviceId;
  @Uint32()
  external int subSysId;
  @Uint32()
  external int revision;
  @Size()
  external int dedicatedVideoMemory;
  @Size()
  external int dedicatedSystemMemory;
  @Size()
  external int sharedSystemMemory;
  @Uint32()
  external int luidLow;
  @Int32()
  external int luidHigh;
  @Uint32()
  external int flags;
}

final class _QueryVideoMemoryInfo extends Struct {
  @Uint64()
  external int budget;
  @Uint64()
  external int currentUsage;
  @Uint64()
  external int availableForReservation;
  @Uint64()
  external int currentReservation;
}

typedef _HResult = Int32;

void _fillGuid(Pointer<_Guid> g, int d1, int d2, int d3, List<int> d4) {
  g.ref
    ..data1 = d1
    ..data2 = d2
    ..data3 = d3;
  for (int i = 0; i < 8; i++) {
    g.ref.data4[i] = d4[i];
  }
}

/// 取 COM 对象 [obj] 的第 [slot] 个 vtable 项。
Pointer<NativeFunction<T>> _vtable<T extends Function>(
        Pointer<Pointer<Pointer<Void>>> obj, int slot) =>
    obj.value[slot].cast<NativeFunction<T>>();

void _release(Pointer<Pointer<Pointer<Void>>> obj) {
  if (obj == nullptr) return;
  _vtable<Uint32 Function(Pointer<Void>)>(obj, 2)
      .asFunction<int Function(Pointer<Void>)>()(obj.cast<Void>());
}

class _Dxgi {
  _Dxgi._(this._createFactory1);

  static _Dxgi? _cached;
  static bool _tried = false;

  static _Dxgi? get instance {
    if (_tried) return _cached;
    _tried = true;
    try {
      final DynamicLibrary lib = DynamicLibrary.open('dxgi.dll');
      _cached = _Dxgi._(lib.lookupFunction<
          _HResult Function(Pointer<_Guid>, Pointer<Pointer<Void>>),
          int Function(
              Pointer<_Guid>, Pointer<Pointer<Void>>)>('CreateDXGIFactory1'));
    } catch (_) {
      _cached = null;
    }
    return _cached;
  }

  final int Function(Pointer<_Guid>, Pointer<Pointer<Void>>) _createFactory1;

  List<GpuAdapterInfo> enumerate() => using((Arena arena) {
        final Pointer<_Guid> iidFactory1 = arena<_Guid>();
        // IDXGIFactory1 {770aae78-f26f-4dba-a829-253c83d1b387}
        _fillGuid(iidFactory1, 0x770aae78, 0xf26f, 0x4dba,
            <int>[0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87]);
        final Pointer<_Guid> iidAdapter3 = arena<_Guid>();
        // IDXGIAdapter3 {645967A4-1392-4310-A798-8053CE3E93FD}
        _fillGuid(iidAdapter3, 0x645967a4, 0x1392, 0x4310,
            <int>[0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd]);
        final Pointer<Pointer<Void>> factoryOut = arena<Pointer<Void>>();
        if (_createFactory1(iidFactory1, factoryOut) < 0 ||
            factoryOut.value == nullptr) {
          return const <GpuAdapterInfo>[];
        }
        final Pointer<Pointer<Pointer<Void>>> factory =
            factoryOut.value.cast<Pointer<Pointer<Void>>>();
        final List<GpuAdapterInfo> out = <GpuAdapterInfo>[];
        try {
          final int Function(Pointer<Void>, int, Pointer<Pointer<Void>>)
              enumAdapters1 = _vtable<
                      _HResult Function(Pointer<Void>, Uint32,
                          Pointer<Pointer<Void>>)>(factory, 12)
                  .asFunction();
          for (int index = 0;; index++) {
            final Pointer<Pointer<Void>> adapterOut = arena<Pointer<Void>>();
            // DXGI_ERROR_NOT_FOUND（负 HRESULT）= 枚举到头。
            if (enumAdapters1(factory.cast<Void>(), index, adapterOut) < 0 ||
                adapterOut.value == nullptr) {
              break;
            }
            final Pointer<Pointer<Pointer<Void>>> adapter =
                adapterOut.value.cast<Pointer<Pointer<Void>>>();
            try {
              final GpuAdapterInfo? info =
                  _describe(arena, adapter, index, iidAdapter3);
              if (info != null) out.add(info);
            } finally {
              _release(adapter);
            }
          }
        } finally {
          _release(factory);
        }
        return out;
      });

  GpuAdapterInfo? _describe(
      Arena arena,
      Pointer<Pointer<Pointer<Void>>> adapter,
      int index,
      Pointer<_Guid> iidAdapter3) {
    final Pointer<_AdapterDesc1> desc = arena<_AdapterDesc1>();
    final int hr =
        _vtable<_HResult Function(Pointer<Void>, Pointer<_AdapterDesc1>)>(
                adapter, 10)
            .asFunction<int Function(Pointer<Void>, Pointer<_AdapterDesc1>)>()(
      adapter.cast<Void>(),
      desc,
    );
    if (hr < 0) return null;
    final _AdapterDesc1 d = desc.ref;
    final List<int> name = <int>[];
    for (int i = 0; i < 128; i++) {
      final int c = d.description[i];
      if (c == 0) break;
      name.add(c);
    }
    int? budget;
    int? usage;
    final Pointer<Pointer<Void>> adapter3Out = arena<Pointer<Void>>();
    final int qi = _vtable<
                _HResult Function(Pointer<Void>, Pointer<_Guid>,
                    Pointer<Pointer<Void>>)>(adapter, 0)
            .asFunction<
                int Function(
                    Pointer<Void>, Pointer<_Guid>, Pointer<Pointer<Void>>)>()(
        adapter.cast<Void>(), iidAdapter3, adapter3Out);
    if (qi >= 0 && adapter3Out.value != nullptr) {
      final Pointer<Pointer<Pointer<Void>>> adapter3 =
          adapter3Out.value.cast<Pointer<Pointer<Void>>>();
      try {
        final Pointer<_QueryVideoMemoryInfo> mem =
            arena<_QueryVideoMemoryInfo>();
        // NodeIndex 0，DXGI_MEMORY_SEGMENT_GROUP_LOCAL = 0。
        final int q = _vtable<
                _HResult Function(Pointer<Void>, Uint32, Int32,
                    Pointer<_QueryVideoMemoryInfo>)>(adapter3, 14)
            .asFunction<
                int Function(
                    Pointer<Void>, int, int, Pointer<_QueryVideoMemoryInfo>)>()(
          adapter3.cast<Void>(),
          0,
          0,
          mem,
        );
        if (q >= 0) {
          budget = mem.ref.budget;
          usage = mem.ref.currentUsage;
        }
      } finally {
        _release(adapter3);
      }
    }
    return GpuAdapterInfo(
      index: index,
      description: String.fromCharCodes(name),
      vendorId: d.vendorId,
      luid: (d.luidHigh << 32) | d.luidLow,
      isSoftware: (d.flags & _kDxgiAdapterFlagSoftware) != 0,
      dedicatedVideoMemory: d.dedicatedVideoMemory,
      budget: budget,
      currentUsage: usage,
    );
  }
}
