import 'dart:io';

import 'package:fushi_asr_onnx_ffi/asr_onnx_ffi.dart';
import 'package:test/test.dart';

/// 选卡规则与 Flutter 插件 Windows 分支（PATCHES delta 10 / 16，
/// `getDeviceMemoryInfo`）逐条等价：显式序号 > CUDA 已注册时 LUID > NVIDIA 硬件
/// 适配器 > 适配器 0。
GpuAdapterInfo _adapter(
  int index, {
  int vendor = 0x8086,
  int luid = 0,
  bool software = false,
  int? budget = 1 << 30,
}) =>
    GpuAdapterInfo(
      index: index,
      description: 'adapter $index',
      vendorId: vendor,
      luid: luid,
      isSoftware: software,
      dedicatedVideoMemory: 0,
      budget: budget,
    );

void main() {
  // 混合显卡笔记本：0 = 核显，1 = N 卡，2 = WARP。
  final List<GpuAdapterInfo> hybrid = <GpuAdapterInfo>[
    _adapter(0, vendor: 0x8086, luid: 0x11, budget: 512 << 20),
    _adapter(1, vendor: kNvidiaPciVendorId, luid: 0x22, budget: 11 << 30),
    _adapter(2, vendor: 0x1414, luid: 0x33, software: true),
  ];

  test('没注册 CUDA：适配器 0（DirectML 的设备 0）', () {
    final GpuDeviceMemory? m = pickGpuMemoryAdapter(hybrid);
    expect(m!.adapter.index, 0);
    expect(m.selection, GpuAdapterSelection.defaultAdapter);
  });

  test('显式序号就是那块 DXGI 适配器（哪怕注册了 CUDA、哪怕是软件适配器）', () {
    expect(
        pickGpuMemoryAdapter(hybrid, explicitIndex: 2, cudaActive: true)!
            .adapter
            .index,
        2);
    expect(pickGpuMemoryAdapter(hybrid, explicitIndex: 2)!.isSoftware, isTrue);
    expect(pickGpuMemoryAdapter(hybrid, explicitIndex: 7), isNull);
  });

  test('注册了 CUDA：按 CUDA 设备 0 的 LUID 配 DXGI 适配器', () {
    final GpuDeviceMemory? m =
        pickGpuMemoryAdapter(hybrid, cudaActive: true, cudaLuid: 0x22);
    expect(m!.adapter.index, 1);
    expect(m.selection, GpuAdapterSelection.cudaLuid);
  });

  test('LUID 配不上：第一块 NVIDIA 硬件适配器（BUG：核显预算撑爆 N 卡）', () {
    final GpuDeviceMemory? m =
        pickGpuMemoryAdapter(hybrid, cudaActive: true, cudaLuid: 0x99);
    expect(m!.adapter.index, 1);
    expect(m.selection, GpuAdapterSelection.cudaVendor);
    expect(
        pickGpuMemoryAdapter(hybrid, cudaActive: true)!.selection,
        GpuAdapterSelection.cudaVendor);
  });

  test('NVIDIA 只有软件 / 查不了显存的：退回适配器 0', () {
    final List<GpuAdapterInfo> noNvidia = <GpuAdapterInfo>[
      _adapter(0, luid: 0x11),
      _adapter(1, vendor: kNvidiaPciVendorId, software: true),
      _adapter(2, vendor: kNvidiaPciVendorId, budget: null),
    ];
    final GpuDeviceMemory? m = pickGpuMemoryAdapter(noNvidia, cudaActive: true);
    expect(m!.adapter.index, 0);
    expect(m.selection, GpuAdapterSelection.defaultAdapter);
  });

  test('选中的那块查不了显存就是「未知」（null），不当成 0', () {
    expect(pickGpuMemoryAdapter(<GpuAdapterInfo>[_adapter(0, budget: null)]),
        isNull);
    expect(pickGpuMemoryAdapter(const <GpuAdapterInfo>[]), isNull);
  });

  group('真机 DXGI', skip: Platform.isWindows ? null : '只有 Windows 有 DXGI', () {
    test('枚举到至少一块适配器；硬件适配器带显存预算', () {
      final List<GpuAdapterInfo> adapters = enumerateGpuAdapters();
      expect(adapters, isNotEmpty);
      expect(adapters.first.index, 0);
      for (final GpuAdapterInfo a in adapters) {
        expect(a.description, isNotEmpty);
        if (!a.isSoftware) {
          expect(a.budget, isNotNull, reason: '$a 没有 IDXGIAdapter3');
          expect(a.budget, greaterThan(0));
        }
      }
      // Windows 恒有 Microsoft Basic Render Driver（WARP）。
      expect(adapters.where((GpuAdapterInfo a) => a.isSoftware), isNotEmpty);
    });

    test('queryGpuDeviceMemory 不绑定 ORT，答的是适配器 0', () {
      final GpuDeviceMemory? m = queryGpuDeviceMemory();
      expect(m, isNotNull);
      expect(m!.adapter.index, 0);
      expect(queryGpuDeviceMemory(adapterIndex: 0)!.selection,
          GpuAdapterSelection.explicit);
    });
  });

  test('非 Windows：没有适配器，预算未知', () {
    if (Platform.isWindows) return;
    expect(enumerateGpuAdapters(), isEmpty);
    expect(queryGpuDeviceMemory(), isNull);
  });
}
