import 'dart:io';

import 'package:fushi_asr_onnx_ffi/asr_onnx_ffi.dart';
import 'package:test/test.dart';

/// 与 Flutter 插件 `probeCuda`（PATCHES delta 13）等价：只装 System32 的
/// nvcuda.dll，回 `{driverVersion, devices[], error}`，没有驱动不是异常。
void main() {
  test('smVersion 把计算能力合成一个可比较的整数', () {
    const CudaDevice ada = CudaDevice(
        index: 0,
        name: 'x',
        computeMajor: 8,
        computeMinor: 9,
        totalMemBytes: 0);
    const CudaDevice blackwell = CudaDevice(
        index: 0,
        name: 'y',
        computeMajor: 12,
        computeMinor: 0,
        totalMemBytes: 0);
    expect(ada.smVersion, 89);
    expect(blackwell.smVersion, 120);
  });

  test('非 Windows 回 unsupported', () {
    if (Platform.isWindows) return;
    final CudaProbe probe = CudaDriver.probe();
    expect(probe.driverVersion, isNull);
    expect(probe.devices, isEmpty);
    expect(probe.error, isNotNull);
    expect(CudaDriver.deviceLuid(0), isNull);
  });

  group('Windows 真机', skip: Platform.isWindows ? null : '只有 Windows', () {
    test('探测从不抛；有驱动就有版本，有设备就有名字与计算能力', () {
      final CudaProbe probe = CudaDriver.probe();
      if (probe.driverVersion == null) {
        expect(probe.devices, isEmpty);
        expect(probe.error, isNotNull);
        return;
      }
      expect(probe.driverVersion, greaterThan(0));
      for (final CudaDevice d in probe.devices) {
        expect(d.name, isNotEmpty);
        expect(d.smVersion, greaterThanOrEqualTo(30));
        expect(d.totalMemBytes, greaterThan(0));
      }
    });

    test('CUDA 设备 0 的 LUID 能在 DXGI 里配到同一块 N 卡', () {
      final CudaProbe probe = CudaDriver.probe();
      if (probe.devices.isEmpty) {
        markTestSkipped('本机没有 CUDA 设备：${probe.error}');
        return;
      }
      final int? luid = CudaDriver.deviceLuid(0);
      expect(luid, isNotNull);
      final List<GpuAdapterInfo> matched = enumerateGpuAdapters()
          .where((GpuAdapterInfo a) => a.luid == luid)
          .toList();
      expect(matched, hasLength(1), reason: 'LUID $luid 在 DXGI 里没有对应适配器');
      expect(matched.single.vendorId, kNvidiaPciVendorId);
      final GpuDeviceMemory? picked = pickGpuMemoryAdapter(
          enumerateGpuAdapters(),
          cudaActive: true,
          cudaLuid: luid);
      expect(picked!.selection, GpuAdapterSelection.cudaLuid);
    });
  });
}
