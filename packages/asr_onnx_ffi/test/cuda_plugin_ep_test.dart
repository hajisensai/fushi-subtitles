import 'dart:io';

import 'package:fushi_asr_core/asr_core.dart';
import 'package:fushi_asr_onnx_ffi/asr_onnx_ffi.dart';
import 'package:test/test.dart';

/// CUDA 插件 EP 的注册 / 空闲回收语义，与 Flutter 插件 Windows 分支
/// （PATCHES delta 13 `registerCudaRuntime`、delta 18 空闲回收）逐条对照。
void main() {
  group('空闲回收延迟（ASR_ORT_CUDA_IDLE_MS）', () {
    test('缺省 60 s；0 = 永不；非法值回缺省', () {
      expect(CudaPluginEp.idleReleaseDelay(const <String, String>{}),
          kCudaIdleReleaseDefault);
      expect(kCudaIdleReleaseDefault, const Duration(seconds: 60));
      expect(
          CudaPluginEp.idleReleaseDelay(
              const <String, String>{kCudaIdleReleaseEnv: '0'}),
          isNull);
      expect(
          CudaPluginEp.idleReleaseDelay(
              const <String, String>{kCudaIdleReleaseEnv: '1500'}),
          const Duration(milliseconds: 1500));
      expect(
          CudaPluginEp.idleReleaseDelay(
              const <String, String>{kCudaIdleReleaseEnv: 'soon'}),
          kCudaIdleReleaseDefault);
    });
  });

  group('回收判定', () {
    const Duration idle = Duration(seconds: 60);
    int wait({
      bool loaded = true,
      int open = 0,
      int lastClose = 1000,
      int now = 1000,
      Duration? idleFor = idle,
    }) =>
        CudaPluginEp.idleReleaseWaitMs(
          loaded: loaded,
          openSessions: open,
          lastCloseMs: lastClose,
          nowMs: now,
          idle: idleFor,
        );

    test('最后一个会话刚关：还要等满空闲期', () {
      expect(wait(), 60000);
      expect(wait(now: 31000), 30000);
    });

    test('空闲期满且期间没有新会话：现在回收', () {
      expect(wait(now: 61000), 0);
      expect(wait(now: 99999), 0);
    });

    test('期间又开了会话 / 插件没装 / 永不回收：不回收', () {
      expect(wait(open: 1, now: 99999), -1);
      expect(wait(loaded: false, now: 99999), -1);
      expect(wait(idleFor: null, now: 99999), -1);
    });

    test('期间开过又关了会话：从新的关闭时刻重新计时', () {
      expect(wait(lastClose: 50000, now: 61000), 49000);
    });
  });

  test('PATH 判重不分大小写、忽略尾部分隔符', () {
    expect(
        CudaPluginEp.debugPathContains(
            r'C:\Windows;D:\gpu\cuda13\;E:\x', r'd:\GPU\cuda13'),
        isTrue);
    expect(CudaPluginEp.debugPathContains(r'C:\Windows', r'D:\gpu'), isFalse);
  });

  test('非 Windows 或未注册时 acquireLease 返回 null', () {
    expect(CudaPluginEp.acquireLease(), isNull);
  });

  group('Windows', skip: Platform.isWindows ? null : '插件 EP 只在 Windows 上走', () {
    test('空目录 / 缺插件库：失败且不留半注册状态', () {
      final CudaRegistration empty = CudaPluginEp.register('  ');
      expect(empty.ok, isFalse);
      expect(empty.error, contains('empty'));
      final Directory dir = Directory.systemTemp.createTempSync('cuda-ep-');
      addTearDown(() => dir.deleteSync(recursive: true));
      final CudaRegistration missing;
      try {
        missing = CudaPluginEp.register(dir.path);
      } on OrtRuntimeUnavailable catch (error) {
        markTestSkipped('没有可用的 onnxruntime：$error');
        return;
      }
      expect(missing.ok, isFalse);
      expect(missing.error, contains(kCudaPluginLibraryFileName));
      expect(CudaPluginEp.isRegistered, isFalse);
      expect(CudaPluginEp.debugState().cudaDir, isEmpty);
    });

    test('没注册时 release 什么都不做', () {
      final CudaRelease r = CudaPluginEp.release();
      expect(r.released, isFalse);
      expect(r.refused, isFalse);
    });

    // 真注册要下载好的官方 CUDA 插件目录（约 0.9 GB）：设
    // ASR_CUDA_PLUGIN_DIR 指向它才跑。
    final String? pluginDir = Platform.environment['ASR_CUDA_PLUGIN_DIR'];
    test(
        '真注册：设备数 > 0、availableAcceleratedProviders 含 cuda、'
        '会话占位 / acquireLease → 关会话 → release 卸库并重置上下文、再建会话自动重装', () async {
      final CudaRegistration reg = CudaPluginEp.register(pluginDir!);
      expect(reg.ok, isTrue, reason: '${reg.error}');
      expect(reg.deviceCount, greaterThan(0));
      expect(CudaPluginEp.register(pluginDir).ok, isTrue, reason: '同目录幂等');
      expect(CudaPluginEp.register(Directory.systemTemp.path).ok, isFalse,
          reason: '换目录要重启');
      final FfiOnnxSessionFactory factory = FfiOnnxSessionFactory();
      expect(await factory.availableAcceleratedProviders(),
          contains(OnnxExecutionProvider.cuda));
      final OnnxSession s = await factory.createSession(
          'test/fixtures/greedy_tiny_decoder.onnx',
          providers: const <OnnxExecutionProvider>[OnnxExecutionProvider.cuda]);
      expect(CudaPluginEp.debugState().openCudaSessions, 1);
      final CudaSessionLease? externalLease = CudaPluginEp.acquireLease();
      expect(externalLease, isNotNull);
      expect(CudaPluginEp.debugState().openCudaSessions, 2);
      expect(CudaPluginEp.release().refused, isTrue);
      await s.close();
      expect(CudaPluginEp.debugState().openCudaSessions, 1);
      expect(CudaPluginEp.release().refused, isTrue,
          reason: '外部租约未释放时不能卸载 CUDA 插件');
      externalLease!.dispose();
      externalLease.dispose(); // 幂等
      expect(CudaPluginEp.debugState().openCudaSessions, 0);
      final CudaRelease released = CudaPluginEp.release();
      expect(released.released, isTrue);
      expect(released.contextReset, isTrue, reason: '${released.error}');
      expect(CudaPluginEp.isRegistered, isTrue, reason: '注册信息保留');
      final CudaSessionLease? reloadedLease = CudaPluginEp.acquireLease();
      expect(reloadedLease, isNotNull);
      expect(CudaPluginEp.debugState().cudaLoaded, isTrue);
      reloadedLease!.close();
      final OnnxSession again = await factory.createSession(
          'test/fixtures/greedy_tiny_decoder.onnx',
          providers: const <OnnxExecutionProvider>[OnnxExecutionProvider.cuda]);
      await again.close();
    }, skip: pluginDir == null ? '没设 ASR_CUDA_PLUGIN_DIR' : null);
  });
}
