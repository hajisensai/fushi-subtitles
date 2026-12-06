import 'dart:io';
import 'dart:isolate';

import 'package:fushi_asr_onnx_ffi/asr_onnx_ffi.dart';
import 'package:fushi_asr_onnx_ffi/src/ort_process_state.dart';
import 'package:test/test.dart';

/// 进程级 ORT 状态（Flutter 插件时代由插件的 C++ 单例天然提供：`selectRuntime` /
/// `getRuntimeInfo` 的 `loaded` / `selectedPath`、CUDA 注册表）。dart:ffi 后端里
/// 每个 isolate 的 Dart 静态各是一份，所以这组用例的判据是**跨 isolate**可见。
void _writeFromOtherIsolate(String value) {
  OrtProcessState.locked((OrtSharedState s) {
    s.cudaDir = value;
    s.cudaGeneration = s.cudaGeneration + 1;
  });
}

int _readGenerationFromOtherIsolate(void _) =>
    OrtProcessState.locked((OrtSharedState s) => s.cudaGeneration);

void main() {
  group('Windows 进程级共享',
      skip: Platform.isWindows ? null : '只有 Windows 有多份 core', () {
    test('别的 isolate 写的值，本 isolate 读得到；反之亦然', () async {
      final int before = OrtProcessState.snapshot().cudaGeneration;
      final String original = OrtProcessState.snapshot().cudaDir;
      addTearDown(() =>
          OrtProcessState.locked((OrtSharedState s) => s.cudaDir = original));
      await Isolate.run(() => _writeFromOtherIsolate(r'D:\某处\cuda'));
      final OrtStateSnapshot after = OrtProcessState.snapshot();
      expect(after.cudaDir, r'D:\某处\cuda', reason: '非 ASCII 路径原样往返');
      expect(after.cudaGeneration, before + 1);
      OrtProcessState.locked(
          (OrtSharedState s) => s.cudaGeneration = s.cudaGeneration + 1);
      expect(await Isolate.run(() => _readGenerationFromOtherIsolate(null)),
          before + 2);
    });

    test('多个 isolate 并发加计数不丢更新（锁有效）', () async {
      final int before = OrtProcessState.snapshot().cudaGeneration;
      await Future.wait(<Future<void>>[
        for (int i = 0; i < 8; i++)
          Isolate.run(() {
            for (int j = 0; j < 200; j++) {
              OrtProcessState.locked((OrtSharedState s) =>
                  s.cudaGeneration = s.cudaGeneration + 1);
            }
          }),
      ]);
      expect(OrtProcessState.snapshot().cudaGeneration, before + 1600);
    });

    test('路径超长时拒绝写入，而不是截断成另一条路径', () {
      expect(
          () => OrtProcessState.locked(
              (OrtSharedState s) => s.cudaDir = 'x' * 4000),
          throwsArgumentError);
    });
  });

  group('core 选择（内存实现，逻辑与平台无关的部分）', () {
    late OrtSharedState state;
    setUp(() {
      state = newInMemoryOrtSharedState();
      OrtProcessState.debugOverride = state;
    });
    tearDown(() => OrtProcessState.debugOverride = null);

    test('runtimeInfo 不绑定 ORT，只读进程状态', () {
      expect(OrtRuntime.runtimeInfo().loaded, isFalse);
      state
        ..boundCorePath = r'C:\app\onnxruntime.dll'
        ..boundVersion = '1.31.0'
        ..selectedCorePath = '';
      final OrtRuntimeInfo info = OrtRuntime.runtimeInfo();
      expect(info.loaded, isTrue);
      expect(info.version, '1.31.0');
      expect(info.boundPath, r'C:\app\onnxruntime.dll');
      expect(info.selectedPath, isEmpty);
    });

    test('已绑定后：同一路径回 ok，换别的要重启', () {
      if (!Platform.isWindows) {
        expect(OrtRuntime.selectCore('/x').ok, isFalse);
        return;
      }
      state
        ..boundCorePath = r'C:\App\onnxruntime.dll'
        ..boundVersion = '1.31.0';
      expect(OrtRuntime.selectCore(r'c:/app/ONNXRUNTIME.dll').ok, isTrue);
      final OrtCoreSelection other =
          OrtRuntime.selectCore(r'D:\gpu\directml\onnxruntime.dll');
      expect(other.ok, isFalse);
      expect(other.error, contains('重启'));
      expect(state.selectedCorePath, isEmpty);
    });

    test('选一份装不上的 core：报错且不写进进程状态', () {
      if (!Platform.isWindows) return;
      final OrtCoreSelection r =
          OrtRuntime.selectCore(r'Z:\definitely\missing\onnxruntime.dll');
      expect(r.ok, isFalse);
      expect(r.error, contains('LoadLibrary'));
      expect(state.selectedCorePath, isEmpty);
    });
  });

  test('samePath：Windows 不分大小写、不分正反斜杠（selectCore / CUDA 换目录判据）', () {
    if (Platform.isWindows) {
      expect(
          OrtRuntime.samePath(
              'C:/Ort/DML/onnxruntime.dll', r'c:\ort\dml\ONNXRUNTIME.dll'),
          isTrue);
      expect(OrtRuntime.samePath(r'C:\a\b', r'C:\ab'), isFalse);
      expect(OrtRuntime.samePath('C:/a/b', r'C:\ab'), isFalse);
    } else {
      expect(OrtRuntime.samePath('/a/b', '/a/b'), isTrue);
      expect(OrtRuntime.samePath('/a/b', '/A/b'), isFalse);
    }
  });
}
