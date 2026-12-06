@Tags(<String>['ort'])
library;

import 'dart:typed_data';

import 'package:fushi_asr_core/asr_core.dart';
import 'package:fushi_asr_onnx_ffi/asr_onnx_ffi.dart';
import 'package:test/test.dart';

/// RunAsync 执行（Flutter 插件 Windows 分支 PATCHES delta 9 / 11 的对应物：Run 不占
/// 调用方线程，GPU 会话共一条队列、CPU 会话各一条）与输入名对齐钩子（插件后端
/// `resolveInputs` / 服务端 `OcrInputResolvingSessionFactory` 的合并点）。
String? _skipReason() {
  try {
    OrtRuntime.instance();
    return null;
  } on OrtRuntimeUnavailable catch (error) {
    return '没有可用的 onnxruntime：$error';
  }
}

Map<String, OnnxTensor> _input(List<int> ids) => <String, OnnxTensor>{
      'y': OnnxTensor.int64(Int64List.fromList(ids), <int>[ids.length ~/ 2, 2]),
    };

void main() {
  final String? skip = _skipReason();
  const String decoderPath = 'test/fixtures/greedy_tiny_decoder.onnx';
  const List<OnnxExecutionProvider> cpu = <OnnxExecutionProvider>[
    OnnxExecutionProvider.cpu,
  ];

  group('FFI 会话执行', skip: skip, () {
    test('RunAsync（多线程会话）与同步 Run（单线程会话）结果逐位相同', () async {
      final FfiOnnxSessionFactory factory = FfiOnnxSessionFactory();
      final OnnxSession asyncSession = await factory.createSession(decoderPath,
          providers: cpu, intraOpNumThreads: 2);
      final OnnxSession syncSession = await factory.createSession(decoderPath,
          providers: cpu, intraOpNumThreads: 1);
      addTearDown(asyncSession.close);
      addTearDown(syncSession.close);
      final Map<String, OnnxTensor> a =
          await asyncSession.run(_input(<int>[0, 1, 1, 0, 1, 1]));
      final Map<String, OnnxTensor> b =
          await syncSession.run(_input(<int>[0, 1, 1, 0, 1, 1]));
      expect(a['decoder_out']!.shape, b['decoder_out']!.shape);
      expect(a['decoder_out']!.floatData, b['decoder_out']!.floatData);
    });

    test('同一会话并发提交：各自拿回自己的结果（FIFO，不串）', () async {
      final FfiOnnxSessionFactory factory = FfiOnnxSessionFactory();
      final OnnxSession s = await factory.createSession(decoderPath,
          providers: cpu, intraOpNumThreads: 2);
      addTearDown(s.close);
      final List<List<int>> inputs = <List<int>>[
        for (int i = 0; i < 16; i++) <int>[i % 4, (i + 1) % 4],
      ];
      final List<Map<String, OnnxTensor>> expected = <Map<String, OnnxTensor>>[
        for (final List<int> ids in inputs) await s.run(_input(ids)),
      ];
      final List<Map<String, OnnxTensor>> concurrent =
          await Future.wait(<Future<Map<String, OnnxTensor>>>[
        for (final List<int> ids in inputs) s.run(_input(ids)),
      ]);
      for (int i = 0; i < inputs.length; i++) {
        expect(concurrent[i]['decoder_out']!.floatData,
            expected[i]['decoder_out']!.floatData,
            reason: '第 $i 个结果串了');
      }
    });

    test('close 等在途的 Run 跑完再释放会话', () async {
      final FfiOnnxSessionFactory factory = FfiOnnxSessionFactory();
      final OnnxSession s = await factory.createSession(decoderPath,
          providers: cpu, intraOpNumThreads: 2);
      final List<Future<Map<String, OnnxTensor>>> runs =
          <Future<Map<String, OnnxTensor>>>[
        for (int i = 0; i < 8; i++) s.run(_input(<int>[0, 1])),
      ];
      await s.close();
      final List<Map<String, OnnxTensor>> done = await Future.wait(runs);
      expect(done, hasLength(8));
      await expectLater(s.run(_input(<int>[0, 1])), throwsStateError);
    });

    test('输入名对齐钩子在 run 前生效、拿到的是会话真实输入名', () async {
      List<String>? seen;
      final FfiOnnxSessionFactory factory = FfiOnnxSessionFactory(
        resolveInputs: (Map<String, OnnxTensor> inputs, List<String> names) {
          seen = names;
          return <String, OnnxTensor>{names.single: inputs.values.single};
        },
      );
      final OnnxSession s =
          await factory.createSession(decoderPath, providers: cpu);
      addTearDown(s.close);
      final Map<String, OnnxTensor> out = await s.run(<String, OnnxTensor>{
        'pixel_values':
            OnnxTensor.int64(Int64List.fromList(<int>[0, 1]), <int>[1, 2]),
      });
      expect(seen, <String>['y']);
      expect(out['decoder_out']!.shape, <int>[1, 4]);
    });

    test('Run 失败照常抛 OrtException，会话还能继续用', () async {
      final OnnxSession s = await FfiOnnxSessionFactory()
          .createSession(decoderPath, providers: cpu, intraOpNumThreads: 2);
      addTearDown(s.close);
      await expectLater(
          s.run(<String, OnnxTensor>{
            'y': OnnxTensor.int64(
                Int64List.fromList(<int>[0, 1, 2]), <int>[1, 3]),
          }),
          throwsA(isA<OrtException>()));
      expect((await s.run(_input(<int>[0, 1])))['decoder_out'], isNotNull);
    });

    test('本进程绑定的 core 记进进程状态（之后每个 isolate 都只认它）', () {
      OrtRuntime.instance();
      final OrtRuntimeInfo info = OrtRuntime.runtimeInfo();
      expect(info.loaded, isTrue);
      expect(info.version, OrtRuntime.instance().versionString);
      expect(info.boundPath, OrtRuntime.instance().libraryPath);
    });
  });
}
