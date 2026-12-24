import 'dart:io';

import 'package:test/test.dart';
import 'package:fushi_asr_core/src/asr/asr_engine.dart';
import 'package:fushi_asr_core/src/asr/asr_model_manifest.dart';
import 'package:fushi_asr_core/src/asr/asr_model_store.dart';
import 'package:fushi_asr_core/src/asr/asr_transcribe_job.dart';
import 'package:fushi_asr_core/src/asr/asr_transcribe_isolate.dart';
import 'package:fushi_asr_core/src/asr/asr_transcription_service.dart';
import 'package:fushi_asr_core/src/onnx/onnx_inference.dart';
import 'package:path/path.dart' as p;

/// 只覆盖 EP 探测：可让探测抛错（模拟有 GPU 的机器 ORT 探测本身失败）。
class _ProbeFactory implements OnnxSessionFactory {
  _ProbeFactory({
    this.error,
    this.providers = const <OnnxExecutionProvider>{},
    this.budgetBytes,
  });

  /// 非 null 时探测抛它；null 时返回 [providers]（默认「没有加速 EP」）。
  final Error? error;
  final Set<OnnxExecutionProvider> providers;
  final int? budgetBytes;
  int probeCalls = 0;

  @override
  Future<Set<OnnxExecutionProvider>> availableAcceleratedProviders() async {
    probeCalls++;
    final Error? e = error;
    if (e != null) throw e;
    return providers;
  }

  @override
  Future<int?> deviceMemoryBudgetBytes() async => budgetBytes;

  /// 本组用例只走 `plan()`，不建会话。真被调到说明用例走错了路径，直接炸。
  @override
  Future<OnnxSession> createSession(
    String modelPath, {
    required List<OnnxExecutionProvider> providers,
    void Function(OnnxProviderResolution resolution)? onProviderResolved,
    int? intraOpNumThreads,
    Map<String, int>? freeDimensionOverrides,
  }) async =>
      throw UnimplementedError('_ProbeFactory 只覆盖 EP 探测');
}

/// 进程内路径（`runInIsolate: false`）不会用到它——[AsrTranscriptionService] 的
/// `loader ?? AsrEngineLoader(factory: backend.buildFactory())` 只在没传 loader
/// 时求值。真被调到说明装配错了。
OnnxSessionFactory _unusedFactory() =>
    throw UnimplementedError('本用例不该在 isolate 里建后端');

void main() {
  late Directory tmp;

  setUp(() async {
    tmp = await Directory.systemTemp.createTemp('asr_service_test_');
  });
  tearDown(() async {
    if (tmp.existsSync()) await tmp.delete(recursive: true);
  });

  AsrTranscriptionService service(_ProbeFactory factory) =>
      AsrTranscriptionService(
        audioProfile: AsrAudioProfile.cleanSpeech,
        backend: const AsrIsolateBackend(buildFactory: _unusedFactory),
        loader: AsrEngineLoader(factory: factory),
        openStore: (AsrLanguage l, AsrAudioProfile p) async =>
            AsrModelStore(tmp, asrModelPackFor(l, profile: p)),
        jobsRoot: () async => tmp,
        runInIsolate: false,
      );

  group('plan：EP 探测失败不吞（A5）', () {
    test('探测抛错 → 按 CPU 推荐 int8，且 probeError 带原因', () async {
      final _ProbeFactory factory = _ProbeFactory(
        error: StateError('DirectML.dll not found'),
      );
      final AsrTranscribePlan plan = await service(factory).plan(
        language: AsrLanguage.japanese,
        preference: AsrAccelerationPreference.auto,
      );
      expect(factory.probeCalls, 1);
      expect(plan.variant, AsrEncoderVariant.int8);
      expect(plan.expectedProvider, OnnxExecutionProvider.cpu);
      expect(plan.probeError, isNotNull);
      expect(plan.probeError, contains('DirectML.dll not found'));
    });

    test('探测正常（无加速 EP）→ probeError 为 null', () async {
      final _ProbeFactory factory = _ProbeFactory();
      final AsrTranscribePlan plan = await service(factory).plan(
        language: AsrLanguage.japanese,
        preference: AsrAccelerationPreference.auto,
      );
      expect(factory.probeCalls, 1);
      expect(plan.variant, AsrEncoderVariant.int8);
      expect(plan.probeError, isNull);
    });

    test('cpuOnly 不探测：即使探测会抛也不算探测失败', () async {
      final _ProbeFactory factory = _ProbeFactory(error: StateError('boom'));
      final AsrTranscribePlan plan = await service(factory).plan(
        language: AsrLanguage.english,
        preference: AsrAccelerationPreference.cpuOnly,
      );
      expect(factory.probeCalls, 0);
      expect(plan.variant, AsrEncoderVariant.int8);
      expect(plan.probeError, isNull);
      expect(plan.language, AsrLanguage.english);
    });
  });

  group('plan：已在盘的可用变体优先，「装没装」不随显存预算翻转（BUG-4128）', () {
    // 视频字幕用的日语混音包（Parakeet，fp32 门槛 4 GiB）。
    AsrTranscriptionService mixed(_ProbeFactory factory) =>
        AsrTranscriptionService(
          audioProfile: AsrAudioProfile.mixedAudio,
          backend: const AsrIsolateBackend(buildFactory: _unusedFactory),
          loader: AsrEngineLoader(factory: factory),
          openStore: (AsrLanguage l, AsrAudioProfile p) async =>
              AsrModelStore(tmp, asrModelPackFor(l, profile: p)),
          jobsRoot: () async => tmp,
          runInIsolate: false,
        );

    void install(AsrEncoderVariant variant) {
      final AsrModelPack pack = asrModelPackFor(
        AsrLanguage.japanese,
        profile: AsrAudioProfile.mixedAudio,
      );
      for (final AsrModelFile f in pack.filesFor(variant)) {
        File(p.join(tmp.path, f.fileName)).writeAsBytesSync(<int>[1]);
      }
    }

    // 预算够 fp32 · DirectML 的那天。只有 Windows 的策略会因 DirectML 推荐 fp32，
    // 别的平台推荐恒为 int8——断言对两种推荐都成立，Windows 上再多核推荐值。
    _ProbeFactory bigBudget() => _ProbeFactory(
          providers: const <OnnxExecutionProvider>{
            OnnxExecutionProvider.directml,
          },
          budgetBytes: 12 * 1024 * 1024 * 1024,
        );

    test('前一晚只下了 int8、今天预算够 fp32 → 仍判已就绪，规划 int8 · CPU', () async {
      install(AsrEncoderVariant.int8);
      final AsrTranscribePlan plan = await mixed(bigBudget()).plan(
        language: AsrLanguage.japanese,
        preference: AsrAccelerationPreference.auto,
      );
      expect(plan.modelReady, isTrue);
      expect(plan.variant, AsrEncoderVariant.int8);
      expect(plan.expectedProvider, OnnxExecutionProvider.cpu);
      if (Platform.isWindows) {
        expect(plan.recommendedVariant, AsrEncoderVariant.fp32);
      }
    });

    test('什么都没下 → 规划推荐的那个，未就绪', () async {
      final AsrTranscribePlan plan = await mixed(bigBudget()).plan(
        language: AsrLanguage.japanese,
        preference: AsrAccelerationPreference.auto,
      );
      expect(plan.modelReady, isFalse);
      expect(plan.variant, plan.recommendedVariant);
    });

    test('两个变体都在盘 → 用推荐的', () async {
      install(AsrEncoderVariant.int8);
      install(AsrEncoderVariant.fp32);
      final AsrTranscribePlan plan = await mixed(bigBudget()).plan(
        language: AsrLanguage.japanese,
        preference: AsrAccelerationPreference.auto,
      );
      expect(plan.modelReady, isTrue);
      expect(plan.variant, plan.recommendedVariant);
      if (Platform.isWindows) {
        expect(plan.variant, AsrEncoderVariant.fp32);
        expect(plan.expectedProvider, OnnxExecutionProvider.directml);
      }
    });

    test('歌曲：混音包在盘但缺分离模型 → 未就绪；补上分离模型 → 就绪', () async {
      install(AsrEncoderVariant.int8);
      AsrTranscriptionService song() => AsrTranscriptionService(
            audioProfile: AsrAudioProfile.song,
            backend: const AsrIsolateBackend(buildFactory: _unusedFactory),
            loader: AsrEngineLoader(factory: _ProbeFactory()),
            openStore: (AsrLanguage l, AsrAudioProfile p) async =>
                AsrModelStore(tmp, asrModelPackFor(l, profile: p)),
            jobsRoot: () async => tmp,
            runInIsolate: false,
          );
      final AsrTranscribePlan before = await song().plan(
        language: AsrLanguage.japanese,
        preference: AsrAccelerationPreference.cpuOnly,
      );
      expect(before.modelReady, isFalse);
      File(p.join(tmp.path, kAsrVocalSeparatorFile.fileName))
          .writeAsBytesSync(<int>[1]);
      final AsrTranscribePlan after = await song().plan(
        language: AsrLanguage.japanese,
        preference: AsrAccelerationPreference.cpuOnly,
      );
      expect(after.modelReady, isTrue);
      expect(after.variant, AsrEncoderVariant.int8);
    });

    test('plan 透传显存预算与模型门槛（供 UI 展示显存不足原因）', () async {
      const int budget7GiB = 7 * 1024 * 1024 * 1024;
      final AsrTranscribePlan lowBudget = await mixed(
        _ProbeFactory(
          providers: const <OnnxExecutionProvider>{OnnxExecutionProvider.cuda},
          budgetBytes: budget7GiB,
        ),
      ).plan(
        language: AsrLanguage.french, // Omnilingual 1B，门槛 8 GiB
        preference: AsrAccelerationPreference.auto,
      );
      expect(lowBudget.vramRequiredBytes, 8 * 1024 * 1024 * 1024);
      expect(lowBudget.vramBudgetBytes, budget7GiB);
      expect(lowBudget.recommendedVariant, AsrEncoderVariant.int8);

      final AsrTranscribePlan noThreshold = await service(
        _ProbeFactory(
          providers: const <OnnxExecutionProvider>{OnnxExecutionProvider.cuda},
          budgetBytes: budget7GiB,
        ),
      ).plan(
        language: AsrLanguage.japanese, // cleanSpeech ReazonSpeech，无显存门槛
        preference: AsrAccelerationPreference.auto,
      );
      expect(noThreshold.vramRequiredBytes, isNull);
      expect(noThreshold.vramBudgetBytes, isNull);
    });
  });

  group('jobIdFor：文件名 + 字节数 + 模型包 id（A7 纯函数守卫）', () {
    File write(String dir, String name, int bytes) {
      final Directory d = Directory(p.join(tmp.path, dir))
        ..createSync(recursive: true);
      return File(p.join(d.path, name))
        ..writeAsBytesSync(List<int>.filled(bytes, 0x41));
    }

    test('同名同字节数、不同目录 → 同 id（与绝对路径无关）', () {
      final File a = write('a', '第01巻.m4b', 100);
      final File b = write('b', '第01巻.m4b', 100);
      final String ia = AsrTranscriptionService.jobIdFor(
        <String>[a.path],
        AsrLanguage.japanese,
      );
      final String ib = AsrTranscriptionService.jobIdFor(
        <String>[b.path],
        AsrLanguage.japanese,
      );
      expect(ia, isNotEmpty);
      expect(ia, ib);
      expect(ia, matches(RegExp(r'^[0-9a-f]{40}$')), reason: 'SHA-1 十六进制');
    });

    test('同名不同字节数 → 不同 id', () {
      final File a = write('a', 'x.m4b', 100);
      final File b = write('b', 'x.m4b', 101);
      expect(
        AsrTranscriptionService.jobIdFor(
            <String>[a.path], AsrLanguage.japanese),
        isNot(
          AsrTranscriptionService.jobIdFor(
            <String>[b.path],
            AsrLanguage.japanese,
          ),
        ),
      );
    });

    test('同一组文件换语言 → 不同 id（互不覆盖进度）', () {
      final File a = write('a', 'x.m4b', 100);
      expect(
        AsrTranscriptionService.jobIdFor(
            <String>[a.path], AsrLanguage.japanese),
        isNot(
          AsrTranscriptionService.jobIdFor(
            <String>[a.path],
            AsrLanguage.english,
          ),
        ),
      );
    });

    test('多文件顺序参与 id；不存在的文件按 0 字节计', () {
      final File a = write('a', 'x.m4b', 10);
      final File b = write('a', 'y.m4b', 10);
      final String ab = AsrTranscriptionService.jobIdFor(
        <String>[a.path, b.path],
        AsrLanguage.japanese,
      );
      final String ba = AsrTranscriptionService.jobIdFor(
        <String>[b.path, a.path],
        AsrLanguage.japanese,
      );
      expect(ab, isNot(ba));
      final String missing = AsrTranscriptionService.jobIdFor(
        <String>[p.join(tmp.path, 'nope', 'x.m4b')],
        AsrLanguage.japanese,
      );
      final File zero = write('z', 'x.m4b', 0);
      expect(
        AsrTranscriptionService.jobIdFor(
          <String>[zero.path],
          AsrLanguage.japanese,
        ),
        missing,
      );
    });

    test('素材进哈希：视频与有声书不共用缓存；有声书与老 id 相同（进行中任务不失联）', () {
      final File a = write('a', 'x.mkv', 100);
      final String legacy = AsrTranscriptionService.jobIdFor(
        <String>[a.path],
        AsrLanguage.japanese,
      );
      final String clean = AsrTranscriptionService.jobIdFor(
        <String>[a.path],
        AsrLanguage.japanese,
        profile: AsrAudioProfile.cleanSpeech,
      );
      final String mixed = AsrTranscriptionService.jobIdFor(
        <String>[a.path],
        AsrLanguage.japanese,
        profile: AsrAudioProfile.mixedAudio,
      );
      expect(clean, legacy);
      expect(mixed, isNot(clean));
      // 没有专用包的语言，换素材也必须换 id（同一个包、切段方式不同）。
      expect(
        AsrTranscriptionService.jobIdFor(<String>[a.path], AsrLanguage.english,
            profile: AsrAudioProfile.mixedAudio),
        isNot(AsrTranscriptionService.jobIdFor(
            <String>[a.path], AsrLanguage.english,
            profile: AsrAudioProfile.cleanSpeech)),
      );
    });
  });

  group('isAsrGeneratedSubtitlePath：同目录有 state.json 才算转录产物', () {
    test('transcript.srt + 旁边 state.json → true', () {
      final Directory job = Directory(p.join(tmp.path, 'job'))..createSync();
      final File srt = File(p.join(job.path, AsrJobFiles.srt))
        ..writeAsStringSync('');
      File(p.join(job.path, AsrJobFiles.state)).writeAsStringSync('{}');
      expect(
          AsrTranscriptionService.isAsrGeneratedSubtitlePath(srt.path), isTrue);
    });

    test('transcript.srt 没有 state.json → false', () {
      final Directory job = Directory(p.join(tmp.path, 'job'))..createSync();
      final File srt = File(p.join(job.path, AsrJobFiles.srt))
        ..writeAsStringSync('');
      expect(
        AsrTranscriptionService.isAsrGeneratedSubtitlePath(srt.path),
        isFalse,
      );
    });

    test('别的文件名即使旁边有 state.json → false', () {
      final Directory job = Directory(p.join(tmp.path, 'job'))..createSync();
      final File srt = File(p.join(job.path, 'user.srt'))
        ..writeAsStringSync('');
      File(p.join(job.path, AsrJobFiles.state)).writeAsStringSync('{}');
      expect(
        AsrTranscriptionService.isAsrGeneratedSubtitlePath(srt.path),
        isFalse,
      );
    });
  });

  group('existingState / finishedSrtPath 与任务加载同一个作废判据', () {
    Future<Directory> writeJob(
      AsrTranscriptionService svc,
      List<String> paths, {
      required String extra,
    }) async {
      final Directory dir =
          await svc.jobDirFor(paths, AsrLanguage.values.first);
      dir.createSync(recursive: true);
      File(p.join(dir.path, AsrJobFiles.srt)).writeAsStringSync('');
      File(p.join(dir.path, AsrJobFiles.state)).writeAsStringSync(
        '{"version":${AsrJobState.currentVersion},'
        '"audioPaths":["${paths.single}"],'
        '"modelId":"${asrModelPackFor(AsrLanguage.values.first).id}",'
        '"fileDurationsMs":[22257761],"resumeSamples":[-1],"finished":true'
        '$extra}',
      );
      return dir;
    }

    test('记了短于时长的解码终点 → 不报已完成（重转也不会复用它）', () async {
      final AsrTranscriptionService svc = service(_ProbeFactory());
      const List<String> paths = <String>['book.m4b'];
      await writeJob(svc, paths, extra: ',"decodedEndMs":[274830]');
      expect(await svc.existingState(paths, AsrLanguage.values.first), isNull);
      expect(
        await svc.finishedSrtPath(paths, AsrLanguage.values.first),
        isNull,
      );
    });

    test('旧任务没记解码终点 → 照常报已完成', () async {
      final AsrTranscriptionService svc = service(_ProbeFactory());
      const List<String> paths = <String>['book.m4b'];
      final Directory dir = await writeJob(svc, paths, extra: '');
      expect(
        (await svc.existingState(paths, AsrLanguage.values.first))?.finished,
        isTrue,
      );
      expect(
        await svc.finishedSrtPath(paths, AsrLanguage.values.first),
        p.join(dir.path, AsrJobFiles.srt),
      );
    });
  });
}
