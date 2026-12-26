import 'dart:io';
import 'dart:typed_data';

import 'package:test/test.dart';
import 'package:fushi_asr_core/src/asr/asr_transcribe_job.dart';
import 'package:fushi_asr_core/src/asr/asr_types.dart';

/// 测试用模型包 id（任务状态只把它当不透明字符串比较）。
const String _kModelId = 'test-pack';

/// 合成 PCM 源：每个文件 [durationsMs] 毫秒的静音，按 chunkSeconds 切块。
class _FakePcm implements AsrPcmSource {
  _FakePcm(
    this.durationsMs, {
    this.probeFails = const <int>{},
    this.decodedMs = const <String, int>{},
    this.durationAfterDecodeMs = const <String, int>{},
  });

  final Map<String, int> durationsMs;
  final Set<int> probeFails;

  /// 按路径覆盖「实际能解出多少毫秒」：模拟文件后半段损坏/未下载完，流却正常收尾。
  final Map<String, int> decodedMs;

  /// 按路径：解码跑完之后 [probeDurationMs] 改报的值。模拟
  /// `FfmpegAsrPcmSource` 在「时长只是码率估算」的文件解到真 EOF 后改报实际长度。
  final Map<String, int> durationAfterDecodeMs;
  final Set<String> _decoded = <String>{};
  final List<({String path, int start})> decodeCalls =
      <({String path, int start})>[];

  @override
  Future<int?> probeDurationMs(String audioPath) async {
    if (_decoded.contains(audioPath) &&
        durationAfterDecodeMs.containsKey(audioPath)) {
      return durationAfterDecodeMs[audioPath];
    }
    final int idx = durationsMs.keys.toList().indexOf(audioPath);
    if (probeFails.contains(idx)) return null;
    return durationsMs[audioPath];
  }

  @override
  Stream<AsrPcmChunk> decode(
    String audioPath, {
    int startSample = 0,
    int chunkSeconds = 600,
  }) async* {
    decodeCalls.add((path: audioPath, start: startSample));
    final int total = (decodedMs[audioPath] ?? durationsMs[audioPath]!) *
        kAsrSampleRate ~/
        1000;
    int pos = startSample;
    while (pos < total) {
      final int n = (chunkSeconds * kAsrSampleRate).clamp(0, total - pos);
      yield AsrPcmChunk(startSample: pos, samples: Float32List(n));
      pos += n;
    }
    _decoded.add(audioPath);
  }
}

/// 假切段器：每块产出固定数量的 1 秒语音段；可模拟块边界处的进行中语音。
class _FakeSegmenter implements AsrSegmenter {
  _FakeSegmenter({this.segmentsPerChunk = 3, this.inProgressOffsetSamples});

  final int segmentsPerChunk;

  /// 非 null 时：feed 后报告「块末尾往前这么多样本处有进行中语音」。
  final int? inProgressOffsetSamples;
  int? _inProgress;
  int resets = 0;

  @override
  Future<List<AsrSpeechSegment>> feed(AsrPcmChunk chunk) async {
    final List<AsrSpeechSegment> out = <AsrSpeechSegment>[];
    final int step = chunk.samples.length ~/ (segmentsPerChunk + 1);
    for (int i = 0; i < segmentsPerChunk; i++) {
      out.add(
        AsrSpeechSegment(
          startSample: chunk.startSample + i * step,
          samples: Float32List(kAsrSampleRate),
        ),
      );
    }
    _inProgress = inProgressOffsetSamples == null
        ? null
        : chunk.endSample - inProgressOffsetSamples!;
    return out;
  }

  @override
  Future<List<AsrSpeechSegment>> flush() async {
    _inProgress = null;
    return <AsrSpeechSegment>[];
  }

  @override
  void reset() {
    resets++;
    _inProgress = null;
  }

  @override
  int? get inProgressSpeechStartSample => _inProgress;
}

class _FakeDecoder implements AsrBatchDecoder {
  final List<int> batchSizes = <int>[];

  @override
  Future<List<AsrDecodedSegment>> decodeBatch(
    List<AsrSpeechSegment> segments,
  ) async {
    batchSizes.add(segments.length);
    return segments
        .map(
          (AsrSpeechSegment s) => AsrDecodedSegment(
            tokens: const <String>['あ', '。'],
            tokenOffsetsMs: const <int>[100, 500],
          ),
        )
        .toList();
  }
}

/// 模拟 NeMo GPU：不分桶，按最长段限制每批音频预算。
class _BudgetDecoder extends _FakeDecoder implements AsrBatchShaper {
  @override
  int? bucketKeyFor(int longestSamples) => null;

  @override
  int batchCapFor(int longestSamples) => 6 * kAsrSampleRate ~/ longestSamples;
}

class _ShortFirstSegmenter extends _FakeSegmenter {
  @override
  Future<List<AsrSpeechSegment>> feed(AsrPcmChunk chunk) async => [
        AsrSpeechSegment(
          startSample: chunk.startSample,
          samples: Float32List(kAsrSampleRate),
        ),
        AsrSpeechSegment(
          startSample: chunk.startSample + kAsrSampleRate,
          samples: Float32List(3 * kAsrSampleRate),
        ),
      ];
}

void main() {
  late Directory tmp;
  setUp(() async {
    tmp = await Directory.systemTemp.createTemp('asr_job_test_');
  });
  tearDown(() async {
    if (tmp.existsSync()) await tmp.delete(recursive: true);
  });

  test('短段在前时按最长段判满，在块末检查点之前发出满批进度', () async {
    final _BudgetDecoder decoder = _BudgetDecoder();
    final AsrTranscribeJob job = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: const ['a.mp3'],
      modelId: _kModelId,
      pcm: _FakePcm({'a.mp3': 5000}),
      segmenter: _ShortFirstSegmenter(),
      decoder: decoder,
      chunkSeconds: 5,
      progressInterval: Duration.zero,
    );
    // [1 s, 3 s] 按 3 s 补齐后正好满 2 行。只看最终批大小无法区分
    // 首次判满与块末兜底，检查第一条进度发出时检查点是否已推进。
    int? firstResume;
    await for (final event in job.run()) {
      if (event is AsrTranscribeProgressEvent && firstResume == null) {
        expect(event.progress.segmentsDone, 2);
        final state = await AsrTranscribeJob.loadState(
          tmp,
          job.audioPaths,
          modelId: _kModelId,
        );
        firstResume = state.resumeSamples.single;
      }
    }
    expect(decoder.batchSizes, [2]);
    expect(firstResume, 0);
  });

  test('两文件全程跑完：进度单调、检查点落盘、SRT 生成、时间按文件偏移', () async {
    final _FakePcm pcm = _FakePcm(<String, int>{
      'a.mp3': 20000,
      'b.mp3': 10000,
    });
    final _FakeDecoder decoder = _FakeDecoder();
    final AsrTranscribeJob job = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: <String>['a.mp3', 'b.mp3'],
      modelId: _kModelId,
      pcm: pcm,
      segmenter: _FakeSegmenter(),
      decoder: decoder,
      batchSize: 2,
      chunkSeconds: 5,
      progressInterval: Duration.zero,
    );
    final List<AsrTranscribeEvent> events = await job.run().toList();
    expect(events.last, isA<AsrTranscribeFinishedEvent>());
    final AsrTranscribeResult r =
        (events.last as AsrTranscribeFinishedEvent).result;
    // a: 4 块 × 3 段 = 12；b: 2 块 × 3 段 = 6。
    expect(r.segmentCount, 18);
    expect(r.cueCount, 18);
    expect(r.totalMs, 30000);
    expect(File(r.srtPath).existsSync(), isTrue);
    final String srt = File(r.srtPath).readAsStringSync();
    // 第二个文件的第一条 cue 落在 20 s 偏移之后。
    expect(srt, contains('00:00:20,000 --> '));
    // 进度单调不减。
    int last = -1;
    for (final AsrTranscribeEvent e in events) {
      if (e is AsrTranscribeProgressEvent) {
        expect(e.progress.processedMs, greaterThanOrEqualTo(last));
        last = e.progress.processedMs;
      }
    }
    // 批次大小 ≤ maxBatchSegments（batchSize 是 20 s 段的参考值，短段按音频预算
    // 可以多装，上限 4 倍）。
    expect(
        decoder.batchSizes.every((int n) => n <= job.maxBatchSegments), isTrue);
    expect(decoder.batchSizes.every((int n) => n >= 1), isTrue);
    final AsrJobState state = await AsrTranscribeJob.loadState(
      tmp,
      <String>['a.mp3', 'b.mp3'],
      modelId: _kModelId,
    );
    expect(state.finished, isTrue);
    expect(state.isFileDone(0), isTrue);
    expect(state.isFileDone(1), isTrue);
  });

  test('cancel skips pending half-batches but preserves a safe checkpoint',
      () async {
    final decoder = _FakeDecoder();
    final job = AsrTranscribeJob(
        jobDir: tmp,
        audioPaths: ['a.mp3'],
        modelId: _kModelId,
        pcm: _FakePcm({'a.mp3': 15000}),
        segmenter: _FakeSegmenter(),
        decoder: decoder,
        batchSize: 8,
        chunkSeconds: 5,
        progressInterval: Duration.zero);
    final events = <AsrTranscribeEvent>[];
    await for (final event in job.run()) {
      events.add(event);
      if (event is AsrTranscribeProgressEvent) {
        job.requestPause(discardPending: true);
      }
    }
    expect(events.last, isA<AsrTranscribePausedEvent>());
    expect(decoder.batchSizes, isEmpty);
    final state =
        await AsrTranscribeJob.loadState(tmp, ['a.mp3'], modelId: _kModelId);
    expect(state.finished, false);
    expect(state.resumeSamples.single, 0);
  });

  test('暂停后从检查点续跑：不重复段落，恢复点取进行中语音起点', () async {
    final List<String> paths = <String>['a.mp3'];
    final _FakePcm pcm = _FakePcm(<String, int>{'a.mp3': 15000});
    // 每块末尾前 1 秒有进行中语音。
    final _FakeSegmenter seg = _FakeSegmenter(
      inProgressOffsetSamples: kAsrSampleRate,
    );
    final AsrTranscribeJob first = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: paths,
      modelId: _kModelId,
      pcm: pcm,
      segmenter: seg,
      decoder: _FakeDecoder(),
      batchSize: 8,
      chunkSeconds: 5,
      progressInterval: Duration.zero,
    );
    // 第一块处理完即请求暂停。
    final List<AsrTranscribeEvent> firstEvents = <AsrTranscribeEvent>[];
    await for (final AsrTranscribeEvent e in first.run()) {
      firstEvents.add(e);
      if (e is AsrTranscribeProgressEvent) first.requestPause();
    }
    expect(firstEvents.last, isA<AsrTranscribePausedEvent>());
    final AsrJobState paused =
        await AsrTranscribeJob.loadState(tmp, paths, modelId: _kModelId);
    // 第一块 5 s = 80000 样本，进行中语音起点 = 80000 - 16000。
    expect(paused.resumeSamples.single, 5 * kAsrSampleRate - kAsrSampleRate);
    final int segmentsAfterPause = (await AsrTranscribeJob.loadSegments(
      tmp,
    ))
        .length;
    expect(segmentsAfterPause, 3);

    // 续跑：从恢复点开始解码。
    final _FakePcm pcm2 = _FakePcm(<String, int>{'a.mp3': 15000});
    final AsrTranscribeJob second = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: paths,
      modelId: _kModelId,
      pcm: pcm2,
      segmenter: _FakeSegmenter(),
      decoder: _FakeDecoder(),
      batchSize: 8,
      chunkSeconds: 5,
      progressInterval: Duration.zero,
    );
    final List<AsrTranscribeEvent> secondEvents = await second.run().toList();
    expect(secondEvents.last, isA<AsrTranscribeFinishedEvent>());
    expect(pcm2.decodeCalls.single.start, 5 * kAsrSampleRate - kAsrSampleRate);
    // 第一块 3 段保留 + 续跑覆盖剩余 11 s（3 块）× 3 段。
    final List<AsrTranscribedSegment> all = await AsrTranscribeJob.loadSegments(
      tmp,
    );
    expect(all.length, 3 + 9);
    // 无重复起点。
    expect(
      all.map((AsrTranscribedSegment s) => s.startMs).toSet().length,
      all.length,
    );
  });

  test('路径列表变化视为新任务，旧产物清空', () async {
    // 旧产物里放一条**合法**段落：若不清空会被当成本任务的段落带进结果。
    File(
      '${tmp.path}/${AsrJobFiles.segments}',
    ).writeAsStringSync('{"f":0,"s":0,"e":900,"t":["旧"],"m":[100]}\n');
    File('${tmp.path}/${AsrJobFiles.state}').writeAsStringSync(
      '{"version":1,"audioPaths":["x.mp3"],"resumeSamples":[-1],"finished":true}',
    );
    final AsrTranscribeJob job = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: <String>['a.mp3'],
      modelId: _kModelId,
      pcm: _FakePcm(<String, int>{'a.mp3': 3000}),
      segmenter: _FakeSegmenter(segmentsPerChunk: 1),
      decoder: _FakeDecoder(),
      chunkSeconds: 5,
      progressInterval: Duration.zero,
    );
    final List<AsrTranscribeEvent> events = await job.run().toList();
    final AsrTranscribeResult r =
        (events.last as AsrTranscribeFinishedEvent).result;
    expect(r.segmentCount, 1);
  });

  test('state.json 版本不是当前版本（v1 旧链路产物）视为新任务，旧产物不复用', () async {
    // BUG-2164：v1 时期带章节的 m4b 转出来整章噪声「あ」，但任务已 finished，UI 会
    // 直接复用。升版后同路径的旧目录必须重跑。
    File(
      '${tmp.path}/${AsrJobFiles.segments}',
    ).writeAsStringSync('{"f":0,"s":0,"e":900,"t":["あ"],"m":[100]}\n');
    File('${tmp.path}/${AsrJobFiles.state}').writeAsStringSync(
      '{"version":1,"audioPaths":["a.mp3"],"fileDurationsMs":[3000],'
      '"resumeSamples":[-1],"finished":true}',
    );
    final ({AsrJobState state, bool fresh}) loaded =
        await AsrTranscribeJob.loadStateDetailed(tmp, <String>['a.mp3'],
            modelId: _kModelId);
    expect(loaded.fresh, isTrue);
    final AsrTranscribeJob job = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: <String>['a.mp3'],
      modelId: _kModelId,
      pcm: _FakePcm(<String, int>{'a.mp3': 3000}),
      segmenter: _FakeSegmenter(segmentsPerChunk: 1),
      decoder: _FakeDecoder(),
      chunkSeconds: 5,
      progressInterval: Duration.zero,
    );
    final List<AsrTranscribeEvent> events = await job.run().toList();
    final AsrTranscribeResult r =
        (events.last as AsrTranscribeFinishedEvent).result;
    expect(r.segmentCount, 1);
    expect(
      File('${tmp.path}/${AsrJobFiles.segments}').readAsStringSync(),
      isNot(contains('"旧噪"')),
    );
    // 重跑后写回的是当前版本。
    expect(
      File('${tmp.path}/${AsrJobFiles.state}').readAsStringSync(),
      contains('"version":${AsrJobState.currentVersion}'),
    );
  });

  test('时长探测失败：用实际解码样本数补时长，SRT 偏移仍正确', () async {
    final _FakePcm pcm = _FakePcm(
      <String, int>{'a.mp3': 6000, 'b.mp3': 4000},
      probeFails: <int>{0},
    );
    final AsrTranscribeJob job = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: <String>['a.mp3', 'b.mp3'],
      modelId: _kModelId,
      pcm: pcm,
      segmenter: _FakeSegmenter(segmentsPerChunk: 1),
      decoder: _FakeDecoder(),
      chunkSeconds: 10,
      progressInterval: Duration.zero,
    );
    final List<AsrTranscribeEvent> events = await job.run().toList();
    final AsrTranscribeResult r =
        (events.last as AsrTranscribeFinishedEvent).result;
    expect(r.fileDurationsMs, <int>[6000, 4000]);
    expect(r.totalMs, 10000);
  });

  test('解码流正常收尾但远短于探测时长：整本失败，不标 finished', () async {
    final AsrTranscribeJob job = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: <String>['a.m4b'],
      modelId: _kModelId,
      pcm: _FakePcm(
        <String, int>{'a.m4b': 60000},
        decodedMs: <String, int>{'a.m4b': 20000},
      ),
      segmenter: _FakeSegmenter(segmentsPerChunk: 1),
      decoder: _FakeDecoder(),
      chunkSeconds: 10,
      progressInterval: Duration.zero,
    );
    await expectLater(
      job.run().toList(),
      throwsA(isA<AsrPcmDecodeException>().having(
        (AsrPcmDecodeException e) => e.message,
        'message',
        allOf(
          contains('decoding ended at 20000ms but the file is 60000ms long'),
          contains(kAsrIncompleteAudioMarker),
        ),
      )),
    );
    final AsrJobState state = await AsrTranscribeJob.loadState(
      tmp,
      <String>['a.m4b'],
      modelId: _kModelId,
    );
    expect(state.finished, isFalse);
    expect(File('${tmp.path}/${AsrJobFiles.srt}').existsSync(), isFalse);
  });

  test('解码终点离探测时长在容差内：照常完成', () async {
    final AsrTranscribeJob job = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: <String>['a.m4b'],
      modelId: _kModelId,
      pcm: _FakePcm(
        <String, int>{'a.m4b': 12000},
        decodedMs: <String, int>{
          'a.m4b': 12000 - kAsrFileTruncationToleranceMs
        },
      ),
      segmenter: _FakeSegmenter(segmentsPerChunk: 1),
      decoder: _FakeDecoder(),
      chunkSeconds: 10,
      progressInterval: Duration.zero,
    );
    final List<AsrTranscribeEvent> events = await job.run().toList();
    expect(events.last, isA<AsrTranscribeFinishedEvent>());
  });

  test('isAsrIncompleteAudioFailure 认过了 isolate 边界的文本', () {
    const AsrPcmDecodeException e = AsrPcmDecodeException(
      'a.m4b',
      'decoding ended early; the $kAsrIncompleteAudioMarker',
    );
    expect(isAsrIncompleteAudioFailure(e), isTrue);
    // 后台 isolate 只把 '$error' 转回来，主侧包成 StateError。
    expect(isAsrIncompleteAudioFailure(StateError('$e')), isTrue);
    expect(
      isAsrIncompleteAudioFailure(
        const AsrPcmDecodeException('a.m4b', 'ffmpeg exit 1'),
      ),
      isFalse,
    );
  });

  test('checkAsrFileTruncation：时长未知放行，短出容差才抛', () {
    checkAsrFileTruncation(audioPath: 'a', probedMs: null, decodedEndMs: 0);
    checkAsrFileTruncation(audioPath: 'a', probedMs: 10000, decodedEndMs: 7000);
    expect(
      () => checkAsrFileTruncation(
        audioPath: 'a',
        probedMs: 10000,
        decodedEndMs: 6999,
      ),
      throwsA(isA<AsrPcmDecodeException>()),
    );
  });

  test('时长是码率估算（VBR 无 Xing 头）：PCM 源改报实际长度，照常完成并写回', () async {
    // 探测报 431 s，实际只有 220 s：完好的文件，不能因为估算值整本失败。
    final _FakePcm pcm = _FakePcm(
      <String, int>{'a.mp3': 431330},
      decodedMs: <String, int>{'a.mp3': 220000},
      durationAfterDecodeMs: <String, int>{'a.mp3': 220000},
    );
    final AsrTranscribeJob job = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: <String>['a.mp3'],
      modelId: _kModelId,
      pcm: pcm,
      segmenter: _FakeSegmenter(segmentsPerChunk: 1),
      decoder: _FakeDecoder(),
      chunkSeconds: 600,
      progressInterval: Duration.zero,
    );
    final List<AsrTranscribeEvent> events = await job.run().toList();
    expect(events.last, isA<AsrTranscribeFinishedEvent>());
    final AsrJobState state = await AsrTranscribeJob.loadState(
      tmp,
      <String>['a.mp3'],
      modelId: _kModelId,
    );
    expect(state.finished, isTrue);
    expect(state.fileDurationsMs, <int?>[220000]);
    expect(state.decodedEndMs, <int?>[220000]);
  });

  test('完成时把每个文件的解码终点写进 state', () async {
    final AsrTranscribeJob job = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: <String>['a.mp3', 'b.mp3'],
      modelId: _kModelId,
      pcm: _FakePcm(
        <String, int>{'a.mp3': 12000, 'b.mp3': 9000},
        decodedMs: <String, int>{'b.mp3': 8000},
      ),
      segmenter: _FakeSegmenter(segmentsPerChunk: 1),
      decoder: _FakeDecoder(),
      chunkSeconds: 5,
      progressInterval: Duration.zero,
    );
    await job.run().toList();
    final AsrJobState state = await AsrTranscribeJob.loadState(
      tmp,
      <String>['a.mp3', 'b.mp3'],
      modelId: _kModelId,
    );
    expect(state.decodedEndMs, <int?>[12000, 8000]);
  });

  group('isAsrFinishedJobTruncated（按落盘的解码终点判，与收尾对账同一判据）', () {
    AsrJobState finished(List<int?> durations, List<int?> decodedEnds) =>
        AsrJobState(
          audioPaths: List<String>.generate(durations.length, (int i) => '$i'),
          modelId: _kModelId,
          fileDurationsMs: durations,
          resumeSamples: List<int>.filled(durations.length, -1),
          finished: true,
          decodedEndMs: decodedEnds,
        );

    test('解码终点比时长短出容差 → 残卷；容差内 → 不是', () {
      expect(
        isAsrFinishedJobTruncated(finished(<int?>[22257761], <int?>[274830])),
        isTrue,
      );
      expect(
        isAsrFinishedJobTruncated(finished(
          <int?>[60000],
          <int?>[60000 - kAsrFileTruncationToleranceMs],
        )),
        isFalse,
      );
    });

    test('没记解码终点（旧任务）/ 时长未知 → 不作废', () {
      expect(
        isAsrFinishedJobTruncated(finished(<int?>[22257761], <int?>[null])),
        isFalse,
      );
      expect(
        isAsrFinishedJobTruncated(finished(<int?>[22257761], const <int?>[])),
        isFalse,
      );
      expect(
        isAsrFinishedJobTruncated(finished(<int?>[null], <int?>[1000])),
        isFalse,
      );
    });

    test('多文件任一残卷即算', () {
      expect(
        isAsrFinishedJobTruncated(
          finished(<int?>[600000, 600000], <int?>[600000, 60000]),
        ),
        isTrue,
      );
    });

    test('判据与 checkAsrFileTruncation 同口径', () {
      for (final (int dur, int end) in <(int, int)>[
        (10000, 7000),
        (10000, 6999),
        (300000, 1000),
      ]) {
        bool threw = false;
        try {
          checkAsrFileTruncation(
            audioPath: 'a',
            probedMs: dur,
            decodedEndMs: end,
          );
        } on AsrPcmDecodeException {
          threw = true;
        }
        expect(
          isAsrFinishedJobTruncated(finished(<int?>[dur], <int?>[end])),
          threw,
          reason: '($dur, $end)',
        );
      }
    });

    test('旧 state（没有 decodedEndMs）即使语音只到开头几分钟也照常复用', () async {
      File('${tmp.path}/${AsrJobFiles.segments}').writeAsStringSync(
        '{"f":0,"s":259820,"e":274830,"t":["あ"],"m":[259900]}\n',
      );
      File('${tmp.path}/${AsrJobFiles.state}').writeAsStringSync(
        '{"version":${AsrJobState.currentVersion},"audioPaths":["a.m4b"],'
        '"modelId":"$_kModelId","fileDurationsMs":[22257761],'
        '"resumeSamples":[-1],"finished":true}',
      );
      final ({AsrJobState state, bool fresh}) loaded =
          await AsrTranscribeJob.loadStateDetailed(
        tmp,
        <String>['a.m4b'],
        modelId: _kModelId,
      );
      expect(loaded.fresh, isFalse);
      expect(loaded.state.finished, isTrue);
    });

    test('记了解码终点且短于时长的已完成任务：不复用', () async {
      File('${tmp.path}/${AsrJobFiles.state}').writeAsStringSync(
        '{"version":${AsrJobState.currentVersion},"audioPaths":["a.m4b"],'
        '"modelId":"$_kModelId","fileDurationsMs":[22257761],'
        '"resumeSamples":[-1],"finished":true,"decodedEndMs":[274830]}',
      );
      final ({AsrJobState state, bool fresh}) loaded =
          await AsrTranscribeJob.loadStateDetailed(
        tmp,
        <String>['a.m4b'],
        modelId: _kModelId,
      );
      expect(loaded.fresh, isTrue);
      expect(loaded.state.finished, isFalse);
    });

    test('片尾长音乐的完好任务：真跑完后再加载照常复用（不从头重转）', () async {
      // 300 s 的文件，唯一一段语音在开头 1 s：按「最后语音离末尾」去猜会判成残卷。
      final AsrTranscribeJob job = AsrTranscribeJob(
        jobDir: tmp,
        audioPaths: <String>['a.mp3'],
        modelId: _kModelId,
        pcm: _FakePcm(<String, int>{'a.mp3': 300000}),
        segmenter: _FakeSegmenter(segmentsPerChunk: 1),
        decoder: _FakeDecoder(),
        chunkSeconds: 600,
        progressInterval: Duration.zero,
      );
      await job.run().toList();
      final ({AsrJobState state, bool fresh}) loaded =
          await AsrTranscribeJob.loadStateDetailed(
        tmp,
        <String>['a.mp3'],
        modelId: _kModelId,
      );
      expect(loaded.fresh, isFalse);
      expect(loaded.state.finished, isTrue);
    });
  });

  test('state.json 的 modelId 与传入不符视为新任务（不同词表的段落不能混续）', () async {
    File(
      '${tmp.path}/${AsrJobFiles.segments}',
    ).writeAsStringSync('{"f":0,"s":0,"e":900,"t":["旧"],"m":[100]}\n');
    File('${tmp.path}/${AsrJobFiles.state}').writeAsStringSync(
      '{"version":${AsrJobState.currentVersion},"audioPaths":["a.mp3"],'
      '"modelId":"other-pack","fileDurationsMs":[3000],'
      '"resumeSamples":[-1],"finished":true}',
    );
    final ({AsrJobState state, bool fresh}) loaded =
        await AsrTranscribeJob.loadStateDetailed(
      tmp,
      <String>['a.mp3'],
      modelId: _kModelId,
    );
    expect(loaded.fresh, isTrue);
    expect(loaded.state.modelId, _kModelId);
    expect(loaded.state.finished, isFalse);

    // 同一份文件按它自己的 modelId 读则原样复用。
    final ({AsrJobState state, bool fresh}) same =
        await AsrTranscribeJob.loadStateDetailed(
      tmp,
      <String>['a.mp3'],
      modelId: 'other-pack',
    );
    expect(same.fresh, isFalse);
    expect(same.state.finished, isTrue);

    // 真跑一遍：旧段落被清掉，state 写回传入的 modelId。
    final AsrTranscribeJob job = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: <String>['a.mp3'],
      modelId: _kModelId,
      pcm: _FakePcm(<String, int>{'a.mp3': 3000}),
      segmenter: _FakeSegmenter(segmentsPerChunk: 1),
      decoder: _FakeDecoder(),
      chunkSeconds: 5,
      progressInterval: Duration.zero,
    );
    final List<AsrTranscribeEvent> events = await job.run().toList();
    final AsrTranscribeResult r =
        (events.last as AsrTranscribeFinishedEvent).result;
    expect(r.segmentCount, 1);
    expect(
      File('${tmp.path}/${AsrJobFiles.segments}').readAsStringSync(),
      isNot(contains('"旧"')),
    );
    final AsrJobState written = await AsrTranscribeJob.loadState(
      tmp,
      <String>['a.mp3'],
      modelId: _kModelId,
    );
    expect(written.modelId, _kModelId);
    expect(written.finished, isTrue);
  });

  test('旧 version 2（无 modelId 时代）的 state.json 视为新任务', () async {
    File('${tmp.path}/${AsrJobFiles.state}').writeAsStringSync(
      '{"version":2,"audioPaths":["a.mp3"],"fileDurationsMs":[3000],'
      '"resumeSamples":[-1],"finished":true}',
    );
    final ({AsrJobState state, bool fresh}) loaded =
        await AsrTranscribeJob.loadStateDetailed(
      tmp,
      <String>['a.mp3'],
      modelId: _kModelId,
    );
    expect(loaded.fresh, isTrue);
    expect(loaded.state.finished, isFalse);
    expect(loaded.state.resumeSamples, <int>[0]);
  });

  test('toJson 带 modelId 与当前版本 3，fromJson 往返', () {
    final AsrJobState state = AsrJobState.fresh(
      const <String>['a.mp3', 'b.mp3'],
      modelId: _kModelId,
    );
    final Map<String, Object?> json = state.toJson();
    expect(json['version'], 3);
    expect(AsrJobState.currentVersion, 3);
    expect(json['modelId'], _kModelId);
    expect(json['audioPaths'], <String>['a.mp3', 'b.mp3']);
    expect(json['resumeSamples'], <int>[0, 0]);
    expect(json['fileDurationsMs'], <int?>[null, null]);
    expect(json['finished'], isFalse);

    final AsrJobState back = AsrJobState.fromJson(json);
    expect(back.modelId, _kModelId);
    expect(back.audioPaths, state.audioPaths);
    expect(back.resumeSamples, state.resumeSamples);
    expect(back.finished, isFalse);
    // copyWith 不丢 modelId。
    expect(state.copyWith(finished: true).modelId, _kModelId);
  });

  test('run 只能调用一次', () async {
    final AsrTranscribeJob job = AsrTranscribeJob(
      jobDir: tmp,
      audioPaths: <String>['a.mp3'],
      modelId: _kModelId,
      pcm: _FakePcm(<String, int>{'a.mp3': 1000}),
      segmenter: _FakeSegmenter(segmentsPerChunk: 1),
      decoder: _FakeDecoder(),
      progressInterval: Duration.zero,
    );
    await job.run().toList();
    expect(() => job.run().toList(), throwsStateError);
  });

  group('pickBatchSize（按音频预算成批）', () {
    AsrSpeechSegment seg(int seconds) => AsrSpeechSegment(
          startSample: 0,
          samples: Float32List(seconds * kAsrSampleRate),
        );
    const int budget = 32 * 20 * kAsrSampleRate;

    test('全是 20 s 长段：恰好 batchSize 段', () {
      final List<AsrSpeechSegment> sorted = List<AsrSpeechSegment>.filled(
        40,
        seg(20),
      );
      expect(
        AsrTranscribeJob.pickBatchSize(
          sorted,
          budgetSamples: budget,
          maxSegments: 128,
        ),
        32,
      );
    });

    test('短段可以装更多，但不超过 maxSegments', () {
      final List<AsrSpeechSegment> sorted = List<AsrSpeechSegment>.filled(
        300,
        seg(2),
      );
      expect(
        AsrTranscribeJob.pickBatchSize(
          sorted,
          budgetSamples: budget,
          maxSegments: 128,
        ),
        128,
      );
    });

    test('短于批内最长段 0.8 倍的段留给下一批（padding 最坏 1.25×）', () {
      final List<AsrSpeechSegment> sorted = <AsrSpeechSegment>[
        seg(20),
        seg(18),
        seg(16),
        seg(15),
        seg(3),
      ];
      expect(
        AsrTranscribeJob.pickBatchSize(
          sorted,
          budgetSamples: budget,
          maxSegments: 128,
        ),
        3,
        reason: '16 = 20 × 0.8 刚好够，15 不够',
      );
    });

    test('单段超预算也至少取 1；空列表取 0', () {
      expect(
        AsrTranscribeJob.pickBatchSize(
          <AsrSpeechSegment>[seg(30)],
          budgetSamples: 10 * kAsrSampleRate,
          maxSegments: 4,
        ),
        1,
      );
      expect(
        AsrTranscribeJob.pickBatchSize(
          const <AsrSpeechSegment>[],
          budgetSamples: budget,
          maxSegments: 4,
        ),
        0,
      );
    });
  });
}
