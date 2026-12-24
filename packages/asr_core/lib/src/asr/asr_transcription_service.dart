/// 有声书设备端转录的装配层：模型存储 / 引擎加载 / PCM 源 / 任务目录 三者拼成
/// 一次可运行的 [AsrRunningTranscription]，UI 只与本层对话。
///
/// 任务目录按「音频文件名 + 字节数 + 模型包 id」的 SHA-1 命名
/// （`<appSupport>/asr_jobs/<hash>`），与绝对路径无关：用户把有声书目录挪个位置
/// 再选同一组文件，进度照样接上；同一组音频换语言转录是另一个任务，互不覆盖。
library;

import 'dart:convert';
import 'dart:developer' as developer;
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:meta/meta.dart';
import 'package:path/path.dart' as p;

import 'package:fushi_asr_core/src/asr/asr_cue_builder.dart'
    show AsrCueTokenTiming, parseAsrCueTokenTimings;
import 'package:fushi_asr_core/src/asr/asr_encoder_buckets.dart';
import 'package:fushi_asr_core/src/asr/asr_engine.dart';
import 'package:fushi_asr_core/src/asr/asr_fixed_segmenter.dart';
import 'package:fushi_asr_core/src/asr/asr_model_manifest.dart';
import 'package:fushi_asr_core/src/asr/asr_model_store.dart';
import 'package:fushi_asr_core/src/asr/asr_pcm_source.dart';
import 'package:fushi_asr_core/src/asr/asr_sliding_window.dart';
import 'package:fushi_asr_core/src/asr/asr_transcribe_isolate.dart';
import 'package:fushi_asr_core/src/asr/asr_transcribe_job.dart';
import 'package:fushi_asr_core/src/asr/asr_transducer_decoder.dart';
import 'package:fushi_asr_core/src/asr/asr_types.dart';
import 'package:fushi_asr_core/src/asr/asr_vad.dart';
import 'package:fushi_asr_core/src/onnx/model_file_downloader.dart';
import 'package:fushi_asr_core/src/onnx/onnx_inference.dart';
import 'package:fushi_asr_core/src/util/asr_paths.dart';

/// 按素材与模型架构选切段器——服务的进程内路径与后台 isolate 共用这一处。
///
/// - 干净朗读：语音与静默双模态可分，纯 Dart 能量门限够用且免掉每窗口一次
///   ONNX 前向（有声书上实测占整条流水线七成）。
/// - 混音素材：能量门限的前提不成立；CTC（[AsrModelArchitecture.nemoCtc]）走
///   滑窗、根本不切 VAD（silero 在 BGM 下大面积漏对白，见
///   `asr_sliding_window.dart`），其余架构用神经网络 VAD。
/// - 给了 [segments]（「按给定分段识别」）：不按素材选，一律用
///   [AsrFixedSegmenter]，段界就是输入。
AsrSegmenter buildAsrSegmenter({
  required AsrAudioProfile profile,
  required AsrEngineSessions sessions,
  List<AsrSegmentSpan>? segments,
}) =>
    segments != null
        ? AsrFixedSegmenter(segments)
        : switch (profile) {
            AsrAudioProfile.cleanSpeech => AsrVadSegmenter(
                scorer: EnergyVadScorer(),
                maxSegmentMs: sessions.maxSegmentMs,
              ),
            // 歌曲按混音切段（[AsrAudioProfile.packProfile]）；切段器吃的已是分离后
            // 的人声（[AsrVocalSeparatingPcmSource]）。
            AsrAudioProfile.mixedAudio ||
            AsrAudioProfile.song =>
              sessions.architecture == AsrModelArchitecture.nemoCtc
                  ? AsrSlidingWindowSegmenter()
                  : AsrVadSegmenter(
                      session: sessions.vad,
                      maxSegmentMs: sessions.maxSegmentMs,
                    ),
          };

/// 开跑前的计划：哪个语言包、会用哪个编码器变体、期望落到哪个 EP、模型是否就绪。
@immutable
class AsrTranscribePlan {
  const AsrTranscribePlan({
    required this.language,
    required this.variant,
    required this.expectedProvider,
    required this.modelStatus,
    this.probeError,
    this.availableProviders = const <OnnxExecutionProvider>{},
    AsrEncoderVariant? recommendedVariant,
    this.vramBudgetBytes,
    this.vramRequiredBytes,
  }) : _recommendedVariant = recommendedVariant;

  final AsrLanguage language;

  /// 这次实际要用的变体：已在盘的可用变体优先，没有时才是 [recommendedVariant]
  /// （见 [planAsrEncoderVariant]）。[modelStatus] / [expectedProvider] 都按它算。
  final AsrEncoderVariant variant;

  final AsrEncoderVariant? _recommendedVariant;

  /// 按本机此刻的 EP 与显存预算推荐的变体（[recommendAsrEncoderVariant]）。
  /// 与 [variant] 不同 = 推荐的没下、正用着另一个已下好的（例如推荐 fp32 · GPU，
  /// 盘上只有 int8，于是按 int8 · CPU 跑）；界面可据此提示「下载 fp32 可加速」。
  AsrEncoderVariant get recommendedVariant => _recommendedVariant ?? variant;

  /// 按平台策略与本机 EP 集合预期的编码器 EP（真正生效以运行期 resolution 为准）。
  final OnnxExecutionProvider expectedProvider;
  final AsrModelStatus modelStatus;

  /// EP 探测本身抛错时的原因；null = 探测正常（含 cpuOnly 不探测）。
  ///
  /// 探测失败是一条真实的降级路径：有 GPU 的机器探测抛错会被推荐成 int8 · CPU，
  /// 用户按 CPU 速度跑完整本却不知道探测失败过——所以不吞掉，交给 UI 提示
  /// （BUG-1163 同一条纪律）。
  final String? probeError;

  /// 本机运行时探测到的加速 EP（[AsrAccelerationPreference.cpuOnly] 不探测，为
  /// 空）。界面据此决定给不给「DirectML」「CUDA」两个显式选项。
  final Set<OnnxExecutionProvider> availableProviders;

  /// 探测到的本进程 GPU 可用显存预算（字节）；无显存门槛、无 GPU EP 或查不到时为 null。
  final int? vramBudgetBytes;

  /// 当前语言包的 fp32 GPU 最低显存预算门槛（字节，来自 `AsrModelPack.fp32GpuMinBudgetBytes`）；
  /// 无显存门槛的包为 null。
  final int? vramRequiredBytes;

  /// 能不能开始转录 —— 只看识别模型。
  bool get modelReady => modelStatus.ready;

  int get totalModelBytes => modelStatus.totalBytes;
  int get obtainedModelBytes => modelStatus.obtainedBytes;

  /// 开始转录还差多少字节。
  int get bytesToDownload => (totalModelBytes - obtainedModelBytes).clamp(
        0,
        totalModelBytes,
      );
}

/// 一次正在运行的转录。用完必须 [dispose] 释放 native 会话。
///
/// 两个实现：生产走 [AsrIsolateTranscription]（整条链路在后台 isolate，主 isolate
/// 不卡）；[AsrInProcessTranscription] 在当前 isolate 跑，给注入 fake 的测试与
/// 需要直接拿会话的基准用。
abstract interface class AsrRunningTranscription {
  OnnxProviderResolution get encoderResolution;

  /// 贪心 Loop 图是否建成；没建成时 [greedyUnavailableReason] 说明原因。
  bool get greedyGraphAvailable;
  String? get greedyUnavailableReason;

  /// 编码器是否跑在设备端派生的 fp16 图上（见 `AsrEngineSessions.encoderFp16`）。
  bool get encoderFp16;

  /// 任务结束后的分阶段耗时（isolate 路径在 finished / paused 之后才有）。
  AsrDecodeStats? get decodeStats;

  /// 事件流（一次性；见 [AsrTranscribeJob.run]）。
  Stream<AsrTranscribeEvent> run();

  void requestPause({bool discardPending = false});

  Future<void> dispose();
}

/// 在当前 isolate 里跑的转录（会话 + 任务）。
class AsrInProcessTranscription implements AsrRunningTranscription {
  AsrInProcessTranscription({
    required this.sessions,
    required this.job,
    AsrSegmentDecoder? decoder,
  }) : _decoder = decoder;

  final AsrEngineSessions sessions;
  final AsrTranscribeJob job;
  final AsrSegmentDecoder? _decoder;

  @override
  OnnxProviderResolution get encoderResolution => sessions.encoderResolution;

  @override
  bool get greedyGraphAvailable => sessions.greedy != null;

  @override
  String? get greedyUnavailableReason => sessions.greedyUnavailableReason;

  @override
  bool get encoderFp16 => sessions.encoderFp16;

  @override
  AsrDecodeStats? get decodeStats => _decoder?.stats;

  @override
  Stream<AsrTranscribeEvent> run() => job.run();

  @override
  void requestPause({bool discardPending = false}) =>
      job.requestPause(discardPending: discardPending);

  @override
  Future<void> dispose() => sessions.close();
}

/// 装配层。所有依赖可注入以便测试。
class AsrTranscriptionService {
  /// [backend] 是**必填**的：本包不自带 ONNX 后端。它同时服务两条路径——进程内路径
  /// 拿它 new 出工厂给 [AsrEngineLoader]，isolate 路径把它整个送进后台 isolate
  /// （所以它的函数字段只能是顶层 / 静态函数引用，见 [AsrIsolateBackend]）。
  AsrTranscriptionService({
    required AsrIsolateBackend backend,
    AsrEngineLoader? loader,
    AsrPcmSource? pcm,
    Future<AsrModelStore> Function(
      AsrLanguage language,
      AsrAudioProfile profile,
    )? openStore,
    Future<Directory> Function()? jobsRoot,
    this.batchSize,
    this.chunkSeconds = 300,
    required this.audioProfile,
    this.runInIsolate = true,
    this.usePipeline = true,
    this.useFp16Encoder = true,
    this.staticBucketsOverride,
    this.greedySessions,
    this.greedyIntraOpThreads,
  })  : _backend = backend,
        _injectedLoader = loader,
        _pcm = pcm ?? FfmpegAsrPcmSource(),
        _openStore = openStore ??
            ((AsrLanguage language, AsrAudioProfile profile) =>
                AsrModelStore.open(language, profile: profile)),
        _jobsRoot = jobsRoot ?? _defaultJobsRoot;

  final AsrIsolateBackend _backend;

  /// 注入的装载器；null 时按需从 [_backend] 现建（见 [_loader]）。
  final AsrEngineLoader? _injectedLoader;
  AsrEngineLoader? _lazyLoader;

  /// 引擎装载器，**按需建**。
  ///
  /// 不能在构造函数里急切建：那会让「new 一个服务」隐含要求 ONNX 后端此刻就可用。
  /// 实测代价是子类化这个服务来做 widget 测试时（覆写 plan/start、根本不碰引擎）
  /// 照样会去建后端——11 条 UI 用例因此炸在构造函数里，错因还指向后端而不是测试。
  /// 真正需要装载器的只有进程内路径；isolate 路径的装配整个走 [_backend]。
  AsrEngineLoader get _loader =>
      _injectedLoader ??
      (_lazyLoader ??= AsrEngineLoader(factory: _backend.buildFactory()));
  final AsrPcmSource _pcm;

  /// 按语言 **与素材** 打开模型目录：同一语言在视频与有声书上可以是两个包
  /// （`AsrModelPack.audioProfiles`），宿主注入的实现必须按素材选包。
  final Future<AsrModelStore> Function(
    AsrLanguage language,
    AsrAudioProfile profile,
  ) _openStore;
  final Future<Directory> Function() _jobsRoot;

  /// 一次 encoder 前向的段数（动态 shape 路径）；null 时按编码器实际落到的 EP 取
  /// [defaultBatchSizeFor]。GPU 静态桶路径下一批行数由桶决定，本值不生效
  /// （见 [AsrTranscribeJob.batchSize]）。
  final int? batchSize;
  final int chunkSeconds;

  /// 见 [AsrAudioProfile]：调用方对素材的断言，**没有默认值**。
  final AsrAudioProfile audioProfile;

  /// 真转录是否下放后台 isolate（生产默认 true）。false 走进程内路径，注入的
  /// [AsrEngineLoader] / [AsrPcmSource] 只在该路径生效——闭包与 fake 会话过不了
  /// isolate 边界。
  final bool runInIsolate;

  /// 见 [AsrTranscribeJob.usePipeline]（基准对照用；生产恒 true）。
  final bool usePipeline;

  /// 静态桶表覆盖（基准 / 调参用；生产为 null，按显存预算选表）。
  final List<AsrEncoderBucket>? staticBucketsOverride;

  /// 见 [AsrEngineLoader.load] 的 `useFp16Encoder`（基准对照用；生产恒 true）。
  final bool useFp16Encoder;

  /// 贪心 Loop 图会话数 / 每会话 intra-op 线程数覆盖（基准扫描用；null 取
  /// [defaultAsrGreedySessionCount] / [kAsrGreedyGraphIntraOpThreads]）。
  final int? greedySessions;
  final int? greedyIntraOpThreads;

  /// 默认批次：GPU 上 batch 越大越省逐帧 joiner 的往返（2026-09-05 真机分阶段计时
  /// 里逐帧循环是 ASR 阶段的大头，encoder 本身在 DirectML 上只占零头）；CPU 上
  /// int8 encoder 的算力随 batch 线性增长，取一半平衡内存与往返。
  static int defaultBatchSizeFor(OnnxExecutionProvider encoderProvider) =>
      encoderProvider == OnnxExecutionProvider.cpu ? 16 : 32;

  /// 本平台是否具备设备端转录能力（= 本地 ONNX Runtime 随包）。
  static bool get isSupported => isLocalOnnxRuntimeAvailable;

  static Future<Directory> _defaultJobsRoot() async {
    final Directory support = await asrSupportRootDirectory();
    return Directory(p.join(support.path, 'asr_jobs'));
  }

  Future<AsrModelStore> modelStore(AsrLanguage language) =>
      _openStore(language, audioProfile);

  /// 计算计划：探测 EP → 推荐变体 → 挑已在盘的可用变体 → 查它的模型状态。
  Future<AsrTranscribePlan> plan({
    required AsrLanguage language,
    required AsrAccelerationPreference preference,
  }) async {
    Set<OnnxExecutionProvider> available = const <OnnxExecutionProvider>{};
    String? probeError;
    if (preference != AsrAccelerationPreference.cpuOnly) {
      try {
        available = await _loader.availableAcceleratedProviders();
      } catch (error) {
        // 探测失败按 CPU 规划，但原因随计划带给 UI；运行期 loader 会再把它记进
        // resolution.fallbackReason。不允许 catch (_) 静默吞掉。
        available = const <OnnxExecutionProvider>{};
        probeError = '$error';
        developer.log(
          'ASR accelerated provider probe failed; planning for CPU only',
          name: kAsrLogName,
          error: error,
        );
      }
    }
    final AsrPlatform platform = currentAsrPlatform();
    final AsrModelPack pack = asrModelPackFor(language, profile: audioProfile);
    // 有显存门槛的包（Omnilingual 1B）才去查预算；查失败按未知处理 → int8。
    int? budgetBytes;
    if (pack.fp32GpuMinBudgetBytes != null && available.isNotEmpty) {
      try {
        budgetBytes = await _loader.deviceMemoryBudgetBytes();
      } catch (error) {
        developer.log(
          'ASR device memory budget probe failed; assuming unknown',
          name: kAsrLogName,
          error: error,
        );
      }
    }
    final AsrEncoderVariant recommended = recommendAsrEncoderVariant(
      platform: platform,
      available: available,
      preference: preference,
      fp32GpuMinBudgetBytes: pack.fp32GpuMinBudgetBytes,
      budgetBytes: budgetBytes,
    );
    final AsrModelStore store = await _openStore(language, audioProfile);
    // 「装没装」看任一可用变体，不只看推荐的那个（BUG-4128）。
    final AsrEncoderVariant variant = planAsrEncoderVariant(
      recommended: recommended,
      preference: preference,
      isReady: store.isReady,
    );
    final OnnxExecutionProvider expected = selectAsrEncoderProviders(
      platform: platform,
      available: available,
      preference: preference,
      variant: variant,
    ).first;
    return AsrTranscribePlan(
      language: language,
      variant: variant,
      recommendedVariant: recommended,
      expectedProvider: expected,
      modelStatus: await store.status(variant),
      probeError: probeError,
      availableProviders: Set<OnnxExecutionProvider>.unmodifiable(available),
      vramBudgetBytes: budgetBytes,
      vramRequiredBytes: pack.fp32GpuMinBudgetBytes,
    );
  }

  /// 下载识别模型。
  Stream<ModelDownloadEvent> downloadModel({
    required AsrLanguage language,
    required AsrEncoderVariant variant,
  }) async* {
    final AsrModelStore store = await _openStore(language, audioProfile);
    yield* store.download(variant);
  }

  /// 任务目录：文件名 + 字节数 + 模型包 id（+ 给定分段的指纹）的 SHA-1。
  ///
  /// [segments] 与 [start] 的同名参数一致：给了分段的任务是另一个任务，目录不同。
  Future<Directory> jobDirFor(
    List<String> audioPaths,
    AsrLanguage language, {
    List<AsrSegmentSpan>? segments,
  }) async {
    final Directory root = await _jobsRoot();
    final String id = jobIdFor(
      audioPaths,
      language,
      profile: audioProfile,
      segments: segments,
    );
    return Directory(p.join(root.path, id));
  }

  /// 纯函数：由文件名、字节数、模型包 id 与素材派生稳定 id（文件不存在按 0 字节计）。
  ///
  /// 素材进哈希：同一个文件按有声书转过、再按视频转，切段方式不同，结果不能
  /// 共用缓存（2026-10-15 实测 CLI 换 `--clean-speech` 后原样拿回上一次的 SRT）。
  /// 只在 [AsrAudioProfile.mixedAudio] 时写这一行——[AsrAudioProfile.cleanSpeech]
  /// 是 app 一直在用的那种，哈希保持原样，进行中的有声书任务不会失联。
  ///
  /// 给定分段（[segments]）同理：分段不同，识别的音频与产出的 cue 都不同，必须是
  /// 不同的缓存，所以把分段指纹（[asrSegmentSpansFingerprint]，与顺序无关）写进
  /// 哈希；不给分段时不写这一行，id 与之前逐字相同，进行中的旧任务不会失联。
  static String jobIdFor(
    List<String> audioPaths,
    AsrLanguage language, {
    AsrAudioProfile? profile,
    List<AsrSegmentSpan>? segments,
  }) {
    final StringBuffer sb = StringBuffer();
    for (final String path in audioPaths) {
      final File f = File(path);
      final int bytes = f.existsSync() ? f.lengthSync() : 0;
      sb
        ..write(p.basename(path))
        ..write('|')
        ..write(bytes)
        ..write('\n');
    }
    sb
      ..write('model=')
      ..write(asrModelPackFor(language, profile: profile).id)
      ..write('\n');
    if (profile == AsrAudioProfile.mixedAudio) {
      sb.write('profile=mixedAudio\n');
    } else if (profile == AsrAudioProfile.song) {
      // 歌曲与混音同一个包、同一种切段，但识别的是分离后的人声：结果不同，缓存
      // 必须分开。
      sb.write('profile=song\n');
    }
    if (segments != null) {
      sb
        ..write('segments=')
        ..write(asrSegmentSpansFingerprint(segments))
        ..write('\n');
    }
    return sha1.convert(utf8.encode(sb.toString())).toString();
  }

  /// 已有的任务状态（没有则 null）。[segments] 见 [jobDirFor]。
  Future<AsrJobState?> existingState(
    List<String> audioPaths,
    AsrLanguage language, {
    List<AsrSegmentSpan>? segments,
  }) async {
    final Directory dir = await jobDirFor(
      audioPaths,
      language,
      segments: segments,
    );
    if (!File(p.join(dir.path, AsrJobFiles.state)).existsSync()) return null;
    final ({AsrJobState state, bool fresh}) loaded =
        await AsrTranscribeJob.loadStateDetailed(
      dir,
      audioPaths,
      modelId: asrModelPackFor(language, profile: audioProfile).id,
    );
    return loaded.fresh ? null : loaded.state;
  }

  /// 已完成任务的 SRT 路径（未完成或不存在则 null）。[segments] 见 [jobDirFor]。
  Future<String?> finishedSrtPath(
    List<String> audioPaths,
    AsrLanguage language, {
    List<AsrSegmentSpan>? segments,
  }) async {
    final AsrJobState? state = await existingState(
      audioPaths,
      language,
      segments: segments,
    );
    if (state == null || !state.finished) return null;
    final Directory dir = await jobDirFor(
      audioPaths,
      language,
      segments: segments,
    );
    final File srt = File(p.join(dir.path, AsrJobFiles.srt));
    return srt.existsSync() ? srt.path : null;
  }

  /// 该字幕路径是否是本服务转录出来的产物（任务目录里的 `transcript.srt`，
  /// 旁边有 `state.json`）。导入链路据此决定要不要把命中 cue 的文本换成正文
  /// （听写文本换成正文后阅读器 DOM 重定位才精确）。
  static bool isAsrGeneratedSubtitlePath(String path) {
    if (p.basename(path) != AsrJobFiles.srt) return false;
    return File(p.join(p.dirname(path), AsrJobFiles.state)).existsSync();
  }

  /// 读转录产物旁边的逐 token 时间 sidecar（[AsrJobFiles.cueTokens]），按行号与
  /// 从同一份 SRT 解析出来的 cue 一一对应，供匹配后按正文句界重切 cue。
  ///
  /// 不是转录产物、sidecar 缺失 / 损坏、行数与 [expectedCount] 不符时返回 null
  /// ——**一条都不给**：行号错位比没有更糟。
  ///
  /// 抽包前这里直接往调用方的 `AudioCue.tokenTiming` 上写。那把两件事焊死了：
  /// 读 sidecar 是本包的事，往哪种 cue 类型上挂是调用方的事。现在只回读到的行，
  /// 由调用方自己挂到自己的 cue 类型上。
  static Future<List<AsrCueTokenTiming>?> readCueTokenTimings(
    String subtitlePath, {
    required int expectedCount,
  }) async {
    if (!isAsrGeneratedSubtitlePath(subtitlePath)) return null;
    final File sidecar = File(
      p.join(p.dirname(subtitlePath), AsrJobFiles.cueTokens),
    );
    if (!sidecar.existsSync()) return null;
    final List<AsrCueTokenTiming>? rows;
    try {
      rows = parseAsrCueTokenTimings(await sidecar.readAsString());
    } on FileSystemException catch (error) {
      developer.log(
        'ASR cue token sidecar unreadable: ${sidecar.path}',
        name: kAsrLogName,
        error: error,
      );
      return null;
    }
    if (rows == null || rows.length != expectedCount) {
      developer.log(
        'ASR cue token sidecar ignored: rows=${rows?.length} '
        'cues=$expectedCount',
        name: kAsrLogName,
      );
      return null;
    }
    return rows;
  }

  /// 全部音频的总时长（毫秒）；任一文件探不出就返回 null（策略按未知处理，
  /// 不拿部分和冒充总长）。
  Future<int?> _probeMaterialMs(List<String> audioPaths) async {
    int total = 0;
    for (final String path in audioPaths) {
      final int? ms = await _pcm.probeDurationMs(path);
      if (ms == null) return null;
      total += ms;
    }
    return total;
  }

  /// 丢弃该组音频在该语言下的全部转录进度与产物。[segments] 见 [jobDirFor]：
  /// 只丢这一组分段对应的任务，同一文件不给分段的任务不受影响。
  Future<void> discard(
    List<String> audioPaths,
    AsrLanguage language, {
    List<AsrSegmentSpan>? segments,
  }) async {
    final Directory dir = await jobDirFor(
      audioPaths,
      language,
      segments: segments,
    );
    if (dir.existsSync()) await dir.delete(recursive: true);
  }

  /// 装载引擎并构造任务（不开跑；调用方订阅 [AsrRunningTranscription.run]）。
  ///
  /// [segments]：「按给定分段识别」。给了就不用内部切段器（VAD / 滑窗），每段
  /// 识别成**一条** cue，cue 起止严格等于给定分段（见 [AsrFixedSegmenter] 与
  /// `AsrCueBuilder.buildOnePerSegment`）；识别为空的段不出 cue。分段相对音频
  /// 文件起点，所以只支持单个音频文件；不合法的分段（负起点、终点不大于起点）
  /// 直接抛 [ArgumentError]。任务 id 含分段指纹（[jobIdFor]），查状态 / 取产物 /
  /// 丢弃时要传同一组分段。
  Future<AsrRunningTranscription> start({
    required List<String> audioPaths,
    required AsrLanguage language,
    required AsrEncoderVariant variant,
    required AsrAccelerationPreference preference,
    List<AsrSegmentSpan>? segments,
  }) async {
    final List<AsrSegmentSpan>? spans =
        segments == null ? null : List<AsrSegmentSpan>.unmodifiable(segments);
    if (spans != null) {
      if (audioPaths.length != 1) {
        throw ArgumentError.value(
          audioPaths.length,
          'audioPaths',
          '给定分段（segments）只支持单个音频文件',
        );
      }
      validateAsrSegmentSpans(spans);
    }
    final AsrModelStore store = await _openStore(language, audioProfile);
    final Directory jobDir = await jobDirFor(
      audioPaths,
      language,
      segments: spans,
    );
    // 素材总时长（探测失败的文件按未知处理）：决定装载时预热几个静态桶。
    final int? materialMs = await _probeMaterialMs(audioPaths);
    if (runInIsolate) {
      return AsrIsolateTranscription.spawn(
        pcm: _pcm,
        backend: _backend,
        AsrIsolateJobSpec(
          storeDirPath: store.dir.path,
          pack: store.pack,
          language: language,
          variant: variant,
          preference: preference,
          audioPaths: List<String>.unmodifiable(audioPaths),
          jobDirPath: jobDir.path,
          chunkSeconds: chunkSeconds,
          audioProfile: audioProfile,
          batchSize: batchSize,
          usePipeline: usePipeline,
          useFp16Encoder: useFp16Encoder,
          staticBucketsOverride: staticBucketsOverride,
          materialMs: materialMs,
          greedySessions: greedySessions,
          greedyIntraOpThreads: greedyIntraOpThreads,
          segments: spans,
        ),
      );
    }
    final AsrEngineSessions sessions = await _loader.load(
      store: store,
      variant: variant,
      preference: preference,
      useFp16Encoder: useFp16Encoder,
      staticBucketsOverride: staticBucketsOverride,
      materialMs: materialMs,
      greedySessions: greedySessions,
      greedyIntraOpThreads:
          greedyIntraOpThreads ?? kAsrGreedyGraphIntraOpThreads,
    );
    try {
      final AsrSegmentDecoder decoder = sessions.newDecoder()..warmUp();
      final AsrTranscribeJob job = AsrTranscribeJob(
        jobDir: jobDir,
        audioPaths: audioPaths,
        modelId: store.pack.id,
        pcm: sessions.wrapPcmSource(_pcm),
        segmenter: buildAsrSegmenter(
          profile: audioProfile,
          sessions: sessions,
          segments: spans,
        ),
        decoder: decoder,
        batchSize: batchSize ??
            defaultBatchSizeFor(sessions.encoderResolution.effective),
        chunkSeconds: chunkSeconds,
        statsProvider: () => decoder.stats,
        usePipeline: usePipeline,
        oneCuePerSegment: spans != null,
      );
      return AsrInProcessTranscription(
        sessions: sessions,
        job: job,
        decoder: decoder,
      );
    } catch (_) {
      await sessions.close();
      rethrow;
    }
  }
}
