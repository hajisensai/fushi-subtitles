/// 有声书 ASR 模型清单：按**语言**分成模型包，每包列出文件名、下载直链、
/// 预期字节数、角色，以及该包与通用解码路径的两个契约参数（decoder 上下文长度、
/// 索引张量整型）。
///
/// 18 种界面语言各有一个包服务。前 8 种是 sherpa-onnx / icefall 导出的非流式
/// zipformer2 RNN-T，IO **名称**完全同构（见 `asr_types.dart` 文件头），差异只在
/// 词表与两个契约参数；其余 10 种（de / es / fr / it / nl / pt / tr / id / ar / hi）共用
/// Meta Omnilingual ASR 1B CTC（[AsrModelArchitecture.ctc]，原始波形输入）。每个
/// 包的 IO 都已用 `onnx` 逐文件核实（2026-09-06，`inspect_models.py`）：
///
/// | 语言 | 模型 | 词表 | ctx | 索引整型 | 备注 |
/// |---|---|---|---|---|---|
/// | ja | ReazonSpeech k2-v2 | 字符级 5224 | 2 | int64 | Apache-2.0 |
/// | en | LibriHeavy zipformer large punct-case | BPE 756、byte-fallback | 2 | int64 | 5 万小时**有声书**语料、输出带标点大小写 |
/// | zh | X-ASR zipformer zh-en punct（2026-06-03） | BPE 5000，含中英标点 token | 2 | **int32** | 词表无 `<unk>`；官方 `icefall-asr-zipformer-wenetspeech` 不带标点故不选 |
/// | yue | MDCC zipformer（2024-03-11） | 字符级 4852 | **1** | int64 | icefall `mdcc` recipe，只此一个非流式粤语 transducer |
/// | ko | zipformer-korean-2024-06-24 | BPE 5000，含 `.`/`?`/`,` | 2 | int64 | |
/// | ru | zipformer-ru-2025-04-20 | BPE 500 小写 | 2 | int64 | int8 仓库不含 int8 decoder，两变体共用 fp32 decoder |
/// | vi | zipformer-vi-2025-04-20 | BPE 2000 全大写 | 2 | int64 | 同上 |
/// | th | GigaSpeech 2 泰语 zipformer（2024-06-20） | BPE 2000 | 2 | int64 | icefall 仓库 `exp/` 里的导出 |
/// | 其余 10 种 | Omnilingual ASR 1B CTC v2（2026-02-05） | 字符级 10288，blank=`<s>` | — | — | `x[N,num_samples]` → `logits[N,T,10288]`，20 ms/帧；fp32 3.9 GB 外置权重走 GPU（≥ 8 GiB 显存），int8 1 GB 走 CPU |
///
/// 真机核对（2026-09-06，RTX 5090，各包自带 test wav，CPU int8 / GPU DirectML 两条
/// 路径）：韩语逐字命中参考；泰语除一个外来词外一致；越/俄/粤/中读出完整句子；
/// Omnilingual 德/英/法逐字命中（`alles hat ein ende nur die wurst hat zwei` /
/// `ask not what your country…` / `ne vous demandez pas…`），西语一处词序差。
///
/// - **英语**选 LibriHeavy 而不是 GigaSpeech / LibriSpeech 导出：LibriHeavy 本身就是
///   有声书语料，且输出**带标点大小写**——切句（`asr_cue_builder.dart` 按句末标点切）
///   与正文匹配都直接受益；GigaSpeech 版只吐全大写无标点。2026-09-05 用 int8 对
///   《Harry Potter and the Philosopher's Stone》前 90 s 实测：
///   `Mr. and Mrs. Dursley, of No. 4 Privet Drive, were proud to say that they
///   were perfectly normal thank you very. "Much.`——大写字母/数字大量走 byte-fallback
///   token（`<0x50>` = P），解码时必须把连续字节 token 合成 UTF-8（`AsrTokenTable`）。
/// - **上下文长度**（[AsrModelPack.decoderContextSize]）决定 decoder 输入 `y[N,ctx]`
///   与 Loop 图里 loop-carried `ctx` 的宽度；写错 ORT 建会话就报形状不符，不会静默
///   出错字。
/// - **索引整型**（[AsrModelPack.indexType]）决定 `x_lens` / `y` / `encoder_out_lens`
///   是 int64 还是 int32：X-ASR 的导出脚本把全部索引张量导成 int32，喂 int64 会被
///   ORT 直接拒绝。
///
/// VAD 是 k2-fsa 在 sherpa-onnx release 里重新导出的 silero-vad v4（Apache-2.0，
/// 仅 16 kHz 分支），每个包各带一份（643 KB，与「一个包一个目录、删包即清空」的
/// 磁盘语义一致，不值得为它引入跨包共享目录）。
///
/// 字节数**精确值**已核实（HF API `?blobs=true` 与 GitHub release 资产大小），
/// 每个 [AsrModelFile.expectedBytes] 旁不再重复列表。
///
/// decoder / joiner 也分精度：它们恒在 CPU 上逐帧跑，2026-09-05 真机对拍
/// （无職転生 01 前 10 分钟、185 段）：编码器走 DirectML 时 fp32 decoder/joiner 的
/// ASR 阶段 6.18 s、int8 8.66 s（小批次动态量化开销大于收益）；编码器走 CPU int8 时
/// 两者持平。故 fp32 变体全套 fp32、int8 变体全套 int8（上游没给 int8 decoder 的包
/// 两变体共用 fp32 decoder——它只有几 MB，且 int8 decoder 本来就不省时间）。
///
/// 日语镜像：`DeL-TaiseiOzaki/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01`
/// 只托管了 int8 编码器、fp32 decoder/joiner 与 `tokens.txt`，作为第二源；
/// hf-mirror 规则由共享层 `defaultHuggingFaceUrlCandidates` 对每个源派生。
///
/// 本层是纯数据 + 纯函数（就绪判定），没有 IO 副作用；下载与磁盘管理见
/// `asr_model_store.dart`。
library;

import 'dart:io';

import 'package:meta/meta.dart';

import 'package:fushi_asr_core/src/asr/asr_model_registry.dart';
import 'package:fushi_asr_core/src/onnx/model_file_downloader.dart';

/// 素材的声学属性：调用方对**自己的输入**作出的断言。
///
/// 这里刻意不是「选哪个 VAD 实现」——调用方不知道该选哪个，但它一定知道自己在
/// 转什么。实现映射只发生在一处（切段器的构造点）。
///
/// **没有默认值是有意的。** 能量门限是一个带前提的性能优化，前提是「语音与背景
/// 在能量上双模态可分」。这个前提以前是隐含的、没人检查的默认值，于是失效时
/// 静默给出自信的错误答案：2026-09-10 在一集 Re:Zero（内封英文字幕作真值）上
/// 实测，能量门限把 **89.3% 的片长**（219 段 / 1428.1 s）送进 ASR，其中
/// **34.6%（493.7 s）落在任何对白之外**，**31 段（14.2%）整段没有一句对白**
/// ——每一段都是一次幻听机会，而幻听出的 cue 会直接进字幕。让每个调用方显式
/// 签字，才是这个前提唯一可靠的检查方式。
enum AsrAudioProfile {
  /// 干净朗读：语音与静默的能量差 30 dB 以上，构成清晰的双模态分布。
  /// 有声书、录音棚 TTS、口述录音。
  ///
  /// 这是一个**断言**，不是偏好。选错的代价见 [mixedAudio]。
  cleanSpeech,

  /// 混音素材：动画、影视、任何带持续 BGM 或环境声的音源。
  ///
  /// 这类素材上能量门限不是「差一点」，是前提不成立，**调参数救不回来**：
  /// 上述那一集的失败段实测电平分布 p10 −39.3 / p50 −27.3 / p90 −21.8 dBFS，
  /// 整段挤在 17.5 dB 的窄带里，根本没有可供门限落脚的空谷；去掉
  /// [EnergyVadScorer.maxThresholdDb] 的夹紧仍有 158/312 帧判语音，要压到
  /// Silero 那 6/312 帧得把门限推到 −14.9 dBFS（≈本段峰值），代价是全片正常
  /// 对白大面积漏掉。
  ///
  /// 代价已经付过：`silero_vad.onnx` 是每个语言包的必下文件，会话在引擎装载时
  /// 无条件打开（跑能量门限时它也开着），零新依赖、零额外下载。
  mixedAudio,

  /// 歌曲：唱腔人声叠在伴奏上（音乐库歌词、OP/ED、角色歌）。
  ///
  /// 声学上是 [mixedAudio] 的一个特例，选包与切段都按 [mixedAudio]
  /// （[packProfile]）；区别只在识别前多一道**人声分离**
  /// （`asr_vocal_separation.dart`，UVR MDX-Net）：伴奏压掉后再送 ASR。
  ///
  /// 为什么值得多一道：2026-11-23 拿 メルト（やなぎなぎ ver.，270 s）在
  /// Parakeet TDT-CTC 0.6B ja 上实测，直接识别整句不出字（「死んでしまうわ」
  /// 「メルト 溶けてしまいそう」只剩「夢 / も / けてしま」）——是模型对唱腔 +
  /// 伴奏不出字，不是后处理删的（CLI 路径没有校对 / 去幻听）；先分离再识别，
  /// 这些句子回来了。代价是多下一个分离模型（[kAsrVocalSeparatorFile]，28 MB）
  /// 与每窗口一次分离前向（CPU 上约 0.35 s / 5.8 s 音频，峰值工作集见
  /// [kAsrVocalSeparationWorkingSetBytes]）。
  song;

  /// 选模型包、切段时当作哪种素材：[song] 按 [mixedAudio]，其余是自己。
  AsrAudioProfile get packProfile =>
      this == AsrAudioProfile.song ? AsrAudioProfile.mixedAudio : this;

  /// 识别前是否先做人声分离。
  bool get separatesVocals => this == AsrAudioProfile.song;
}

/// 模型包能声明服务的素材（[AsrModelPack.audioProfiles]）：只有声学上可区分的
/// 两类。[AsrAudioProfile.song] 是「[AsrAudioProfile.mixedAudio] + 前处理」，
/// 不是一种独立的包属性，包清单里写它是错的。
const List<AsrAudioProfile> kAsrPackAudioProfiles = <AsrAudioProfile>[
  AsrAudioProfile.cleanSpeech,
  AsrAudioProfile.mixedAudio,
];

/// 转录语言。持久化用 [AsrLanguage.tag]（BCP-47 主子标签；粤语用 ISO 639-3
/// `yue` 与普通话 `zh` 区分——它们是两种口语，不是两种书写），不要存枚举下标。
///
/// [nativeName] 是该语言母语者认得的名字，转录弹层下拉与设置页模型行直接显示它
/// （与界面语言选择器同一惯例，`FushiLocalisations.localeNames`），不走 i18n。
///
/// **不是 enum**：用户可以自带模型包（`AsrModelRegistry`），而自带包的语言未必在
/// 我们内置的 18 种里。封闭枚举会逼出一个 `AsrLanguage.custom` 特例分支——那是
/// 数据结构错了。这里是个带 [tag] 的值类型，内置 18 种是 static const 实例，
/// 用法（`AsrLanguage.japanese` / `AsrLanguage.values` / `==`）与 enum 时期逐字
/// 相同，自带包的语言只是多几个实例。
@immutable
class AsrLanguage {
  const AsrLanguage(this.tag, this.nativeName);

  /// 语言标签（`ja` / `en` / `zh` / `yue` …），偏好与任务目录用它。
  final String tag;

  /// 母语写法的语言名。
  final String nativeName;

  static const AsrLanguage japanese = AsrLanguage('ja', '日本語');
  static const AsrLanguage english = AsrLanguage('en', 'English');
  static const AsrLanguage mandarin = AsrLanguage('zh', '中文（普通话）');
  static const AsrLanguage cantonese = AsrLanguage('yue', '粵語');
  static const AsrLanguage korean = AsrLanguage('ko', '한국어');
  static const AsrLanguage russian = AsrLanguage('ru', 'Русский');
  static const AsrLanguage vietnamese = AsrLanguage('vi', 'Tiếng Việt');
  static const AsrLanguage thai = AsrLanguage('th', 'ไทย');
  // 以下 10 种走 Omnilingual CTC 包（[kAsrOmnilingualPack]）。
  static const AsrLanguage german = AsrLanguage('de', 'Deutsch');
  static const AsrLanguage spanish = AsrLanguage('es', 'Español');
  static const AsrLanguage french = AsrLanguage('fr', 'Français');
  static const AsrLanguage italian = AsrLanguage('it', 'Italiano');
  static const AsrLanguage dutch = AsrLanguage('nl', 'Nederlands');
  static const AsrLanguage portuguese = AsrLanguage('pt', 'Português');
  static const AsrLanguage turkish = AsrLanguage('tr', 'Türkçe');
  static const AsrLanguage indonesian = AsrLanguage('id', 'Bahasa Indonesia');
  static const AsrLanguage arabic = AsrLanguage('ar', 'العربية');
  static const AsrLanguage hindi = AsrLanguage('hi', 'हिन्दी');

  /// 内置的 18 种（顺序即 UI 展示顺序：8 个 transducer 包在前，10 个
  /// Omnilingual 语言在后）。**不含**用户自带包的语言，那些看 [registered]。
  static const List<AsrLanguage> values = <AsrLanguage>[
    japanese, english, mandarin, cantonese, korean, russian, vietnamese, thai,
    german, spanish, french, italian, dutch, portuguese, turkish, indonesian,
    arabic, hindi,
  ];

  /// 当前注册表（内置 + 用户清单）认得的全部语言。
  static List<AsrLanguage> get registered => asrModelRegistry.languages;

  /// 由标签反查**当前注册表里**的语言；不认识的标签返回 null（调用方自己定兜底）。
  ///
  /// 判据是注册表而不是 [values]：自带包注册进来的语言也该能按标签选中。没有装
  /// 用户清单时结果与内置 18 种逐字相同。
  static AsrLanguage? fromTag(String? tag) {
    if (tag == null) return null;
    for (final AsrLanguage l in registered) {
      if (l.tag == tag) return l;
    }
    return null;
  }

  /// 相等即标签相等：同一个标签的语言就是同一种语言，不管 [nativeName] 写法。
  @override
  bool operator ==(Object other) =>
      other is AsrLanguage && other.tag == tag;

  @override
  int get hashCode => tag.hashCode;

  @override
  String toString() => 'AsrLanguage($tag)';

  /// 由书的语言标签（EPUB `dc:language`，如 `ja-JP` / `en_GB` / `EN` / `zh-Hant-HK`）
  /// 推转录语言：先看整串是否指向粤语（`yue` 主子标签、或 `zh` 带 `HK` / `MO` /
  /// `yue` 子标签），否则取主子标签查 [fromTag]。空 / 空白 / 没有对应语音模型的
  /// 语言返回 null，调用方回退到「上次选择」偏好。
  static AsrLanguage? fromBookLanguage(String? bookLanguage) {
    if (bookLanguage == null) return null;
    final String trimmed = bookLanguage.trim();
    if (trimmed.isEmpty) return null;
    final List<String> parts = trimmed
        .split(RegExp(r'[-_]'))
        .map((String s) => s.toLowerCase())
        .toList();
    final String primary = parts.first;
    if (primary == 'yue') return cantonese;
    if (primary == 'zh' || primary == 'cmn') {
      const Set<String> cantoneseSubtags = <String>{'hk', 'mo', 'yue'};
      final bool isCantonese = parts
          .skip(1)
          .any((String s) => cantoneseSubtags.contains(s));
      return isCantonese ? cantonese : mandarin;
    }
    if (primary == 'hin') return fromTag('hi');
    return fromTag(primary);
  }
}

/// 编码器变体：fp32 给 GPU EP，int8 给 CPU（选择策略见 `asr_engine.dart`）。
enum AsrEncoderVariant { fp32, int8 }

/// 模型索引张量（`x_lens` / `y` / `encoder_out_lens`）的整型宽度。
enum AsrIndexType { int64, int32 }

/// 模型架构 = 解码路径：
/// - [transducer]：zipformer RNN-T，encoder / decoder / joiner 三个文件，逐帧贪心
///   （`asr_transducer_decoder.dart`）；
/// - [ctc]：单个编码器直接吐 `logits[N, T, V]`，逐帧 argmax 折叠
///   （`asr_ctc_decoder.dart`）。Omnilingual 吃**原始波形** `x[N, num_samples]`，
///   没有 fbank。
/// - [nemoCtc]：NeMo FastConformer CTC（Parakeet），吃 NeMo log-mel
///   `audio_signal[N, 80, T]` + `length[N]`，80 ms/帧（`asr_nemo_ctc_decoder.dart`）。
///   文件角色与 [ctc] 相同（`ctc*` + tokens + vad），不用 VAD：混音素材上
///   走滑窗切段（`asr_sliding_window.dart`），见 [AsrModelPack.audioProfiles]。
enum AsrModelArchitecture { transducer, ctc, nemoCtc }

/// 两种 CTC 架构共用文件角色与「必须显式写 blankToken」的规则。
bool asrIsCtcArchitecture(AsrModelArchitecture a) =>
    a == AsrModelArchitecture.ctc || a == AsrModelArchitecture.nemoCtc;

/// CTC 包的输入前端：
/// - [waveform]：原始波形 `x[N, num_samples]`（逐段归一化），输出 `logits`
///   （Omnilingual）；
/// - [nemoMel80]：NeMo 80 维 log-mel `features[N, 80, T]` + `lengths[N]`，图内
///   argmax 输出 `ids[N, T/8]` + `out_lengths[N]`（Kitsune / FastConformer CTC，
///   `asr_nemo_mel.dart`）。mel 滤波器组随包下发（[AsrModelRole.melFilterbank]）。
enum AsrCtcFrontend { waveform, nemoMel80 }

/// 模型文件角色。transducer 包用前六个，ctc 包用 `ctc*` 三个；tokens / vad 共用。
enum AsrModelRole {
  encoderFp32,
  encoderInt8,
  decoderFp32,
  decoderInt8,
  joinerFp32,
  joinerInt8,
  ctcModelFp32,
  ctcModelInt8,

  /// fp32 CTC 模型的 ONNX 外置权重（`model.weights`，与 `model.onnx` 同目录才能
  /// 建会话；ORT 按 `model.onnx` 所在目录解析相对路径）。
  ctcWeightsFp32,

  /// [AsrCtcFrontend.nemoMel80] 的 mel 滤波器组（numpy `[257, 80]`）。
  melFilterbank,
  tokens,
  vad,

  /// 人声分离模型（[AsrAudioProfile.song] 才有，见 [AsrModelPack.withVocalSeparation]）。
  /// 两个编码器变体共用。
  vocalSeparator,
}

/// 清单里的一个模型文件。
class AsrModelFile implements DownloadableModelFile {
  const AsrModelFile({
    required this.fileName,
    required this.url,
    required this.expectedBytes,
    required this.role,
    this.mirrorUrls = const <String>[],
  });

  /// 落盘文件名（与远端 basename 一致，Range 续传直接复用同 URL）。
  @override
  final String fileName;

  /// 主源直链。
  @override
  final String url;

  /// 预期字节数（精确值；用于 totalBytes 展示与下载后长度校验）。
  @override
  final int expectedBytes;

  final AsrModelRole role;

  /// 第二源直链（同一 blob 的其他托管处）；主源及其 hf-mirror 全失败后按序尝试。
  final List<String> mirrorUrls;

  Object toJson() => <String, Object?>{
        'fileName': fileName,
        'url': url,
        'expectedBytes': expectedBytes,
        'role': role.name,
        if (mirrorUrls.isNotEmpty) 'mirrorUrls': mirrorUrls,
      };

  factory AsrModelFile.fromJson(Object? json) {
    final Map<String, Object?> m = _asMap(json, 'model file');
    return AsrModelFile(
      fileName: _asString(m, 'fileName'),
      url: _asString(m, 'url'),
      expectedBytes: _asInt(m, 'expectedBytes'),
      role: _asEnum(m, 'role', AsrModelRole.values, (AsrModelRole v) => v.name),
      mirrorUrls: _asStringList(m, 'mirrorUrls'),
    );
  }
}

/// 一种语言的整套模型文件（两个编码器变体的并集 + 共用 tokens / vad）。
class AsrModelPack {
  const AsrModelPack({
    required this.languages,
    required this.id,
    required this.displayName,
    required this.sourceUrl,
    required this.files,
    this.architecture = AsrModelArchitecture.transducer,
    this.decoderContextSize = 2,
    this.indexType = AsrIndexType.int64,
    this.blankToken = '<blk>',
    this.fp32GpuMinBudgetBytes,
    this.audioProfiles = kAsrPackAudioProfiles,
    this.ctcFrontend = AsrCtcFrontend.waveform,
    this.license,
  });

  /// 本包适用于哪些素材（[AsrAudioProfile]）。默认全部——这是「通用包」。
  ///
  /// 只列一部分的是**专用包**：按语言 + 素材选包时（[AsrModelRegistry.packForLanguage]）
  /// 它只在列出的素材上参选，且不带素材类型的老调用方看不见它。Parakeet 日语
  /// 只声明 [AsrAudioProfile.mixedAudio]：它在动画上的读音 CER 是 ReazonSpeech 的
  /// 一半多一点，但没在有声书上验证过（token 时间 80 ms 一档，比 zipformer 粗一倍，
  /// EPUB 对齐依赖它），有声书照旧落到 ReazonSpeech。
  final List<AsrAudioProfile> audioProfiles;

  /// 是否在 [profile] 素材上参选；[profile] 为 null（老调用方）时只认通用包。
  ///
  /// [AsrAudioProfile.song] 按 [AsrAudioProfile.packProfile]（混音）参选。
  bool servesProfile(AsrAudioProfile? profile) => profile == null
      ? kAsrPackAudioProfiles.every(audioProfiles.contains)
      : audioProfiles.contains(profile.packProfile);

  /// CTC 包的输入前端（transducer 包忽略）。
  final AsrCtcFrontend ctcFrontend;

  /// 非宽松许可时给用户看的许可说明（如 `CC BY-NC 4.0`）；null = 无需额外提示。
  final String? license;

  /// 本包服务的语言（transducer 包一语言一包；Omnilingual 一包多语言）。
  final List<AsrLanguage> languages;

  /// 主语言（一语言一包时就是那一种；多语言包取首个，只作诊断/排序用）。
  AsrLanguage get language => languages.first;

  final AsrModelArchitecture architecture;

  /// `tokens.txt` 里 CTC blank / transducer blank 的记号名：sherpa-onnx 导出统一
  /// `<blk>`；Omnilingual 词表是 fairseq2 的 `<s> <pad> </s> <unk>`，blank 是 id 0
  /// 的 `<s>`（2026-09-06 用 onnxruntime 对四个 test wav 逐帧核实：id 0 占 6~7 成
  /// 帧、按它折叠得到正确文本，按 `<pad>`=1 折叠满屏 `<s>`）。
  final String blankToken;

  /// fp32 变体要上 GPU 至少需要的本进程显存预算（字节）；null = 不设门槛。
  /// Omnilingual 1B fp32 权重 3.9 GB + 激活，8 GiB 以下的卡直接给 int8 · CPU。
  final int? fp32GpuMinBudgetBytes;

  /// 磁盘目录名（`<appSupport>/asr_models/<id>`）与任务目录哈希的一部分；
  /// **冻结**，改了等于让用户已下载的模型与进行中的任务全部失联。
  final String id;

  /// 给用户看的模型名。
  final String displayName;

  /// 模型主页（设置页「来源」链接）。
  final String sourceUrl;

  /// 全部已知文件。角色互不相同；上游没给 int8 decoder 的包，int8 角色与 fp32
  /// 角色可以指向**同一个**文件名（[filesFor] 每个变体内文件名仍唯一）。
  final List<AsrModelFile> files;

  /// decoder 输入 `y[N, ctx]` 的上下文长度（模型元数据 `context_size`）。
  final int decoderContextSize;

  /// 索引张量整型宽度（文件头表格按模型核实）。
  final AsrIndexType indexType;

  /// 按角色取清单条目。
  AsrModelFile fileForRole(AsrModelRole role) =>
      files.firstWhere((AsrModelFile file) => file.role == role);

  /// 某个编码器变体跑起来需要的全部文件（同精度的 encoder / decoder / joiner +
  /// 共用的 tokens / vad）。编码器排第一：下载进度条与「先下最大的」都依赖这个顺序。
  List<AsrModelFile> filesFor(AsrEncoderVariant variant) {
    return switch (architecture) {
      AsrModelArchitecture.transducer => <AsrModelFile>[
        fileForRole(asrEncoderRole(variant)),
        fileForRole(asrDecoderRole(variant)),
        fileForRole(asrJoinerRole(variant)),
        fileForRole(AsrModelRole.tokens),
        fileForRole(AsrModelRole.vad),
        ..._vocalSeparatorFiles,
      ],
      // ctc / nemoCtc：模型（fp32 可能带外置权重）+ tokens / vad。
      AsrModelArchitecture.ctc || AsrModelArchitecture.nemoCtc =>
        <AsrModelFile>[
        fileForRole(asrCtcModelRole(variant)),
        if (variant == AsrEncoderVariant.fp32)
          for (final AsrModelFile f in files)
            if (f.role == AsrModelRole.ctcWeightsFp32) f,
        for (final AsrModelFile f in files)
          if (f.role == AsrModelRole.melFilterbank) f,
        fileForRole(AsrModelRole.tokens),
        fileForRole(AsrModelRole.vad),
        ..._vocalSeparatorFiles,
      ],
    };
  }

  Iterable<AsrModelFile> get _vocalSeparatorFiles =>
      files.where((AsrModelFile f) => f.role == AsrModelRole.vocalSeparator);

  /// 本包是否带人声分离模型（[withVocalSeparation] 派生出来的才有）。
  bool get hasVocalSeparator =>
      files.any((AsrModelFile f) => f.role == AsrModelRole.vocalSeparator);

  /// [AsrAudioProfile.song] 用的派生包：同一套识别文件 + [kAsrVocalSeparatorFile]。
  ///
  /// **[id] 不变**：分离模型落在同一个语言包目录里，「装没装 / 下载 / 删包」
  /// 全走这个包原有的 [filesFor] 路径，宿主的模型下载入口不用为歌曲另开一条；
  /// 代价是两个语言都转歌曲时各存一份 28 MB。任务目录哈希靠
  /// `AsrTranscriptionService.jobIdFor` 里的素材行区分，不靠 id。
  AsrModelPack withVocalSeparation() {
    if (hasVocalSeparator) return this;
    return AsrModelPack(
      languages: languages,
      id: id,
      displayName: displayName,
      sourceUrl: sourceUrl,
      files: <AsrModelFile>[...files, kAsrVocalSeparatorFile],
      architecture: architecture,
      decoderContextSize: decoderContextSize,
      indexType: indexType,
      blankToken: blankToken,
      fp32GpuMinBudgetBytes: fp32GpuMinBudgetBytes,
      audioProfiles: audioProfiles,
      ctcFrontend: ctcFrontend,
      license: license,
    );
  }

  /// 某个变体全套文件的预期总字节数（用于「需要下多少」展示）。
  int totalBytes(AsrEncoderVariant variant) {
    return filesFor(
      variant,
    ).fold<int>(0, (int acc, AsrModelFile file) => acc + file.expectedBytes);
  }

  Object toJson() => <String, Object?>{
        'id': id,
        'displayName': displayName,
        'sourceUrl': sourceUrl,
        'architecture': architecture.name,
        'indexType': indexType.name,
        'decoderContextSize': decoderContextSize,
        'blankToken': blankToken,
        if (fp32GpuMinBudgetBytes != null)
          'fp32GpuMinBudgetBytes': fp32GpuMinBudgetBytes,
        if (!kAsrPackAudioProfiles.every(audioProfiles.contains))
          'audioProfiles': <String>[
            for (final AsrAudioProfile p in audioProfiles) p.name,
          ],
        if (ctcFrontend != AsrCtcFrontend.waveform)
          'ctcFrontend': ctcFrontend.name,
        if (license != null) 'license': license,
        'languages': <Object>[
          for (final AsrLanguage l in languages)
            <String, String>{'tag': l.tag, 'nativeName': l.nativeName},
        ],
        'files': <Object>[for (final AsrModelFile f in files) f.toJson()],
      };

  /// 从清单 JSON 建一个包。
  ///
  /// 缺省值刻意跟着**内置包最常见的形态**走，让自带一个普通 zipformer RNN-T 包
  /// 只需要写 id / languages / files：`architecture` 默认 transducer、
  /// `indexType` 默认 int64、`decoderContextSize` 默认 2、`blankToken` 默认
  /// `<blk>`。CTC 包必须显式写 `architecture` 与 `blankToken`——它们没有共识默认
  /// 值（Omnilingual 的 blank 是 `<s>`，猜错就是整篇乱码）。
  factory AsrModelPack.fromJson(Object? json) {
    final Map<String, Object?> m = _asMap(json, 'model pack');
    final String id = _asString(m, 'id');
    try {
      final Object? langs = m['languages'];
      if (langs is! List || langs.isEmpty) {
        throw const FormatException('languages 必须是非空数组');
      }
      final AsrModelArchitecture architecture = m.containsKey('architecture')
          ? _asEnum(m, 'architecture', AsrModelArchitecture.values,
              (AsrModelArchitecture v) => v.name)
          : AsrModelArchitecture.transducer;
      if (asrIsCtcArchitecture(architecture) && !m.containsKey('blankToken')) {
        throw const FormatException(
          'CTC 包必须显式写 blankToken（没有共识默认值，猜错整篇乱码）',
        );
      }
      final Object? files = m['files'];
      if (files is! List || files.isEmpty) {
        throw const FormatException('files 必须是非空数组');
      }
      return AsrModelPack(
        id: id,
        displayName:
            m.containsKey('displayName') ? _asString(m, 'displayName') : id,
        sourceUrl: m.containsKey('sourceUrl') ? _asString(m, 'sourceUrl') : '',
        architecture: architecture,
        indexType: m.containsKey('indexType')
            ? _asEnum(m, 'indexType', AsrIndexType.values,
                (AsrIndexType v) => v.name)
            : AsrIndexType.int64,
        decoderContextSize: m.containsKey('decoderContextSize')
            ? _asInt(m, 'decoderContextSize')
            : 2,
        blankToken:
            m.containsKey('blankToken') ? _asString(m, 'blankToken') : '<blk>',
        fp32GpuMinBudgetBytes: m['fp32GpuMinBudgetBytes'] == null
            ? null
            : _asInt(m, 'fp32GpuMinBudgetBytes'),
        audioProfiles: _audioProfilesFromJson(m),
        ctcFrontend: m.containsKey('ctcFrontend')
            ? _asEnum(m, 'ctcFrontend', AsrCtcFrontend.values,
                (AsrCtcFrontend v) => v.name)
            : AsrCtcFrontend.waveform,
        license: m['license'] == null ? null : _asString(m, 'license'),
        languages: <AsrLanguage>[
          for (final Object? l in langs) _languageFromJson(l),
        ],
        files: <AsrModelFile>[
          for (final Object? f in files) AsrModelFile.fromJson(f),
        ],
      );
    } on FormatException catch (error) {
      throw FormatException('模型包 "$id"：${error.message}');
    }
  }
}

AsrLanguage _languageFromJson(Object? json) {
  // 只给标签的短写法（`"ja"`）也认：自带包最常见的形态是复用已知语言。
  if (json is String) {
    return AsrLanguage.fromTag(json) ?? AsrLanguage(json, json);
  }
  final Map<String, Object?> m = _asMap(json, 'language');
  final String tag = _asString(m, 'tag');
  return AsrLanguage(
    tag,
    m.containsKey('nativeName') ? _asString(m, 'nativeName') : tag,
  );
}

Map<String, Object?> _asMap(Object? json, String what) {
  if (json is Map<String, Object?>) return json;
  throw FormatException('$what 必须是对象，实得 ${json.runtimeType}');
}

String _asString(Map<String, Object?> m, String key) {
  final Object? v = m[key];
  if (v is String && v.isNotEmpty) return v;
  throw FormatException('字段 $key 必须是非空字符串');
}

int _asInt(Map<String, Object?> m, String key) {
  final Object? v = m[key];
  if (v is int) return v;
  throw FormatException('字段 $key 必须是整数');
}

List<String> _asStringList(Map<String, Object?> m, String key) {
  final Object? v = m[key];
  if (v == null) return const <String>[];
  if (v is! List) throw FormatException('字段 $key 必须是数组');
  return <String>[
    for (final Object? e in v)
      if (e is String) e else throw FormatException('$key 的元素必须是字符串'),
  ];
}

/// 缺省 = 通用包（全部素材）；写了就必须非空、且每项都认得。
List<AsrAudioProfile> _audioProfilesFromJson(Map<String, Object?> m) {
  if (!m.containsKey('audioProfiles')) return kAsrPackAudioProfiles;
  final List<String> names = _asStringList(m, 'audioProfiles');
  if (names.isEmpty) {
    throw const FormatException('audioProfiles 写了就不能为空（缺省 = 全部素材）');
  }
  // 只认 [kAsrPackAudioProfiles]：`song` 是混音 + 前处理，不是包属性。
  return <AsrAudioProfile>[
    for (final String name in names)
      _asEnum(<String, Object?>{'audioProfiles': name}, 'audioProfiles',
          kAsrPackAudioProfiles, (AsrAudioProfile v) => v.name),
  ];
}

T _asEnum<T>(
  Map<String, Object?> m,
  String key,
  List<T> values,
  String Function(T) nameOf,
) {
  final Object? v = m[key];
  for (final T candidate in values) {
    if (nameOf(candidate) == v) return candidate;
  }
  throw FormatException(
    '字段 $key 必须是 ${values.map(nameOf).join(" / ")} 之一，实得 $v',
  );
}

const AsrModelFile kAsrVadFile = AsrModelFile(
  fileName: 'silero_vad.onnx',
  url:
      'https://github.com/k2-fsa/sherpa-onnx/releases/download/'
      'asr-models/silero_vad.onnx',
  expectedBytes: 643854,
  role: AsrModelRole.vad,
);

/// 人声分离模型：UVR MDX-Net `UVR_MDXNET_9482`（ONNX，取 sherpa-onnx 的发布件，
/// 它在 ONNX 元数据里写明了 STFT 参数：n_fft 4096 / hop 1024 / hann / center /
/// dim_f 2048 / dim_t 256 / 44.1 kHz，`asr_vocal_separation.dart` 的常量逐项对照
/// 它）。sherpa-onnx 文档明确要求从它的发布页取，不要从 TRvlvr/model_repo 取（那边
/// 的文件没有元数据、输入名不同）。
///
/// 选它而不是同发布页的 `UVR-MDX-NET-Voc_FT`（64 MB）：体积一半、窗口参数相同；
/// 歌词识别要的是「伴奏压下去、唱词还在」，不是可听的高保真人声。
///
/// 许可：UVR 项目（Anjok07/ultimatevocalremovergui）MIT；模型权重随 UVR 公开发布、
/// 无单独许可文件。只按需下载，不随包分发。
const AsrModelFile kAsrVocalSeparatorFile = AsrModelFile(
  fileName: 'UVR_MDXNET_9482.onnx',
  url: 'https://github.com/k2-fsa/sherpa-onnx/releases/download/'
      'source-separation-models/UVR_MDXNET_9482.onnx',
  expectedBytes: 29704738,
  role: AsrModelRole.vocalSeparator,
);

const String _kHf = 'https://huggingface.co/';

// ── 日语：ReazonSpeech k2-v2 ────────────────────────────────────────────────

const String _kJaPrimaryBase =
    'https://huggingface.co/reazon-research/reazonspeech-k2-v2/resolve/main/';
const String _kJaSecondaryBase =
    'https://huggingface.co/DeL-TaiseiOzaki/'
    'sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/resolve/main/';

const AsrModelPack kAsrJapanesePack = AsrModelPack(
  languages: <AsrLanguage>[AsrLanguage.japanese],
  id: 'reazonspeech-k2-v2',
  displayName: 'ReazonSpeech k2-v2',
  sourceUrl: 'https://huggingface.co/reazon-research/reazonspeech-k2-v2',
  files: <AsrModelFile>[
    AsrModelFile(
      fileName: 'encoder-epoch-99-avg-1.onnx',
      url: '${_kJaPrimaryBase}encoder-epoch-99-avg-1.onnx',
      expectedBytes: 592347848,
      role: AsrModelRole.encoderFp32,
    ),
    AsrModelFile(
      fileName: 'encoder-epoch-99-avg-1.int8.onnx',
      url: '${_kJaPrimaryBase}encoder-epoch-99-avg-1.int8.onnx',
      expectedBytes: 154670139,
      role: AsrModelRole.encoderInt8,
      mirrorUrls: <String>[
        '${_kJaSecondaryBase}encoder-epoch-99-avg-1.int8.onnx',
      ],
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-99-avg-1.onnx',
      url: '${_kJaPrimaryBase}decoder-epoch-99-avg-1.onnx',
      expectedBytes: 11767836,
      role: AsrModelRole.decoderFp32,
      mirrorUrls: <String>['${_kJaSecondaryBase}decoder-epoch-99-avg-1.onnx'],
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-99-avg-1.int8.onnx',
      url: '${_kJaPrimaryBase}decoder-epoch-99-avg-1.int8.onnx',
      expectedBytes: 2959337,
      role: AsrModelRole.decoderInt8,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-99-avg-1.onnx',
      url: '${_kJaPrimaryBase}joiner-epoch-99-avg-1.onnx',
      expectedBytes: 10720115,
      role: AsrModelRole.joinerFp32,
      mirrorUrls: <String>['${_kJaSecondaryBase}joiner-epoch-99-avg-1.onnx'],
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-99-avg-1.int8.onnx',
      url: '${_kJaPrimaryBase}joiner-epoch-99-avg-1.int8.onnx',
      expectedBytes: 2696970,
      role: AsrModelRole.joinerInt8,
    ),
    AsrModelFile(
      fileName: 'tokens.txt',
      url: '${_kJaPrimaryBase}tokens.txt',
      expectedBytes: 45754,
      role: AsrModelRole.tokens,
      mirrorUrls: <String>['${_kJaSecondaryBase}tokens.txt'],
    ),
    kAsrVadFile,
  ],
);

// ── 英语：LibriHeavy zipformer（标点 + 大小写） ──────────────────────────────

const String _kEnRepo =
    'csukuangfj/sherpa-onnx-zipformer-en-libriheavy-20230830-large-punct-case';
const String _kEnPrimaryBase = 'https://huggingface.co/$_kEnRepo/resolve/main/';

const AsrModelPack kAsrEnglishPack = AsrModelPack(
  languages: <AsrLanguage>[AsrLanguage.english],
  id: 'zipformer-en-libriheavy-punct-case',
  displayName: 'LibriHeavy zipformer (English)',
  sourceUrl: 'https://huggingface.co/$_kEnRepo',
  files: <AsrModelFile>[
    AsrModelFile(
      fileName: 'encoder-epoch-16-avg-2.onnx',
      url: '${_kEnPrimaryBase}encoder-epoch-16-avg-2.onnx',
      expectedBytes: 259807148,
      role: AsrModelRole.encoderFp32,
    ),
    AsrModelFile(
      fileName: 'encoder-epoch-16-avg-2.int8.onnx',
      url: '${_kEnPrimaryBase}encoder-epoch-16-avg-2.int8.onnx',
      expectedBytes: 68780141,
      role: AsrModelRole.encoderInt8,
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-16-avg-2.onnx',
      url: '${_kEnPrimaryBase}decoder-epoch-16-avg-2.onnx',
      expectedBytes: 2616855,
      role: AsrModelRole.decoderFp32,
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-16-avg-2.int8.onnx',
      url: '${_kEnPrimaryBase}decoder-epoch-16-avg-2.int8.onnx',
      expectedBytes: 670318,
      role: AsrModelRole.decoderInt8,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-16-avg-2.onnx',
      url: '${_kEnPrimaryBase}joiner-epoch-16-avg-2.onnx',
      expectedBytes: 1551717,
      role: AsrModelRole.joinerFp32,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-16-avg-2.int8.onnx',
      url: '${_kEnPrimaryBase}joiner-epoch-16-avg-2.int8.onnx',
      expectedBytes: 391431,
      role: AsrModelRole.joinerInt8,
    ),
    AsrModelFile(
      fileName: 'tokens.txt',
      url: '${_kEnPrimaryBase}tokens.txt',
      expectedBytes: 7368,
      role: AsrModelRole.tokens,
    ),
    kAsrVadFile,
  ],
);

// ── 普通话：X-ASR zipformer zh-en punct（2026-06-03） ───────────────────────
//
// 全部索引张量是 int32（`y` / `x_lens` / `encoder_out_lens`）；词表无 `<unk>`，
// 标点是带 `▁` 的独立 token（`▁，` / `▁。` / `▁,`），`AsrTokenTable.materialize`
// 不会在标点前留空格。

const String _kZhRepo =
    'csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-2026-06-03';
const String _kZhInt8Repo =
    'csukuangfj2/'
    'sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03';
const String _kZhBase = '$_kHf$_kZhRepo/resolve/main/';
const String _kZhInt8Base = '$_kHf$_kZhInt8Repo/resolve/main/';

const AsrModelPack kAsrMandarinPack = AsrModelPack(
  languages: <AsrLanguage>[AsrLanguage.mandarin],
  id: 'x-asr-zipformer-zh-en-punct-2026-06-03',
  displayName: 'X-ASR zipformer zh-en (punct)',
  sourceUrl: '$_kHf$_kZhRepo',
  indexType: AsrIndexType.int32,
  files: <AsrModelFile>[
    AsrModelFile(
      fileName: 'encoder-epoch-99-avg-1.onnx',
      url: '${_kZhBase}encoder-epoch-99-avg-1.onnx',
      expectedBytes: 599081672,
      role: AsrModelRole.encoderFp32,
    ),
    AsrModelFile(
      fileName: 'encoder-epoch-99-avg-1.int8.onnx',
      url: '${_kZhInt8Base}encoder-epoch-99-avg-1.int8.onnx',
      expectedBytes: 161744450,
      role: AsrModelRole.encoderInt8,
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-99-avg-1.onnx',
      url: '${_kZhBase}decoder-epoch-99-avg-1.onnx',
      expectedBytes: 11309084,
      role: AsrModelRole.decoderFp32,
    ),
    // 上游 int8 仓库没有 int8 decoder：两变体共用 fp32 decoder。
    AsrModelFile(
      fileName: 'decoder-epoch-99-avg-1.onnx',
      url: '${_kZhBase}decoder-epoch-99-avg-1.onnx',
      expectedBytes: 11309084,
      role: AsrModelRole.decoderInt8,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-99-avg-1.onnx',
      url: '${_kZhBase}joiner-epoch-99-avg-1.onnx',
      expectedBytes: 10260467,
      role: AsrModelRole.joinerFp32,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-99-avg-1.int8.onnx',
      url: '${_kZhInt8Base}joiner-epoch-99-avg-1.int8.onnx',
      expectedBytes: 2581422,
      role: AsrModelRole.joinerInt8,
    ),
    AsrModelFile(
      fileName: 'tokens.txt',
      url: '${_kZhBase}tokens.txt',
      expectedBytes: 58806,
      role: AsrModelRole.tokens,
    ),
    kAsrVadFile,
  ],
);

// ── 粤语：MDCC zipformer（2024-03-11，icefall mdcc recipe） ─────────────────
//
// decoder `context_size=1`（`y[N,1]`）；导出在 icefall 仓库的 `exp/` 目录下。

const String _kYueRepo = 'zrjin/icefall-asr-mdcc-zipformer-2024-03-11';
const String _kYueBase = '$_kHf$_kYueRepo/resolve/main/';

const AsrModelPack kAsrCantonesePack = AsrModelPack(
  languages: <AsrLanguage>[AsrLanguage.cantonese],
  id: 'zipformer-cantonese-mdcc-2024-03-11',
  displayName: 'MDCC zipformer (Cantonese)',
  sourceUrl: '$_kHf$_kYueRepo',
  decoderContextSize: 1,
  files: <AsrModelFile>[
    AsrModelFile(
      fileName: 'encoder-epoch-45-avg-35.onnx',
      url: '${_kYueBase}exp/encoder-epoch-45-avg-35.onnx',
      expectedBytes: 260000054,
      role: AsrModelRole.encoderFp32,
    ),
    AsrModelFile(
      fileName: 'encoder-epoch-45-avg-35.int8.onnx',
      url: '${_kYueBase}exp/encoder-epoch-45-avg-35.int8.onnx',
      expectedBytes: 69285978,
      role: AsrModelRole.encoderInt8,
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-45-avg-35.onnx',
      url: '${_kYueBase}exp/decoder-epoch-45-avg-35.onnx',
      expectedBytes: 10989238,
      role: AsrModelRole.decoderFp32,
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-45-avg-35.int8.onnx',
      url: '${_kYueBase}exp/decoder-epoch-45-avg-35.int8.onnx',
      expectedBytes: 2751632,
      role: AsrModelRole.decoderInt8,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-45-avg-35.onnx',
      url: '${_kYueBase}exp/joiner-epoch-45-avg-35.onnx',
      expectedBytes: 9956760,
      role: AsrModelRole.joinerFp32,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-45-avg-35.int8.onnx',
      url: '${_kYueBase}exp/joiner-epoch-45-avg-35.int8.onnx',
      expectedBytes: 2504924,
      role: AsrModelRole.joinerInt8,
    ),
    AsrModelFile(
      fileName: 'tokens.txt',
      url: '${_kYueBase}data/lang_char/tokens.txt',
      expectedBytes: 42525,
      role: AsrModelRole.tokens,
    ),
    kAsrVadFile,
  ],
);

// ── 韩语：zipformer-korean-2024-06-24 ────────────────────────────────────────

const String _kKoRepo = 'k2-fsa/sherpa-onnx-zipformer-korean-2024-06-24';
const String _kKoBase = '$_kHf$_kKoRepo/resolve/main/';

const AsrModelPack kAsrKoreanPack = AsrModelPack(
  languages: <AsrLanguage>[AsrLanguage.korean],
  id: 'zipformer-korean-2024-06-24',
  displayName: 'Zipformer (Korean, 2024-06-24)',
  sourceUrl: '$_kHf$_kKoRepo',
  files: <AsrModelFile>[
    AsrModelFile(
      fileName: 'encoder-epoch-99-avg-1.onnx',
      url: '${_kKoBase}encoder-epoch-99-avg-1.onnx',
      expectedBytes: 260990607,
      role: AsrModelRole.encoderFp32,
    ),
    AsrModelFile(
      fileName: 'encoder-epoch-99-avg-1.int8.onnx',
      url: '${_kKoBase}encoder-epoch-99-avg-1.int8.onnx',
      expectedBytes: 70784728,
      role: AsrModelRole.encoderInt8,
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-99-avg-1.onnx',
      url: '${_kKoBase}decoder-epoch-99-avg-1.onnx',
      expectedBytes: 11309084,
      role: AsrModelRole.decoderFp32,
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-99-avg-1.int8.onnx',
      url: '${_kKoBase}decoder-epoch-99-avg-1.int8.onnx',
      expectedBytes: 2844692,
      role: AsrModelRole.decoderInt8,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-99-avg-1.onnx',
      url: '${_kKoBase}joiner-epoch-99-avg-1.onnx',
      expectedBytes: 10260467,
      role: AsrModelRole.joinerFp32,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-99-avg-1.int8.onnx',
      url: '${_kKoBase}joiner-epoch-99-avg-1.int8.onnx',
      expectedBytes: 2581421,
      role: AsrModelRole.joinerInt8,
    ),
    AsrModelFile(
      fileName: 'tokens.txt',
      url: '${_kKoBase}tokens.txt',
      expectedBytes: 60246,
      role: AsrModelRole.tokens,
    ),
    kAsrVadFile,
  ],
);

// ── 俄语：zipformer-ru-2025-04-20 ────────────────────────────────────────────

const String _kRuRepo = 'csukuangfj/sherpa-onnx-zipformer-ru-2025-04-20';
const String _kRuInt8Repo = 'csukuangfj/sherpa-onnx-zipformer-ru-int8-2025-04-20';
const String _kRuBase = '$_kHf$_kRuRepo/resolve/main/';
const String _kRuInt8Base = '$_kHf$_kRuInt8Repo/resolve/main/';

const AsrModelPack kAsrRussianPack = AsrModelPack(
  languages: <AsrLanguage>[AsrLanguage.russian],
  id: 'zipformer-ru-2025-04-20',
  displayName: 'Zipformer (Russian, 2025-04-20)',
  sourceUrl: '$_kHf$_kRuRepo',
  files: <AsrModelFile>[
    AsrModelFile(
      fileName: 'encoder.onnx',
      url: '${_kRuBase}encoder.onnx',
      expectedBytes: 261058126,
      role: AsrModelRole.encoderFp32,
    ),
    AsrModelFile(
      fileName: 'encoder.int8.onnx',
      url: '${_kRuInt8Base}encoder.int8.onnx',
      expectedBytes: 70876638,
      role: AsrModelRole.encoderInt8,
    ),
    AsrModelFile(
      fileName: 'decoder.onnx',
      url: '${_kRuBase}decoder.onnx',
      expectedBytes: 2093080,
      role: AsrModelRole.decoderFp32,
    ),
    AsrModelFile(
      fileName: 'decoder.onnx',
      url: '${_kRuBase}decoder.onnx',
      expectedBytes: 2093080,
      role: AsrModelRole.decoderInt8,
    ),
    AsrModelFile(
      fileName: 'joiner.onnx',
      url: '${_kRuBase}joiner.onnx',
      expectedBytes: 1026462,
      role: AsrModelRole.joinerFp32,
    ),
    AsrModelFile(
      fileName: 'joiner.int8.onnx',
      url: '${_kRuInt8Base}joiner.int8.onnx',
      expectedBytes: 259417,
      role: AsrModelRole.joinerInt8,
    ),
    AsrModelFile(
      fileName: 'tokens.txt',
      url: '${_kRuBase}tokens.txt',
      expectedBytes: 6388,
      role: AsrModelRole.tokens,
    ),
    kAsrVadFile,
  ],
);

// ── 越南语：zipformer-vi-2025-04-20 ──────────────────────────────────────────

const String _kViRepo = 'csukuangfj/sherpa-onnx-zipformer-vi-2025-04-20';
const String _kViInt8Repo = 'csukuangfj/sherpa-onnx-zipformer-vi-int8-2025-04-20';
const String _kViBase = '$_kHf$_kViRepo/resolve/main/';
const String _kViInt8Base = '$_kHf$_kViInt8Repo/resolve/main/';

const AsrModelPack kAsrVietnamesePack = AsrModelPack(
  languages: <AsrLanguage>[AsrLanguage.vietnamese],
  id: 'zipformer-vi-2025-04-20',
  displayName: 'Zipformer (Vietnamese, 2025-04-20)',
  sourceUrl: '$_kHf$_kViRepo',
  files: <AsrModelFile>[
    AsrModelFile(
      fileName: 'encoder-epoch-12-avg-8.onnx',
      url: '${_kViBase}encoder-epoch-12-avg-8.onnx',
      expectedBytes: 261057692,
      role: AsrModelRole.encoderFp32,
    ),
    AsrModelFile(
      fileName: 'encoder-epoch-12-avg-8.int8.onnx',
      url: '${_kViInt8Base}encoder-epoch-12-avg-8.int8.onnx',
      expectedBytes: 70876129,
      role: AsrModelRole.encoderInt8,
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-12-avg-8.onnx',
      url: '${_kViBase}decoder-epoch-12-avg-8.onnx',
      expectedBytes: 5165084,
      role: AsrModelRole.decoderFp32,
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-12-avg-8.onnx',
      url: '${_kViBase}decoder-epoch-12-avg-8.onnx',
      expectedBytes: 5165084,
      role: AsrModelRole.decoderInt8,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-12-avg-8.onnx',
      url: '${_kViBase}joiner-epoch-12-avg-8.onnx',
      expectedBytes: 4104465,
      role: AsrModelRole.joinerFp32,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-12-avg-8.int8.onnx',
      url: '${_kViInt8Base}joiner-epoch-12-avg-8.int8.onnx',
      expectedBytes: 1033417,
      role: AsrModelRole.joinerInt8,
    ),
    AsrModelFile(
      fileName: 'tokens.txt',
      url: '${_kViBase}tokens.txt',
      expectedBytes: 25847,
      role: AsrModelRole.tokens,
    ),
    kAsrVadFile,
  ],
);

// ── 泰语：GigaSpeech 2 zipformer（2024-06-20，icefall 仓库 exp/ 导出） ────────

const String _kThRepo = 'yfyeung/icefall-asr-gigaspeech2-th-zipformer-2024-06-20';
const String _kThBase = '$_kHf$_kThRepo/resolve/main/';

const AsrModelPack kAsrThaiPack = AsrModelPack(
  languages: <AsrLanguage>[AsrLanguage.thai],
  id: 'zipformer-th-gigaspeech2-2024-06-20',
  displayName: 'GigaSpeech 2 zipformer (Thai)',
  sourceUrl: '$_kHf$_kThRepo',
  files: <AsrModelFile>[
    AsrModelFile(
      fileName: 'encoder-epoch-12-avg-5.onnx',
      url: '${_kThBase}exp/encoder-epoch-12-avg-5.onnx',
      expectedBytes: 592348221,
      role: AsrModelRole.encoderFp32,
    ),
    AsrModelFile(
      fileName: 'encoder-epoch-12-avg-5.int8.onnx',
      url: '${_kThBase}exp/encoder-epoch-12-avg-5.int8.onnx',
      expectedBytes: 154671320,
      role: AsrModelRole.encoderInt8,
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-12-avg-5.onnx',
      url: '${_kThBase}exp/decoder-epoch-12-avg-5.onnx',
      expectedBytes: 5165084,
      role: AsrModelRole.decoderFp32,
    ),
    AsrModelFile(
      fileName: 'decoder-epoch-12-avg-5.int8.onnx',
      url: '${_kThBase}exp/decoder-epoch-12-avg-5.int8.onnx',
      expectedBytes: 1308690,
      role: AsrModelRole.decoderInt8,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-12-avg-5.onnx',
      url: '${_kThBase}exp/joiner-epoch-12-avg-5.onnx',
      expectedBytes: 4104465,
      role: AsrModelRole.joinerFp32,
    ),
    AsrModelFile(
      fileName: 'joiner-epoch-12-avg-5.int8.onnx',
      url: '${_kThBase}exp/joiner-epoch-12-avg-5.int8.onnx',
      expectedBytes: 1033417,
      role: AsrModelRole.joinerInt8,
    ),
    AsrModelFile(
      fileName: 'tokens.txt',
      url: '${_kThBase}data/lang_bpe_2000/tokens.txt',
      expectedBytes: 39142,
      role: AsrModelRole.tokens,
    ),
    kAsrVadFile,
  ],
);

// ── 其余 10 种界面语言：Meta Omnilingual ASR 1B CTC v2（1600+ 语言） ─────────
//
// 输入原始波形 `x[N, num_samples]` f32（逐段零均值单位方差归一化，同 sherpa-onnx
// `OfflineOmnilingualAsrCtcModel::NormalizeFeatures`），输出 `logits[N, num_frames,
// 10288]`，每帧 320 样本（20 ms）；词表字符级（含空格 token），无标点无大小写。
// 上限 40 s 音频，VAD 段 ≤ 20 s 在范围内。选 1B 不选 300M：2026-09-06 用 300M
// 跑四个 test wav，德语 Wurst→worst、西语 tu propio→te un puerto，字符级仍可用于
// 匹配但 1B 更稳；fp32 走 GPU（3.9 GB 外置权重）、int8 走 CPU（1 GB）。
// Apache-2.0（LICENSE 随包）。

const String _kOmniRepo =
    'csukuangfj2/sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-v2-2026-02-05';
const String _kOmniInt8Repo =
    'csukuangfj2/'
    'sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-v2-int8-2026-02-05';
const String _kOmniBase = '$_kHf$_kOmniRepo/resolve/main/';
const String _kOmniInt8Base = '$_kHf$_kOmniInt8Repo/resolve/main/';

const AsrModelPack kAsrOmnilingualPack = AsrModelPack(
  languages: <AsrLanguage>[
    AsrLanguage.german,
    AsrLanguage.spanish,
    AsrLanguage.french,
    AsrLanguage.italian,
    AsrLanguage.dutch,
    AsrLanguage.portuguese,
    AsrLanguage.turkish,
    AsrLanguage.indonesian,
    AsrLanguage.arabic,
    AsrLanguage.hindi,
  ],
  id: 'omnilingual-asr-1b-ctc-v2',
  displayName: 'Omnilingual ASR 1B (CTC, 1600+ languages)',
  sourceUrl: 'https://github.com/facebookresearch/omnilingual-asr',
  architecture: AsrModelArchitecture.ctc,
  blankToken: '<s>',
  fp32GpuMinBudgetBytes: 8 * 1024 * 1024 * 1024,
  files: <AsrModelFile>[
    AsrModelFile(
      fileName: 'model.onnx',
      url: '${_kOmniBase}model.onnx',
      expectedBytes: 1417766,
      role: AsrModelRole.ctcModelFp32,
    ),
    AsrModelFile(
      fileName: 'model.weights',
      url: '${_kOmniBase}model.weights',
      expectedBytes: 3902699712,
      role: AsrModelRole.ctcWeightsFp32,
    ),
    AsrModelFile(
      fileName: 'model.int8.onnx',
      url: '${_kOmniInt8Base}model.int8.onnx',
      expectedBytes: 1032239439,
      role: AsrModelRole.ctcModelInt8,
    ),
    AsrModelFile(
      fileName: 'tokens.txt',
      url: '${_kOmniBase}tokens.txt',
      expectedBytes: 90630,
      role: AsrModelRole.tokens,
      mirrorUrls: <String>['${_kOmniInt8Base}tokens.txt'],
    ),
    kAsrVadFile,
  ],
);

// ── 日语混音素材：NVIDIA Parakeet TDT-CTC 0.6B ja（CTC 分支）───────────────
//
// 2026-10-15 在 8 集动画（人工日文字幕作真值）上的读音 CER：本包 + 滑窗 13.6%，
// ReazonSpeech k2-v2 + 能量门限（原视频路径）20.7%、+ silero 24.1%。
// fp32 来自 onnx-asr（OpenVoiceOS），int8 来自 sherpa-onnx：两家 IO 一致，但
// OpenVoiceOS 的 int8 把卷积量化成 int8 权重的 ConvInteger，ONNX Runtime CPU 只有
// uint8 内核，会话直接建不起来（2026-10-15 实测）；sherpa-onnx 的 int8 是 uint8。
// 两份都是 CC BY 4.0。URL 钉 revision：expectedBytes 是精确值，上游换文件不能
// 静默换掉。

const String _kParakeetJaRepo =
    'OpenVoiceOS/nvidia-parakeet-tdt_ctc-0.6b-ja-onnx';
const String _kParakeetJaBase =
    '$_kHf$_kParakeetJaRepo/resolve/4353e7b9e2e9ebdd35e85b8140c7351d03c2219c/';
const String _kParakeetJaSherpaBase =
    '${_kHf}csukuangfj/'
    'sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8/'
    'resolve/bef18eb066808c90bd0f5df5be685767b0732de8/';

const AsrModelPack kAsrParakeetJapanesePack = AsrModelPack(
  languages: <AsrLanguage>[AsrLanguage.japanese],
  id: 'parakeet-tdt-ctc-0.6b-ja',
  displayName: 'NVIDIA Parakeet TDT-CTC 0.6B ja',
  sourceUrl: 'https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja',
  architecture: AsrModelArchitecture.nemoCtc,
  blankToken: '<blk>',
  audioProfiles: <AsrAudioProfile>[AsrAudioProfile.mixedAudio],
  // fp32 权重 2.5 GB + 15 s 窗口一批的激活。
  fp32GpuMinBudgetBytes: 4 * 1024 * 1024 * 1024,
  files: <AsrModelFile>[
    AsrModelFile(
      fileName: 'model.onnx',
      url: '${_kParakeetJaBase}model.onnx',
      expectedBytes: 953841,
      role: AsrModelRole.ctcModelFp32,
    ),
    AsrModelFile(
      // 名字由 model.onnx 里的外置数据引用决定，不能改。
      fileName: 'model.onnx_data',
      url: '${_kParakeetJaBase}model.onnx_data',
      expectedBytes: 2484355076,
      role: AsrModelRole.ctcWeightsFp32,
    ),
    AsrModelFile(
      fileName: 'model.int8.onnx',
      url: '${_kParakeetJaSherpaBase}model.int8.onnx',
      expectedBytes: 655542604,
      role: AsrModelRole.ctcModelInt8,
    ),
    AsrModelFile(
      fileName: 'vocab.txt',
      url: '${_kParakeetJaBase}vocab.txt',
      expectedBytes: 28557,
      role: AsrModelRole.tokens,
    ),
    kAsrVadFile,
  ],
);

// ── 日语可选：Kitsune 0.1B（FastConformer CTC，SubThx 导出） ───────────────
//
// `subthx/kitsune-onnx` 的 ONNX 导出：NeMo 80 维 log-mel 输入，图内 argmax，
// 子采样 8（80 ms/帧），SentencePiece BPE 3072 + `<blank>`=3072。GPU 用
// `model.mixed16b.onnx`（已是混合精度，不再做设备端 fp16 派生），CPU 用 int8。
// 2026-10-15 春物 90 min 同批：Hoshi 覆盖 99.98%（现役 K2 99.75%）、起点 lag
// p90 110 ms。**许可 CC BY-NC 4.0（非商用）**：不进内置注册表、不随包，只作
// 用户自选下载（[kAsrOptionalModelPacks]）。
const String _kKitsuneBase =
    'https://huggingface.co/subthx/kitsune-onnx/resolve/main/';

const AsrModelPack kAsrKitsunePack = AsrModelPack(
  languages: <AsrLanguage>[AsrLanguage.japanese],
  id: 'kitsune-p0.1b',
  displayName: 'Kitsune 0.1B (CTC)',
  sourceUrl: 'https://huggingface.co/subthx/kitsune-onnx',
  architecture: AsrModelArchitecture.ctc,
  ctcFrontend: AsrCtcFrontend.nemoMel80,
  blankToken: '<blank>',
  license: 'CC BY-NC 4.0',
  files: <AsrModelFile>[
    AsrModelFile(
      fileName: 'model.mixed16b.onnx',
      url: '${_kKitsuneBase}kitsune-p0.1b/model.mixed16b.onnx',
      expectedBytes: 197240725,
      role: AsrModelRole.ctcModelFp32,
    ),
    AsrModelFile(
      fileName: 'model.int8.onnx',
      url: '${_kKitsuneBase}kitsune-p0.1b/model.int8.onnx',
      expectedBytes: 185487186,
      role: AsrModelRole.ctcModelInt8,
    ),
    AsrModelFile(
      fileName: 'nemo80_fbanks.npy',
      url: '${_kKitsuneBase}nemo80_fbanks.npy',
      expectedBytes: 82368,
      role: AsrModelRole.melFilterbank,
    ),
    AsrModelFile(
      fileName: 'tokenizer.json',
      url: '${_kKitsuneBase}kitsune-p0.1b/tokenizer.json',
      expectedBytes: 395276,
      role: AsrModelRole.tokens,
    ),
    kAsrVadFile,
  ],
);

/// 不进默认注册表的可选包（许可或体积原因只给用户自选）；宿主把选中的包经
/// [AsrModelRegistry.mergedWith] 排到前面即生效。
const List<AsrModelPack> kAsrOptionalModelPacks = <AsrModelPack>[
  kAsrKitsunePack,
];

/// 全部模型包。按语言 + 素材取「第一个」（[AsrModelRegistry.packForLanguage]），
/// 所以**专用包排在同语言通用包之前**：Parakeet 日语只在混音素材上参选，排在
/// ReazonSpeech 前面才能在视频上胜出，有声书则跳过它落到 ReazonSpeech。
/// 通用的 transducer 包与 [AsrLanguage.values] 前 8 项同序，Omnilingual 包兜住
/// 其余 10 种。
const List<AsrModelPack> kAsrModelPacks = <AsrModelPack>[
  kAsrParakeetJapanesePack,
  kAsrJapanesePack,
  kAsrEnglishPack,
  kAsrMandarinPack,
  kAsrCantonesePack,
  kAsrKoreanPack,
  kAsrRussianPack,
  kAsrVietnamesePack,
  kAsrThaiPack,
  kAsrOmnilingualPack,
];

/// 某语言的模型包。
///
/// 查的是**当前注册表**（[asrModelRegistry]）而不是内置常量表——自带模型包就是
/// 从这里进来的。没装用户清单时结果与内置表逐字相同（每种内置 [AsrLanguage] 在
/// 每种素材上恰有一个首选包，见清单测试）。
///
/// [profile]：要转的素材。传了就会让给只适用该素材的专用包（Parakeet 日语之于
/// 视频）；不传只在通用包里选——老调用方的结果逐字不变。
///
/// [AsrAudioProfile.song] 取混音素材的包再挂上人声分离模型
/// （[AsrModelPack.withVocalSeparation]）。
AsrModelPack asrModelPackFor(AsrLanguage language, {AsrAudioProfile? profile}) {
  final AsrModelPack? found =
      asrModelRegistry.packForLanguage(language, profile: profile);
  final AsrModelPack? pack =
      found != null && profile != null && profile.separatesVocals
          ? found.withVocalSeparation()
          : found;
  if (pack == null) {
    throw StateError(
      '当前模型注册表里没有服务 ${language.tag} 的包；'
      '内置 18 语言之外的语言需要用 --models 提供清单',
    );
  }
  return pack;
}

AsrModelRole asrCtcModelRole(AsrEncoderVariant variant) => switch (variant) {
  AsrEncoderVariant.fp32 => AsrModelRole.ctcModelFp32,
  AsrEncoderVariant.int8 => AsrModelRole.ctcModelInt8,
};

AsrModelRole asrEncoderRole(AsrEncoderVariant variant) => switch (variant) {
  AsrEncoderVariant.fp32 => AsrModelRole.encoderFp32,
  AsrEncoderVariant.int8 => AsrModelRole.encoderInt8,
};

AsrModelRole asrDecoderRole(AsrEncoderVariant variant) => switch (variant) {
  AsrEncoderVariant.fp32 => AsrModelRole.decoderFp32,
  AsrEncoderVariant.int8 => AsrModelRole.decoderInt8,
};

AsrModelRole asrJoinerRole(AsrEncoderVariant variant) => switch (variant) {
  AsrEncoderVariant.fp32 => AsrModelRole.joinerFp32,
  AsrEncoderVariant.int8 => AsrModelRole.joinerInt8,
};

/// 一个模型文件的**下载候选 URL 序列**。
///
/// 顺序：主源 → 主源的 hf-mirror → 第二源 → 第二源的 hf-mirror。hf-mirror 排在
/// 第二源之前是因为两类失败的代价不对称：主源「连不上」是 20 s 超时，而第二源
/// 与主源同在 huggingface.co，网络不通时它也连不上，先试它只是再白付一次超时；
/// 反过来主源仓库下架是一次很快的 404，多试一个镜像几乎不花时间。
List<String> asrModelUrlCandidates(AsrModelFile file) {
  return <String>[
    for (final String source in <String>[file.url, ...file.mirrorUrls])
      ...defaultHuggingFaceUrlCandidates(source),
  ];
}

/// 最终文件是否就绪：存在且非空。
///
/// 刻意**不**在这里强校验长度==expected：下载器在 rename 前已做长度校验，能
/// 走到最终文件名的都通过了校验；而清单 expected 若因上游更新过期，强校验会把
/// 用户已可用的旧模型误判为缺失、陷入重复重下。
bool isAsrModelFileReady(File file) {
  if (!file.existsSync()) {
    return false;
  }
  return file.lengthSync() > 0;
}

/// ORT 在**模型文件本身读不出图**时给出的错误标记。
///
/// 逐条都是 onnxruntime 1.22 本机实测的原文（同一份 C++ 核心，FFI 与插件两个
/// 宿主拿到的字符串一致）：
///
/// | 文件状态 | ORT 报错 |
/// |---|---|
/// | 不存在 | `NO_SUCHFILE ... File doesn't exist` |
/// | 0 字节 | `ModelProto does not have a graph` |
/// | 被截断 / 内容不是 onnx | `INVALID_PROTOBUF ... Protobuf parsing failed` |
///
/// 靠错误串分类确实脆，但这里没有更硬的信号：ORT 只从 `createSession` 抛一个
/// 带文本的异常，插件宿主再包一层 `PlatformException`，错误码统一是
/// `ORT_ERROR`。误判的代价是**有界**的——被判坏的文件会被删掉重下，模型是可
/// 再生资源，不是用户数据；漏判则只是退回原来的行为（原样抛给用户）。
const List<String> kOnnxUnreadableModelMarkers = <String>[
  'INVALID_PROTOBUF',
  'Protobuf parsing failed',
  'ModelProto does not have a graph',
  'NO_SUCHFILE',
  "File doesn't exist",
];

/// 建会话失败是不是**这个模型文件本身**的问题（而不是 EP / 显存 / 运行时）。
///
/// **只认 [kOnnxUnreadableModelMarkers]，不拿长度当独立判据**：清单
/// [AsrModelFile.expectedBytes] 会因上游重新导出而过期，那种「长度不符但确实
/// 跑得起来」的旧档必须继续能用（与 [isAsrModelFileReady] 刻意宽松同一个理
/// 由）。长度只作为 [AsrModelFileUnusableException] 上的诊断字段，不参与判定。
bool isOnnxUnreadableModelFailure(Object error) {
  final String text = error.toString();
  return kOnnxUnreadableModelMarkers.any(text.contains);
}

/// 模型文件已落到最终名下，却**装不起来**：被截断、内容不是 onnx，或已被外部
/// 删除。
///
/// 与「未就绪」是两回事，这个区别正是本异常存在的理由：[isAsrModelFileReady]
/// 判的是「存在且非空」，一个被写坏的档永远满足它——设置页显示已下载、
/// `ModelFileDownloader.downloadAll` 把它当就绪跳过、转录每次都在同一处炸，
/// 用户除了手删整个模型目录没有任何出路。所以抛出前会把那个文件**删掉**
/// （[deleted]），把「重新下载」这条本来就存在的路重新打开。
class AsrModelFileUnusableException implements Exception {
  const AsrModelFileUnusableException({
    required this.fileName,
    required this.path,
    required this.actualBytes,
    required this.expectedBytes,
    required this.deleted,
    required this.cause,
  });

  /// 清单里的文件名（`encoder-epoch-99-avg-1.onnx`）。
  final String fileName;

  /// 出事时的绝对路径（用户报障时唯一能对上号的东西）。
  final String path;

  /// 抛出时磁盘上的实际字节数；文件已不存在为 `-1`。
  final int actualBytes;

  /// 清单里的预期字节数；清单未给为 `0`。
  final int expectedBytes;

  /// 那个文件是否已被删掉（被占用等原因删不掉时为 false，需用户手动删）。
  final bool deleted;

  /// ORT 抛出的原始错误，原样带上——上面那张标记表只覆盖已知形态，遇到新形态
  /// 时原文是唯一线索。
  final Object cause;

  @override
  String toString() {
    final StringBuffer buffer = StringBuffer(
      'AsrModelFileUnusableException($fileName at $path',
    );
    buffer.write(', actualBytes: $actualBytes');
    if (expectedBytes > 0) {
      buffer.write(', expectedBytes: $expectedBytes');
    }
    buffer.write(', deleted: $deleted, cause: $cause)');
    return buffer.toString();
  }
}
