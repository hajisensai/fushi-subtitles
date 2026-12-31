/// 把 ASR 转录段落变成字幕 cue，并序列化为 SRT。
///
/// 纯函数、无 IO。产物是**单时间轴** SRT（多音频文件按累积时长偏移，与用户从
/// SubPlz 等工具导入的单份 SRT 同一约定），这样整条既有导入链路
/// （`parseCuesForFormat` → Dice 匹配 → `fushi-cue://` 落库 → 阅读器高亮）零改动
/// 即可消费；多文件场景下由 `reindexCuesByFileBoundaries` 还原文件下标。
///
/// 切句与定时规则（对 SubPlz/Whisper 产物「cue 开始太早、切分奇怪」两条抱怨的
/// 直接回应）：
/// - **切句按文本**：在句末标点（。！？!?…）处切，紧随其后的闭合引号/括号并入前句；
///   token 间静默超过 [AsrCueBuilder.gapSplitMs] 也切（VAD 段最长 20 s，段内可能有
///   停顿）。
/// - **二次模型对齐优先**：有 token 结束时间时，用句首 token 起点与句尾 token
///   终点定轴，保留句间静默，不再套用发射延迟补偿或 VAD 首尾。
/// - **旧结果用 VAD 静默边缘**：段首 cue 的起点 = VAD 段起点、段尾 cue 的终点 =
///   VAD 段终点。RNN-T 的 token 发射时间偏晚（模型看到足够上下文才吐字），拿首个
///   token 时间当起点会让高亮比人声慢半拍；静默边缘才是人耳感知的句子边界。
/// - 段内相邻 cue 的分界 = 下一句首 token 时间减 [AsrCueBuilder.leadInMs]（补偿发射
///   延迟），且不早于上一句末 token 时间 + 最小时长。
library;

import 'dart:convert';
import 'dart:math' as math;

import 'package:meta/meta.dart';
import 'package:fushi_asr_core/src/asr/asr_types.dart';

/// ASR 产物喂给 Dice 匹配器时建议的相似度阈值。
///
/// 用户自带的 .srt（SubPlz 等）文本就是正文，默认 0.8 合适；ASR 文本有听写差
/// （かな⇄漢字、同音字），bigram Dice 掉得快。2026-09-05 无職転生 01 前 10 分钟真机
/// 对照（`test/asr/realdata/asr_realdata_match_test.dart`）：0.8 → 78.4%，0.7 → 82.7%，
/// 0.6 → 83.8%，0.5 → 84.9%；0.6 以下增益趋平而误配风险上升，取 0.6。
const double kAsrSuggestedSimilarityThreshold = 0.6;

/// 一条待写 SRT 的 cue（全局单时间轴，毫秒）。
@immutable
class AsrCue {
  const AsrCue({
    required this.startMs,
    required this.endMs,
    required this.text,
    required this.audioFileIndex,
    this.tokens = const <String>[],
    this.tokenOffsetsMs = const <int>[],
    this.tokenEndOffsetsMs,
  });

  final int startMs;
  final int endMs;
  final String text;

  /// 来源音频文件下标（仅诊断用；SRT 里时间已按累积偏移折成单时间轴）。
  final int audioFileIndex;

  /// 本条 cue 的 token（拼接即 [text] 去首尾空白前的原样）与各 token 相对
  /// [startMs] 的发射时刻，两者等长（const 构造不能对列表取 length 做断言，
  /// 由 [AsrCueBuilder] 按同一下标列表构造保证）。SRT 装不下它们，随 SRT 写进
  /// sidecar（[serializeAsrCueTokens]），导入链路据此按正文句界重切 cue。
  final List<String> tokens;
  final List<int> tokenOffsetsMs;

  /// 各 token 相对 [startMs] 的**结束**时刻，与 [tokens] 等长；null = 未知
  /// （解码器给不出终点，或旧检查点）。写进 sidecar 的 `e` 字段。
  final List<int>? tokenEndOffsetsMs;

  int get durationMs => endMs - startMs;
}

/// [ends]（绝对毫秒）按下标 [idx] 取出、换成相对 [base] 的偏移；[ends] 为 null 时
/// 返回 null。与起点同口径夹到 ≥ 0（cue 起点被挤后时首 token 可能早于它）。
List<int>? _relativeEnds(List<int>? ends, Iterable<int> idx, int base) =>
    ends == null
        ? null
        : List<int>.unmodifiable(
            idx.map((int i) => math.max(0, ends[i] - base)));

final RegExp _nonSpoken = RegExp(r'[\s\p{P}\p{S}]', unicode: true);
final RegExp _combiningMark = RegExp(r'^\p{M}', unicode: true);
final RegExp _devanagari = RegExp(r'[\u0900-\u097F]');
const int _devanagariHalant = 0x094D;

bool _isSafeTokenBoundary(List<String> tokens, int prevIdx, int nextIdx) {
  int p = prevIdx;
  while (p >= 0 && tokens[p].isEmpty) {
    p--;
  }
  int n = nextIdx;
  while (n < tokens.length && tokens[n].isEmpty) {
    n++;
  }
  if (p < 0 || n >= tokens.length) return true;
  final String prev = tokens[p];
  final String next = tokens[n];
  final int nextFirst = next.codeUnitAt(0);
  if (AsrCueBuilder.isBoundarySpace(nextFirst)) return true;
  if (prev.codeUnitAt(prev.length - 1) == _devanagariHalant) return false;
  if (nextFirst < 0x0300) return true;
  return !_combiningMark.hasMatch(next);
}

bool _isAsciiSpaceBoundary(List<String> tokens, int prevIdx, int nextIdx) =>
    tokens[prevIdx].endsWith(' ') || tokens[nextIdx].startsWith(' ');

/// 转录段 → cue 的纯函数构造器。
class AsrCueBuilder {
  const AsrCueBuilder({
    this.leadInMs = 150,
    this.gapSplitMs = 1200,
    this.minCueMs = 300,
    this.maxCueMs = 15000,
    this.tailPadMs = 80,
  });

  /// 段末 cue 的终点 = VAD 原始收声点 + 此余量（毫秒）。外扩段尾（收声点 + 250 ms
  /// pad）是喂模型防尾字被吃的，拿它当终点每条字幕都在话说完后多挂 ~250 ms
  /// （春物 90 min 实测 lag 中位 262 ms → 95 ms）。<0 沿用外扩段尾（旧行为）。
  final int tailPadMs;

  /// 段内切句时，下一句起点在其首 token 之前预留的毫秒数（补偿 RNN-T 发射延迟）。
  final int leadInMs;

  /// 相邻 token 之间的静默超过此值就切句（即便没有句末标点）。
  final int gapSplitMs;

  /// cue 最短时长；短于此的 cue 终点后延到该值（不越过下一 cue 起点）。
  final int minCueMs;

  /// 超过此长度且没有任何标点的长句按 token 间最大间隙再切一刀，直到满足。
  final int maxCueMs;

  /// 句末标点：命中即切。
  static const Set<String> sentenceTerminators = <String>{
    '。',
    '！',
    '？',
    '!',
    '?',
    '…',
    '‥',
    '．',
    '.',
    '।',
    '॥',
  };

  /// 紧随句末标点时并入前句的闭合符号。
  static const Set<String> closingMarks = <String>{
    '」',
    '』',
    '）',
    ')',
    '】',
    '〕',
    '》',
    '〉',
    '"',
    '”',
    '’',
  };

  /// 句点后**不**切句的英文缩写（小写比较）：`Mr. Dursley` 切成两条 cue 只会
  /// 产出一条 200 ms 的「Mr.」碎片并把人名甩到下一句。单个大写字母缩写
  /// （`J. K. Rowling`）由 [_isAbbreviationDot] 按形态识别，不列在这里。
  static const Set<String> dotAbbreviations = <String>{
    'mr',
    'mrs',
    'ms',
    'dr',
    'prof',
    'sr',
    'jr',
    'st',
    'mt',
    'no',
    'vs',
    'etc',
  };

  /// 只由这些字符组成的 cue 不产出（纯标点/空白）。
  static final RegExp _punctOnly = RegExp(
    r'^[\s、。！？!?…‥．.,，「」『』（）()【】〔〕《》〈〉"”’・ー〜~\-\u0964\u0965\u0970]*$',
  );

  /// 码点是否为空白边界（ASCII 空白、NBSP、全角空格），用于切句与长度统计。
  static bool isBoundarySpace(int rune) =>
      rune == 0x20 ||
      (rune >= 0x09 && rune <= 0x0D) ||
      rune == 0xA0 ||
      rune == 0x3000;

  /// 相邻两个码点之间是否允许切开（不落在组合符号 `\p{M}` 之前或天城文 halant 之后）。
  static bool isSafeRuneBoundary(int prevRune, int nextRune) {
    if (isBoundarySpace(nextRune)) return true;
    if (prevRune == _devanagariHalant) return false;
    if (nextRune < 0x0300) return true;
    return !_combiningMark.hasMatch(String.fromCharCode(nextRune));
  }

  /// token 是否以句末标点收尾。字符级词表下 token 就是那个标点；BPE 词表下
  /// 标点也可能粘在词尾（`world.`），故按尾字符判。
  static bool endsWithTerminator(String token) {
    final String t = token.trimRight();
    if (t.isEmpty) return false;
    return sentenceTerminators.contains(t.substring(t.length - 1));
  }

  /// token（去掉 BPE 前导空格后）是否是闭合符号。
  static bool isClosingMark(String token) =>
      closingMarks.contains(token.trim());

  /// 本句到目前为止以 `.` 收尾时，这个点是不是缩写点（不该切句）：
  /// 最后一个词是 [dotAbbreviations] 之一，或单个大写字母（人名首字母）。
  static bool _isAbbreviationDot(String sentenceSoFar) {
    final String s = sentenceSoFar.trimRight();
    if (!s.endsWith('.')) return false;
    final String body = s.substring(0, s.length - 1);
    final int cut = body.lastIndexOf(RegExp(r'\s'));
    final String word = (cut < 0 ? body : body.substring(cut + 1)).trim();
    if (word.isEmpty) return false;
    if (word.length == 1 &&
        word.toUpperCase() == word &&
        word != word.toLowerCase()) {
      return true;
    }
    return dotAbbreviations.contains(word.toLowerCase());
  }

  /// 把（同一本书全部文件的）转录段落变成单时间轴 cue。
  ///
  /// [fileOffsetsMs] 下标 = audioFileIndex，值 = 该文件在单时间轴上的起点（前面
  /// 各文件时长之和）；缺省或长度不够时该文件偏移按 0 处理（单文件场景）。
  List<AsrCue> build(
    List<AsrTranscribedSegment> segments, {
    List<int> fileOffsetsMs = const <int>[],
  }) {
    final List<AsrTranscribedSegment> ordered =
        List<AsrTranscribedSegment>.of(resplitContinuousSegments(segments))
          ..sort((AsrTranscribedSegment a, AsrTranscribedSegment b) {
            final int byFile = a.audioFileIndex.compareTo(b.audioFileIndex);
            return byFile != 0 ? byFile : a.startMs.compareTo(b.startMs);
          });
    final List<AsrCue> out = <AsrCue>[];
    for (final AsrTranscribedSegment seg in ordered) {
      final int offset = seg.audioFileIndex < fileOffsetsMs.length
          ? fileOffsetsMs[seg.audioFileIndex]
          : 0;
      out.addAll(_buildForSegment(seg, offset));
    }
    // 跨段兜底：单时间轴上 cue 严格单调、不重叠。
    for (int i = 1; i < out.length; i++) {
      final AsrCue prev = out[i - 1];
      final AsrCue cur = out[i];
      if (cur.startMs < prev.endMs) {
        out[i - 1] = AsrCue(
          startMs: prev.startMs,
          endMs: cur.startMs > prev.startMs ? cur.startMs : prev.endMs,
          text: prev.text,
          audioFileIndex: prev.audioFileIndex,
          tokens: prev.tokens,
          tokenOffsetsMs: prev.tokenOffsetsMs,
          tokenEndOffsetsMs: prev.tokenEndOffsetsMs,
        );
      }
    }
    return out;
  }

  /// 「按给定分段识别」的建 cue：**一段一条 cue**，时间严格沿用给定分段
  /// （段的 `rawStartMs` / `rawEndMs`，即 `AsrFixedSegmenter` 写进去的原始分段；
  /// 缺失时退回段起止）。
  ///
  /// 与 [build] 的差别都是有意的：
  /// - 不按句末标点 / token 间隙再切——分段来自外部系统（MOSS），切点由它负责，
  ///   多句长条的拆分是显示后处理的事（`fushi_asr_subtitles` 的长条拆分）。
  /// - 不做跨段「不重叠」兜底——给定分段本身就可能重叠（多人同时说话），
  ///   改掉任何一个时间都违背「严格沿用」。
  /// - 识别为空、或只剩标点的段不出 cue；SRT 与 tokens sidecar 由同一份 cue
  ///   列表写出，行号照样一一对应。
  List<AsrCue> buildOnePerSegment(
    List<AsrTranscribedSegment> segments, {
    List<int> fileOffsetsMs = const <int>[],
  }) {
    final List<AsrTranscribedSegment> ordered =
        List<AsrTranscribedSegment>.of(segments)
          ..sort((AsrTranscribedSegment a, AsrTranscribedSegment b) {
            final int byFile = a.audioFileIndex.compareTo(b.audioFileIndex);
            if (byFile != 0) return byFile;
            final int byStart = (a.rawStartMs ?? a.startMs).compareTo(
              b.rawStartMs ?? b.startMs,
            );
            return byStart != 0
                ? byStart
                : (a.rawEndMs ?? a.endMs).compareTo(b.rawEndMs ?? b.endMs);
          });
    final List<AsrCue> out = <AsrCue>[];
    for (final AsrTranscribedSegment seg in ordered) {
      if (seg.tokens.isEmpty) continue;
      final String text = seg.tokens.join().trim();
      if (text.isEmpty || _punctOnly.hasMatch(text)) continue;
      final int offset = seg.audioFileIndex < fileOffsetsMs.length
          ? fileOffsetsMs[seg.audioFileIndex]
          : 0;
      final int start = seg.rawStartMs ?? seg.startMs;
      final int end = seg.rawEndMs ?? seg.endMs;
      out.add(
        AsrCue(
          startMs: start + offset,
          endMs: end + offset,
          text: text,
          audioFileIndex: seg.audioFileIndex,
          tokens: seg.tokens,
          tokenOffsetsMs: List<int>.unmodifiable(
            seg.tokenTimesMs.map((int t) => math.max(0, t - start)),
          ),
          tokenEndOffsetsMs: _relativeEnds(
            seg.tokenEndTimesMs,
            Iterable<int>.generate(seg.tokens.length),
            start,
          ),
        ),
      );
    }
    return out;
  }

  /// 滑窗产物（[AsrTranscribedSegment.continuous]）没有语音边界——段界是 12 s
  /// 一格的窗口网格。把同文件首尾相接的这类段拼回一条 token 流，在 token 起点
  /// 间隔超过 [silenceSplitMs] 处切成「伪语音段」，再交给常规的逐段建 cue：
  ///
  /// - 起点 = 首 token − [speechLeadMs]（CTC 尖峰落在发音起点附近，留一点开口），
  ///   终点 = 末 token + [speechTailMs]（尖峰只标起点，尾音还要一段）；
  /// - 都夹在拼接段的总边界内，且不越过下一个伪语音段的起点；
  /// - 起点同时写进 `rawStartMs`，段首 cue 从这里开始，而不是从窗口网格开始。
  ///
  /// 其余段原样返回。默认值与 2026-10-15 的 Python 对照实现一致（静音 600 ms
  /// ≈ 尖峰起点间隔 680 ms、首 −120 ms、尾 +400 ms），该实现在 8 集动画上的时间
  /// 轴重合度与 VAD 管线持平（IoU 0.69）。
  static List<AsrTranscribedSegment> resplitContinuousSegments(
    List<AsrTranscribedSegment> segments, {
    int silenceSplitMs = 680,
    int speechLeadMs = 120,
    int speechTailMs = 400,
  }) {
    if (!segments.any((AsrTranscribedSegment s) => s.continuous)) {
      return segments;
    }
    final List<AsrTranscribedSegment> sorted =
        List<AsrTranscribedSegment>.of(segments)
          ..sort((AsrTranscribedSegment a, AsrTranscribedSegment b) {
            final int byFile = a.audioFileIndex.compareTo(b.audioFileIndex);
            return byFile != 0 ? byFile : a.startMs.compareTo(b.startMs);
          });
    final List<AsrTranscribedSegment> out = <AsrTranscribedSegment>[];
    int i = 0;
    while (i < sorted.length) {
      final AsrTranscribedSegment first = sorted[i];
      if (!first.continuous) {
        out.add(first);
        i++;
        continue;
      }
      // 收一串同文件、首尾相接的滑窗段。
      final List<String> tokens = <String>[...first.tokens];
      final List<int> times = <int>[...first.tokenTimesMs];
      // 终点：整串都有才有，任一段缺（旧检查点混着新段）就整串按未知处理。
      List<int>? ends = first.tokenEndTimesMs == null
          ? null
          : <int>[...first.tokenEndTimesMs!];
      int runEnd = first.endMs;
      int j = i + 1;
      while (j < sorted.length &&
          sorted[j].continuous &&
          sorted[j].audioFileIndex == first.audioFileIndex &&
          sorted[j].startMs == runEnd) {
        tokens.addAll(sorted[j].tokens);
        times.addAll(sorted[j].tokenTimesMs);
        final List<int>? more = sorted[j].tokenEndTimesMs;
        ends = ends == null || more == null ? null : (ends..addAll(more));
        runEnd = sorted[j].endMs;
        j++;
      }
      final int runStart = first.startMs;
      // 按静音切成伪语音段：[from, to) 是 token 下标区间。
      final List<(int, int)> groups = <(int, int)>[];
      int from = 0;
      for (int k = 1; k <= tokens.length; k++) {
        if (k == tokens.length ||
            (times[k] - times[k - 1] > silenceSplitMs &&
                _isSafeTokenBoundary(tokens, k - 1, k))) {
          if (k > from) groups.add((from, k));
          from = k;
        }
      }
      for (int g = 0; g < groups.length; g++) {
        final (int a, int b) = groups[g];
        final int nextStart = g + 1 < groups.length
            ? times[groups[g + 1].$1] - speechLeadMs
            : runEnd;
        int start = times[a] - speechLeadMs;
        if (start < runStart) start = runStart;
        if (out.isNotEmpty &&
            out.last.audioFileIndex == first.audioFileIndex &&
            start < out.last.endMs) {
          start = out.last.endMs;
        }
        int end = times[b - 1] + speechTailMs;
        if (end > nextStart) end = nextStart;
        if (end > runEnd) end = runEnd;
        if (end <= start) end = start + kAsrEncoderFrameMs;
        out.add(
          AsrTranscribedSegment(
            audioFileIndex: first.audioFileIndex,
            startMs: start,
            endMs: end,
            rawStartMs: start,
            rawEndMs: end,
            tokens: List<String>.unmodifiable(tokens.sublist(a, b)),
            tokenTimesMs: List<int>.unmodifiable(times.sublist(a, b)),
            tokenEndTimesMs: ends == null
                ? null
                : List<int>.unmodifiable(ends.sublist(a, b)),
          ),
        );
      }
      i = j;
    }
    return out;
  }

  List<AsrCue> _buildForSegment(AsrTranscribedSegment seg, int offsetMs) {
    if (seg.tokens.isEmpty) return const <AsrCue>[];
    final List<List<int>> sentences = _splitSentences(seg);
    final List<AsrCue> cues = <AsrCue>[];
    for (int s = 0; s < sentences.length; s++) {
      final List<int> idx = sentences[s];
      final String text = _joinTokens(seg.tokens, idx);
      if (text.isEmpty || _punctOnly.hasMatch(text)) continue;
      final int firstTokenMs = seg.tokenTimesMs[idx.first];
      final int lastTokenMs = seg.tokenTimesMs[idx.last];
      final bool isFirst = s == 0;
      final bool isLast = s == sentences.length - 1;

      // 段首 cue 从 VAD 未外扩的语音起点开始：外扩 pad 只为喂模型防首字被吃，
      // 拿它当起点字幕会比人声早约半秒。缺 raw（旧检查点）时退回外扩边界。
      int start =
          isFirst ? (seg.rawStartMs ?? seg.startMs) : firstTokenMs - leadInMs;
      if (cues.isNotEmpty && start < cues.last.endMs) start = cues.last.endMs;
      if (start < seg.startMs) start = seg.startMs;

      int end;
      if (isLast) {
        final int? rawEnd = seg.rawEndMs;
        if (tailPadMs >= 0 && rawEnd != null) {
          // 只收尾、不外延：收到收声点 + 余量，但不把短句收得一闪而过
          // （≤3 字 500 ms、其余 800 ms）；保底本身不越过外扩段尾。
          final int chars = text.replaceAll(_nonSpoken, '').length;
          final int keep = start + (chars <= 3 ? 500 : 800);
          end = math.min(seg.endMs, math.max(rawEnd + tailPadMs, keep));
        } else {
          end = seg.endMs;
        }
      } else {
        final int nextFirstMs = seg.tokenTimesMs[sentences[s + 1].first];
        end = nextFirstMs - leadInMs;
      }
      final int floor = lastTokenMs + kAsrEncoderFrameMs;
      if (end < floor) end = floor;
      if (end - start < minCueMs) end = start + minCueMs;
      if (end > seg.endMs) end = seg.endMs;
      if (end <= start) end = start + kAsrEncoderFrameMs;

      cues.add(
        AsrCue(
          startMs: start + offsetMs,
          endMs: end + offsetMs,
          text: text,
          audioFileIndex: seg.audioFileIndex,
          tokens: List<String>.unmodifiable(idx.map((int i) => seg.tokens[i])),
          // 段首 cue 改从 raw 起点开始后，前几个 token 的发射时刻常早于起点（RNN-T
          // 首 token 实测比真实开口早约 0.44 s）：夹到 0，偏移不出现负数且保持单调。
          tokenOffsetsMs: List<int>.unmodifiable(
            idx.map((int i) => math.max(0, seg.tokenTimesMs[i] - start)),
          ),
          tokenEndOffsetsMs: _relativeEnds(seg.tokenEndTimesMs, idx, start),
        ),
      );
    }
    return cues;
  }

  /// 返回每句包含的 token 下标列表（按序、互不重叠、覆盖全部 token）。
  List<List<int>> _splitSentences(AsrTranscribedSegment seg) {
    final List<List<int>> sentences = <List<int>>[];
    List<int> current = <int>[];
    final int n = seg.tokens.length;
    for (int i = 0; i < n; i++) {
      final String tok = seg.tokens[i];
      if (current.isNotEmpty &&
          seg.tokenTimesMs[i] - seg.tokenTimesMs[current.last] > gapSplitMs &&
          _isSafeTokenBoundary(seg.tokens, current.last, i)) {
        sentences.add(current);
        current = <int>[];
      }
      current.add(i);
      if (endsWithTerminator(tok) &&
          !_isAbbreviationDot(_joinTokens(seg.tokens, current))) {
        // 吞掉紧随的闭合符号。
        while (i + 1 < n && isClosingMark(seg.tokens[i + 1])) {
          i++;
          current.add(i);
        }
        sentences.add(current);
        current = <int>[];
      }
    }
    if (current.isNotEmpty) sentences.add(current);
    return _splitOverlong(seg, sentences);
  }

  /// 超长无标点句：在 token 间最大间隙处递归对半切，直到时长 ≤ [maxCueMs] 或
  /// 已无处可切（少于 4 个 token 不再切，避免碎成单字）。
  List<List<int>> _splitOverlong(
    AsrTranscribedSegment seg,
    List<List<int>> sentences,
  ) {
    final List<List<int>> out = <List<int>>[];
    for (final List<int> s in sentences) {
      _splitOverlongInto(seg, s, out);
    }
    return out;
  }

  void _splitOverlongInto(
    AsrTranscribedSegment seg,
    List<int> s,
    List<List<int>> out,
  ) {
    final int span = seg.tokenTimesMs[s.last] - seg.tokenTimesMs[s.first];
    if (span <= maxCueMs || s.length < 4) {
      out.add(s);
      return;
    }
    final int lo = s.length ~/ 4;
    final int hi = (s.length * 3) ~/ 4;
    final bool preferSpace =
        s.any((int idx) => _devanagari.hasMatch(seg.tokens[idx]));
    int bestSpaceAt = -1;
    int bestSpaceGap = -1;
    int bestSafeAt = -1;
    int bestSafeGap = -1;
    for (int k = lo; k < hi && k + 1 < s.length; k++) {
      final int gap = seg.tokenTimesMs[s[k + 1]] - seg.tokenTimesMs[s[k]];
      final bool isSpace =
          preferSpace && _isAsciiSpaceBoundary(seg.tokens, s[k], s[k + 1]);
      if (isSpace ? gap <= bestSpaceGap : (bestSpaceAt >= 0 || gap <= bestSafeGap)) {
        continue;
      }
      if (!_isSafeTokenBoundary(seg.tokens, s[k], s[k + 1])) continue;
      if (isSpace) {
        bestSpaceGap = gap;
        bestSpaceAt = k;
      } else {
        bestSafeGap = gap;
        bestSafeAt = k;
      }
    }
    final int bestAt = bestSpaceAt >= 0 ? bestSpaceAt : bestSafeAt;
    if (bestAt < 0) {
      out.add(s);
      return;
    }
    _splitOverlongInto(seg, s.sublist(0, bestAt + 1), out);
    _splitOverlongInto(seg, s.sublist(bestAt + 1), out);
  }

  String _joinTokens(List<String> tokens, List<int> idx) {
    final StringBuffer sb = StringBuffer();
    for (final int i in idx) {
      sb.write(tokens[i]);
    }
    return sb.toString().trim();
  }
}

/// 把 cue 序列化成 SRT 文本（UTF-8 内容由调用方写文件）。
///
/// 时间戳 `HH:MM:SS,mmm`；`index` 从 1 起；每条 cue 之间空行；末尾一个换行。
/// 与 `SrtParser` 的解析契约一致（它容忍 `\n` 与 `\r\n`，此处用 `\n`）。
String serializeAsrCuesToSrt(List<AsrCue> cues) {
  final StringBuffer sb = StringBuffer();
  int index = 1;
  for (final AsrCue cue in cues) {
    if (cue.text.isEmpty) continue;
    sb
      ..write(index)
      ..write('\n')
      ..write(_srtTimestamp(cue.startMs))
      ..write(' --> ')
      ..write(_srtTimestamp(cue.endMs))
      ..write('\n')
      ..write(cue.text.replaceAll('\n', ' '))
      ..write('\n\n');
    index++;
  }
  return sb.toString();
}

/// 与 [serializeAsrCuesToSrt] **同一份 cue 列表**的逐 token 时间 sidecar：
/// JSON Lines，第 n 行对应 SRT 第 n 条（同样跳过空文本 cue），
/// `{"t":[token...],"o":[相对 cue 起点的毫秒...],"e":[相对 cue 起点的结束毫秒...]}`。
/// `e` 可选：解码器给不出终点（transducer）时整键不写，旧文件也没有它。SRT 是给
/// 通用解析器的出境格式，token 时间装不进去；导入链路认出转录产物后按行号配回
/// （`AsrTranscriptionService.readCueTokenTimings`）。
String serializeAsrCueTokens(List<AsrCue> cues) =>
    _serializeTokenRows(<(List<String>, List<int>, List<int>?)>[
      for (final AsrCue cue in cues)
        if (cue.text.isNotEmpty)
          (cue.tokens, cue.tokenOffsetsMs, cue.tokenEndOffsetsMs),
    ]);

/// 与 [serializeAsrCueTokens] 同一格式，但输入是已经和 SRT 行号对齐的
/// [AsrCueTokenTiming] 列表（转录结果读回后的形态：`TranscribeOutcome.tokenTimings`）。
/// 调用方保证列表与写出的 SRT 一一对应，这里不再按空文本过滤。
String serializeAsrCueTokenTimings(List<AsrCueTokenTiming> timings) =>
    _serializeTokenRows(<(List<String>, List<int>, List<int>?)>[
      for (final AsrCueTokenTiming t in timings)
        (t.tokens, t.offsetsMs, t.endOffsetsMs),
    ]);

String _serializeTokenRows(List<(List<String>, List<int>, List<int>?)> rows) {
  final StringBuffer sb = StringBuffer();
  for (final (List<String> tokens, List<int> offsets, List<int>? ends)
      in rows) {
    sb
      ..write(
        jsonEncode(<String, Object?>{
          't': tokens,
          'o': offsets,
          if (ends != null) 'e': ends,
        }),
      )
      ..write('\n');
  }
  return sb.toString();
}

/// 解析 [serializeAsrCueTokens] 的产物，带上可选的终点（`e`）。
///
/// 坏行判据与 [parseAsrCueTokens] 相同；`e` 存在但长度不等 / 不是数字同样整体判
/// 无效。没有 `e` 的行（旧文件、transducer 产物）[AsrCueTokenTiming.endOffsetsMs]
/// 为 null。
List<AsrCueTokenTiming>? parseAsrCueTokenTimings(String text) {
  final List<AsrCueTokenTiming> out = <AsrCueTokenTiming>[];
  for (final String raw in const LineSplitter().convert(text)) {
    final String line = raw.trim();
    if (line.isEmpty) continue;
    try {
      final Object? decoded = jsonDecode(line);
      if (decoded is! Map<String, Object?>) return null;
      final List<String> tokens = (decoded['t'] as List<Object?>)
          .cast<String>()
          .toList(growable: false);
      final List<int> offsets = (decoded['o'] as List<Object?>)
          .map((Object? v) => (v as num).toInt())
          .toList(growable: false);
      if (tokens.length != offsets.length) return null;
      final Object? e = decoded['e'];
      List<int>? ends;
      if (e != null) {
        ends = (e as List<Object?>)
            .map((Object? v) => (v as num).toInt())
            .toList(growable: false);
        if (ends.length != tokens.length) return null;
      }
      out.add(
        AsrCueTokenTiming(
            tokens: tokens, offsetsMs: offsets, endOffsetsMs: ends),
      );
    } on Object {
      return null;
    }
  }
  return out;
}

/// 解析 [serializeAsrCueTokens] 的产物（只取 token 与起点，忽略可选的 `e`——
/// 老调用方的记录类型不变；要终点用 [parseAsrCueTokenTimings]）。坏行（半行/非
/// JSON/长度不等）整体判无效返回 null——sidecar 与 SRT 按行号配对，缺一行就全
/// 错位，宁可不挂。
List<({List<String> tokens, List<int> offsetsMs})>? parseAsrCueTokens(
  String text,
) {
  final List<({List<String> tokens, List<int> offsetsMs})> out =
      <({List<String> tokens, List<int> offsetsMs})>[];
  for (final String raw in const LineSplitter().convert(text)) {
    final String line = raw.trim();
    if (line.isEmpty) continue;
    try {
      final Object? decoded = jsonDecode(line);
      if (decoded is! Map<String, Object?>) return null;
      final List<String> tokens =
          (decoded['t'] as List<Object?>).cast<String>();
      final List<int> offsets = (decoded['o'] as List<Object?>)
          .map((Object? v) => (v as num).toInt())
          .toList(growable: false);
      if (tokens.length != offsets.length) return null;
      out.add((tokens: tokens, offsetsMs: offsets));
    } on Object {
      return null;
    }
  }
  return out;
}

String _srtTimestamp(int ms) {
  final int clamped = ms < 0 ? 0 : ms;
  final int h = clamped ~/ 3600000;
  final int m = (clamped % 3600000) ~/ 60000;
  final int s = (clamped % 60000) ~/ 1000;
  final int milli = clamped % 1000;
  String two(int v) => v.toString().padLeft(2, '0');
  return '${two(h)}:${two(m)}:${two(s)},${milli.toString().padLeft(3, '0')}';
}

/// 由各文件时长（毫秒，下标 = audioFileIndex）算单时间轴上每个文件的起点偏移。
List<int> asrFileOffsetsFromDurations(List<int> fileDurationsMs) {
  final List<int> offsets = List<int>.filled(fileDurationsMs.length, 0);
  for (int i = 1; i < fileDurationsMs.length; i++) {
    offsets[i] = offsets[i - 1] + fileDurationsMs[i - 1];
  }
  return offsets;
}

/// 一条 cue 的逐 token 发射时间：[tokens] 拼接即该 cue 的听写文本，[offsetsMs] 是
/// 各 token 相对 **cue 起点** 的发射时刻。
///
/// RNN-T 的发射偏晚，首 token 可能略晚于 cue 起点；cue 起点被前一条挤后时可为负。
/// 消费方是「命中 cue 按正文句界重切」（`cue_sentence_resegmenter.dart`）。
@immutable
class AsrCueTokenTiming {
  const AsrCueTokenTiming({
    required this.tokens,
    required this.offsetsMs,
    this.endOffsetsMs,
  })  : assert(tokens.length == offsetsMs.length),
        assert(endOffsetsMs == null || endOffsetsMs.length == tokens.length);

  final List<String> tokens;
  final List<int> offsetsMs;

  /// 各 token 相对 cue 起点的**结束**时刻（与 [tokens] 等长）；null = 未知
  /// （旧 sidecar 没有 `e`，或解码器给不出终点）。
  final List<int>? endOffsetsMs;

  int get length => tokens.length;
  bool get isEmpty => tokens.isEmpty;
}
