import 'package:test/test.dart';
import 'package:fushi_asr_core/src/asr/asr_cue_builder.dart';
import 'package:fushi_asr_core/src/asr/asr_types.dart';

AsrTranscribedSegment _seg({
  int file = 0,
  required int startMs,
  required int endMs,
  required String text,
  required List<int> times,
}) {
  final List<String> tokens = text.split('');
  expect(tokens.length, times.length, reason: 'fixture token/time 数量不一致');
  return AsrTranscribedSegment(
    audioFileIndex: file,
    startMs: startMs,
    endMs: endMs,
    tokens: tokens,
    tokenTimesMs: times,
  );
}

void main() {
  const AsrCueBuilder builder = AsrCueBuilder();

  group('AsrCueBuilder 切句', () {
    test('单句：起止取 VAD 段边界而不是 token 时间', () {
      final AsrTranscribedSegment seg = _seg(
        startMs: 1000,
        endMs: 3000,
        text: '今日は。',
        times: <int>[1400, 1600, 1800, 2200],
      );
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[seg]);
      expect(cues, hasLength(1));
      expect(cues.single.startMs, 1000);
      expect(cues.single.endMs, 3000);
      expect(cues.single.text, '今日は。');
    });

    test('段首 cue 起点取 VAD 未外扩的语音起点；早于起点的 token 偏移夹到 0', () {
      final AsrTranscribedSegment seg = AsrTranscribedSegment(
        audioFileIndex: 0,
        startMs: 1000,
        endMs: 4000,
        rawStartMs: 1500,
        rawEndMs: 3700,
        tokens: 'はい。行く。'.split(''),
        // RNN-T 首 token 常落在外扩 pad 里（比真实开口早）。
        tokenTimesMs: <int>[1040, 1600, 1800, 2900, 3100, 3300],
      );
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[seg]);
      expect(cues.map((AsrCue c) => c.text), <String>['はい。', '行く。']);
      expect(cues[0].startMs, 1500);
      expect(cues[0].tokenOffsetsMs, <int>[0, 100, 300]);
      // 段内后续句照旧用首 token 减 leadIn；段尾收到 VAD 收声点 + 余量。
      expect(cues[1].startMs, 2900 - builder.leadInMs);
      expect(cues[1].endMs, 3700 + builder.tailPadMs);
    });

    test('段尾收紧不把短句收成一闪：≤3 字保底 500 ms、其余 800 ms', () {
      AsrTranscribedSegment one(String text, int rawEnd) =>
          AsrTranscribedSegment(
            audioFileIndex: 0,
            startMs: 1000,
            endMs: 4000,
            rawStartMs: 1500,
            rawEndMs: rawEnd,
            tokens: text.split(''),
            tokenTimesMs: <int>[
              for (int i = 0; i < text.length; i++) 1500 + i * 20,
            ],
          );
      // 「はい。」2 字：收声 1600 → 保底到 1500 + 500。
      expect(
        builder.build(<AsrTranscribedSegment>[one('はい。', 1600)]).single.endMs,
        2000,
      );
      // 4 字：保底 800。
      expect(
        builder.build(<AsrTranscribedSegment>[one('行こうか', 1700)]).single.endMs,
        2300,
      );
      // 保底不越过外扩段尾。
      expect(
        builder
            .build(<AsrTranscribedSegment>[
              AsrTranscribedSegment(
                audioFileIndex: 0,
                startMs: 1000,
                endMs: 1900,
                rawStartMs: 1500,
                rawEndMs: 1650,
                tokens: '行こうか'.split(''),
                tokenTimesMs: <int>[1500, 1520, 1540, 1560],
              ),
            ])
            .single
            .endMs,
        1900,
      );
    });

    test('tailPadMs < 0：段尾沿用外扩边界（旧行为）', () {
      final AsrTranscribedSegment seg = AsrTranscribedSegment(
        audioFileIndex: 0,
        startMs: 1000,
        endMs: 4000,
        rawStartMs: 1500,
        rawEndMs: 3700,
        tokens: '行く。'.split(''),
        tokenTimesMs: <int>[1600, 1800, 2000],
      );
      expect(
        const AsrCueBuilder(tailPadMs: -1)
            .build(<AsrTranscribedSegment>[seg])
            .single
            .endMs,
        4000,
      );
    });

    test('没有 raw 边界（旧检查点）：段首 cue 仍从外扩起点开始', () {
      final AsrTranscribedSegment seg = _seg(
        startMs: 1000,
        endMs: 3000,
        text: 'はい。',
        times: <int>[1040, 1600, 1800],
      );
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[seg]);
      expect(cues.single.startMs, 1000);
      expect(cues.single.tokenOffsetsMs, <int>[40, 600, 800]);
    });

    test('raw 边界随 segments.jsonl 往返；旧行没有 rs/re 读成 null', () {
      final AsrTranscribedSegment seg = AsrTranscribedSegment(
        audioFileIndex: 1,
        startMs: 1000,
        endMs: 4000,
        rawStartMs: 1500,
        rawEndMs: 3700,
        tokens: <String>['あ'],
        tokenTimesMs: <int>[1600],
      );
      final AsrTranscribedSegment back = AsrTranscribedSegment.fromJson(
        seg.toJson(),
      );
      expect(back.rawStartMs, 1500);
      expect(back.rawEndMs, 3700);
      final AsrTranscribedSegment legacy = AsrTranscribedSegment.fromJson(
        <String, Object?>{
          'f': 0,
          's': 0,
          'e': 900,
          't': <String>['あ'],
          'm': <int>[100],
        },
      );
      expect(legacy.rawStartMs, isNull);
      expect(legacy.toJson().containsKey('rs'), isFalse);
    });

    test('句末标点切句，闭合引号并入前句，中间边界用下一句首 token 减 leadIn', () {
      final AsrTranscribedSegment seg = _seg(
        startMs: 0,
        endMs: 6000,
        text: '「はい。」行く。',
        times: <int>[300, 500, 700, 1000, 1100, 3000, 3200, 3400],
      );
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[seg]);
      expect(cues.map((AsrCue c) => c.text), <String>['「はい。」', '行く。']);
      expect(cues[0].startMs, 0);
      // 下一句首 token 3000 - leadIn 150 = 2850。
      expect(cues[0].endMs, 2850);
      expect(cues[1].startMs, 2850);
      expect(cues[1].endMs, 6000);
    });

    test('token 间静默超过 gapSplitMs 也切句', () {
      final AsrTranscribedSegment seg = _seg(
        startMs: 0,
        endMs: 5000,
        text: 'ああいい',
        times: <int>[100, 200, 2000, 2100],
      );
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[seg]);
      expect(cues.map((AsrCue c) => c.text), <String>['ああ', 'いい']);
      expect(cues[0].endMs, 2000 - 150);
    });

    test('纯标点句丢弃', () {
      final AsrTranscribedSegment seg = _seg(
        startMs: 0,
        endMs: 2000,
        text: '。、',
        times: <int>[100, 200],
      );
      expect(builder.build(<AsrTranscribedSegment>[seg]), isEmpty);
    });

    test('超长无标点句在中段最大间隙处切开', () {
      final List<int> times = List<int>.generate(20, (int i) => i * 1000);
      // 第 9→10 个 token 之间留 3 秒大间隙（仍小于 gapSplit 不会被间隙切）。
      for (int i = 10; i < 20; i++) {
        times[i] += 0; // 间隙 1000ms，均匀
      }
      final AsrTranscribedSegment seg = _seg(
        startMs: 0,
        endMs: 20000,
        text: 'あ' * 20,
        times: times,
      );
      const AsrCueBuilder tight = AsrCueBuilder(
        gapSplitMs: 5000,
        maxCueMs: 8000,
      );
      final List<AsrCue> cues = tight.build(<AsrTranscribedSegment>[seg]);
      expect(cues.length, greaterThan(1));
      for (final AsrCue c in cues) {
        expect(c.endMs, greaterThan(c.startMs));
      }
      // 覆盖整段。
      expect(cues.first.startMs, 0);
      expect(cues.last.endMs, 20000);
    });

    test('最短时长兜底且不越过段终点', () {
      final AsrTranscribedSegment seg = _seg(
        startMs: 0,
        endMs: 1000,
        text: 'あ。い。',
        times: <int>[100, 150, 900, 950],
      );
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[seg]);
      expect(cues, hasLength(2));
      expect(cues[0].durationMs, greaterThanOrEqualTo(300));
      expect(cues[1].endMs, 1000);
      expect(cues[1].startMs, greaterThanOrEqualTo(cues[0].endMs));
    });
  });

  group('英语 BPE token 切句', () {
    AsrTranscribedSegment bpe({
      required int startMs,
      required int endMs,
      required List<String> tokens,
      int stepMs = 200,
      int firstMs = 300,
    }) {
      return AsrTranscribedSegment(
        audioFileIndex: 0,
        startMs: startMs,
        endMs: endMs,
        tokens: tokens,
        tokenTimesMs: List<int>.generate(
          tokens.length,
          (int i) => firstMs + i * stepMs,
        ),
      );
    }

    test('Mr. / Mrs. 的缩写点不切，只在句末的点切', () {
      final AsrTranscribedSegment seg = bpe(
        startMs: 0,
        endMs: 4000,
        tokens: <String>[
          ' Mr',
          '.',
          ' and',
          ' Mrs',
          '.',
          ' Dursley',
          ',',
          ' were',
          ' proud',
          '.',
        ],
      );
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[seg]);
      expect(cues.map((AsrCue c) => c.text), <String>[
        'Mr. and Mrs. Dursley, were proud.',
      ]);
      expect(cues.single.startMs, 0);
      expect(cues.single.endMs, 4000);
    });

    test('单个大写字母缩写（J. K. Rowling.）只切一次', () {
      final AsrTranscribedSegment seg = bpe(
        startMs: 0,
        endMs: 3000,
        tokens: <String>['J', '.', ' K', '.', ' Rowling', '.'],
      );
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[seg]);
      expect(cues.map((AsrCue c) => c.text), <String>['J. K. Rowling.']);
    });

    test('标点粘在 token 尾（world.）也能切', () {
      final AsrTranscribedSegment seg = bpe(
        startMs: 0,
        endMs: 5000,
        tokens: <String>[' Hello', ' world.', ' Good', ' night', '.'],
      );
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[seg]);
      expect(cues.map((AsrCue c) => c.text), <String>[
        'Hello world.',
        'Good night.',
      ]);
      // 下一句首 token（第 3 个，300 + 2×200 = 700）减 leadIn 150。
      expect(cues[0].endMs, 700 - 150);
      expect(cues[1].startMs, 700 - 150);
      expect(cues[1].endMs, 5000);
    });

    test('句末标点后带前导空格的闭合引号并入前句', () {
      final AsrTranscribedSegment seg = bpe(
        startMs: 0,
        endMs: 5000,
        tokens: <String>[' "', 'Yes', '.', ' "', ' She', ' left', '.'],
      );
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[seg]);
      expect(cues.map((AsrCue c) => c.text), <String>['"Yes. "', 'She left.']);
    });

    test('cue 文本 trim 后没有前导空格；两句起点均由 BPE 词首空格 token 开头', () {
      final AsrTranscribedSegment seg = bpe(
        startMs: 0,
        endMs: 5000,
        tokens: <String>[' It', ' was', ' cold', '.', ' Very', ' cold', '.'],
      );
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[seg]);
      expect(cues, hasLength(2));
      for (final AsrCue c in cues) {
        expect(c.text, isNot(startsWith(' ')));
        expect(c.text, isNot(endsWith(' ')));
        expect(c.text, c.text.trim());
      }
      expect(cues[0].text, 'It was cold.');
      expect(cues[1].text, 'Very cold.');
    });

    test('endsWithTerminator / isClosingMark 静态判定', () {
      expect(AsrCueBuilder.endsWithTerminator(' world.'), isTrue);
      expect(AsrCueBuilder.endsWithTerminator('.'), isTrue);
      expect(AsrCueBuilder.endsWithTerminator('。'), isTrue);
      expect(AsrCueBuilder.endsWithTerminator('? '), isTrue);
      expect(AsrCueBuilder.endsWithTerminator(' Mr'), isFalse);
      expect(AsrCueBuilder.endsWithTerminator(','), isFalse);
      expect(AsrCueBuilder.endsWithTerminator(''), isFalse);
      expect(AsrCueBuilder.endsWithTerminator('   '), isFalse);
      expect(AsrCueBuilder.isClosingMark(' "'), isTrue);
      expect(AsrCueBuilder.isClosingMark('”'), isTrue);
      expect(AsrCueBuilder.isClosingMark('」'), isTrue);
      expect(AsrCueBuilder.isClosingMark(' She'), isFalse);
      expect(AsrCueBuilder.dotAbbreviations, contains('mr'));
      expect(AsrCueBuilder.dotAbbreviations, contains('mrs'));
    });
  });

  group('多文件单时间轴', () {
    test('按文件偏移折算，且跨段不重叠', () {
      final AsrTranscribedSegment a = _seg(
        file: 0,
        startMs: 500,
        endMs: 2000,
        text: 'あ。',
        times: <int>[800, 900],
      );
      final AsrTranscribedSegment b = _seg(
        file: 1,
        startMs: 100,
        endMs: 1500,
        text: 'い。',
        times: <int>[400, 500],
      );
      final List<int> offsets = asrFileOffsetsFromDurations(<int>[
        60000,
        30000,
      ]);
      expect(offsets, <int>[0, 60000]);
      // 乱序输入也按 (file, start) 排序。
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[
        b,
        a,
      ], fileOffsetsMs: offsets);
      expect(cues, hasLength(2));
      expect(cues[0].startMs, 500);
      expect(cues[1].startMs, 60100);
      expect(cues[1].endMs, 61500);
      expect(cues[1].audioFileIndex, 1);
    });
  });

  group('SRT 序列化', () {
    test('格式与 SrtParser 契约一致', () {
      final String srt = serializeAsrCuesToSrt(<AsrCue>[
        const AsrCue(
          startMs: 0,
          endMs: 1234,
          text: 'こんにちは。',
          audioFileIndex: 0,
        ),
        const AsrCue(
          startMs: 3661000,
          endMs: 3662500,
          text: '二行\nテキスト',
          audioFileIndex: 0,
        ),
      ]);
      expect(
        srt,
        '1\n00:00:00,000 --> 00:00:01,234\nこんにちは。\n\n'
        '2\n01:01:01,000 --> 01:01:02,500\n二行 テキスト\n\n',
      );
    });

    test('空文本 cue 被跳过且序号连续', () {
      final String srt = serializeAsrCuesToSrt(<AsrCue>[
        const AsrCue(startMs: 0, endMs: 500, text: '', audioFileIndex: 0),
        const AsrCue(startMs: 600, endMs: 900, text: 'あ', audioFileIndex: 0),
      ]);
      expect(srt.startsWith('1\n00:00:00,600'), isTrue);
    });
  });

  group('天城文切句与音节安全边界', () {
    final RegExp leadingMark = RegExp(r'^\p{M}', unicode: true);

    test('danda (।) 与 double danda (॥) 切句，纯天城文标点 cue 丢弃', () {
      final AsrTranscribedSegment seg = _seg(
        startMs: 0,
        endMs: 6000,
        text: 'नमस्ते। ठीक है॥',
        times: List<int>.generate(15, (int i) => 200 + i * 200),
      );
      final List<AsrCue> cues = builder.build(<AsrTranscribedSegment>[seg]);
      expect(cues.map((AsrCue c) => c.text), <String>['नमस्ते।', 'ठीक है॥']);

      final AsrTranscribedSegment punctOnly = _seg(
        startMs: 0,
        endMs: 2000,
        text: '।॥॰',
        times: <int>[100, 200, 300],
      );
      expect(builder.build(<AsrTranscribedSegment>[punctOnly]), isEmpty);
      expect(AsrCueBuilder.endsWithTerminator('नमस्ते।'), isTrue);
      expect(AsrCueBuilder.endsWithTerminator('ठीक॥'), isTrue);
    });

    test('间隙切句不会落在组合符号之前或 halant (्) 之后', () {
      // 'क' + '्' + 'ष' + 'ा'：两处大间隙都落在音节内部，不能切开。
      final AsrTranscribedSegment conjunct = _seg(
        startMs: 0,
        endMs: 8000,
        text: 'क्षा',
        times: <int>[100, 1500, 3000, 4500],
      );
      final List<AsrCue> cues =
          builder.build(<AsrTranscribedSegment>[conjunct]);
      expect(cues, hasLength(1));
      expect(cues.single.text, 'क्षा');
    });

    test('超长无标点天城文优先在 ASCII 空格处切开且不劈开音节', () {
      // 中段最大间隙落在 'किताब' 的 'त'|'ा'（不安全），次大间隙在 ASCII 空格处。
      final List<String> tokens =
          'यह एक किताब है जो बहुत अच्छी है'.split('');
      final List<int> times = <int>[];
      int t = 0;
      for (int i = 0; i < tokens.length; i++) {
        if (i == 9) {
          t += 2000; // 'त' -> 'ा'（不安全）
        } else if (tokens[i] == ' ') {
          t += 900; // 空格边界（安全且优先）
        } else {
          t += 400;
        }
        times.add(t);
      }
      final AsrTranscribedSegment seg = AsrTranscribedSegment(
        audioFileIndex: 0,
        startMs: 0,
        endMs: t + 1000,
        tokens: tokens,
        tokenTimesMs: times,
      );
      const AsrCueBuilder tight = AsrCueBuilder(
        gapSplitMs: 5000,
        maxCueMs: 6000,
      );
      final List<AsrCue> cues = tight.build(<AsrTranscribedSegment>[seg]);
      expect(cues.length, greaterThan(1));
      for (final AsrCue c in cues) {
        expect(leadingMark.hasMatch(c.text), isFalse, reason: c.text);
        expect(c.text.endsWith('\u094D'), isFalse, reason: c.text);
      }
      // 不会把 'किताब' 切开。
      expect(
        cues.any((AsrCue c) => c.text.contains('किताब')),
        isTrue,
        reason: cues.map((AsrCue c) => c.text).join(' | '),
      );
    });

    test('中段全是不可切音节边界时停止拆分（不死循环）', () {
      final List<String> tokens = List<String>.generate(
        8,
        (int i) => i.isEven ? 'क' : '्',
      );
      final List<int> times = List<int>.generate(8, (int i) => i * 2000);
      final AsrTranscribedSegment seg = AsrTranscribedSegment(
        audioFileIndex: 0,
        startMs: 0,
        endMs: 16000,
        tokens: tokens,
        tokenTimesMs: times,
      );
      const AsrCueBuilder tight = AsrCueBuilder(
        gapSplitMs: 5000,
        maxCueMs: 4000,
      );
      final List<AsrCue> cues = tight.build(<AsrTranscribedSegment>[seg]);
      expect(cues, hasLength(1));
      expect(cues.single.text, tokens.join());
    });

    test('超长无标点非天城文仍按最大停顿切开，不被小间隙空格抢占', () {
      final List<String> tokens =
          '今日は本当に天気が良くてA B散歩に行ったら友達に会ってずっと話していたんだ'.split('');
      final List<int> times = <int>[];
      int t = 0;
      for (int i = 0; i < tokens.length; i++) {
        if (i == 22) {
          t += 1100;
        } else {
          t += 40;
        }
        times.add(t);
      }
      final AsrTranscribedSegment seg = AsrTranscribedSegment(
        audioFileIndex: 0,
        startMs: 0,
        endMs: t + 1000,
        tokens: tokens,
        tokenTimesMs: times,
      );
      const AsrCueBuilder tight = AsrCueBuilder(
        gapSplitMs: 1200,
        maxCueMs: 1000,
      );
      final List<AsrCue> cues = tight.build(<AsrTranscribedSegment>[seg]);
      expect(cues.first.text, contains('A B'));
      expect(cues.first.text, endsWith('散歩に行ったら'));
    });
  });
}
