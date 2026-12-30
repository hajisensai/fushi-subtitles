import 'package:fushi_asr_core/text.dart';
import 'package:test/test.dart';

/// FNV-1a 32-bit digest shared with `fushi_compute::parse::fold::FOLD_FNV1A`
/// across all Unicode scalar values `0..=0x10FFFF` (dropped code points as -1,
/// little-endian i32 bytes).
const int _kExpectedFoldFnv1a = 0x2cdc06ee;

void main() {
  group('AudioTextNormalizer Devanagari & fold parity', () {
    test('0..=0x10FFFF FNV-1a digest matches Fushi native fold.rs', () {
      int hash = 0x811c9dc5;
      for (int cp = 0; cp < 0x110000; cp++) {
        final int v = AudioTextNormalizer.foldCodePoint(cp);
        for (int shift = 0; shift < 32; shift += 8) {
          hash ^= (v >> shift) & 0xFF;
          hash = (hash * 0x01000193) & 0xFFFFFFFF;
        }
      }
      expect(
        hash,
        _kExpectedFoldFnv1a,
        reason: 'got 0x${hash.toRadixString(16).padLeft(8, '0')}',
      );
    });

    test('retains Devanagari letters/marks/nukta, folds digits, drops punct & ZWJ/ZWNJ', () {
      expect(
        AudioTextNormalizer.normalize('नमस्ते दुनिया। यह हैं कहाँ, दुःख॥'),
        'नमस्तेदुनियायहहैंकहाँदुःख',
      );
      expect(
        AudioTextNormalizer.normalize('क़िताब \u0958 ॲप डॉ\u0970'),
        'क़िताब\u0958ॲपडॉ',
      );
      expect(
        AudioTextNormalizer.normalize('अध्याय ०१२३४५६७८९।'),
        'अध्याय0123456789',
      );
      expect(
        AudioTextNormalizer.normalize('क्\u200Dष क्\u200Cष'),
        'क्षक्ष',
      );
    });

    test('normalizeWithOffsets keeps UTF-16 start offsets exact across danda', () {
      final NormalizedTextWithOffsets out =
          AudioTextNormalizer.normalizeWithOffsets('नमस्ते। १');
      expect(out.text, 'नमस्ते1');
      expect(out.starts, <int>[0, 1, 2, 3, 4, 5, 8]);
      expect(out.ends, <int>[1, 2, 3, 4, 5, 6, 9]);
    });
  });
}
