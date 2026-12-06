/// 本进程**所有 isolate** 共用的 ORT 状态。
///
/// ## 为什么不能是 Dart 静态
///
/// Dart 的静态 / 顶层变量按 isolate 隔离，而 ORT 的状态是进程级的：一个进程只能
/// 映射一份 `onnxruntime.dll`（Windows 上随包 CPU core 与下载的 DirectML core 二选
/// 一）；`OrtEnv` 是 ORT 内部带引用计数的进程单例，注册进去的 CUDA 插件 EP 对每个
/// isolate 都可见；CUDA 会话可能同时开在转录 isolate、OCR isolate 与根 isolate 里。
/// 「本进程选了哪份 core / 已经绑定了哪份 / CUDA 插件装没装、还有几个会话开着」
/// 这些事实要是放在 Dart 静态里，每个 isolate 都会各自得出一份——后台 isolate 会
/// 按自己的候选序列另装一份 core，空闲回收会在别的 isolate 还开着 CUDA 会话时卸掉
/// 插件。
///
/// ## 怎么实现
///
/// Windows：按 pid 命名的**命名互斥量 + 命名共享内存**（`Local\` 名字空间，
/// 页文件背书）。同一进程里每个 isolate 打开的是同一个内核对象、映射的是同一块
/// 物理页；所有读写都在互斥量里做（[OrtProcessState.locked]），body 必须同步——
/// Win32 互斥量按线程归属，而 isolate 只在同步执行段内保证不换 OS 线程。
///
/// 其它平台：没有 core 选择、也没有 CUDA 插件 EP 这条路，状态退化为本 isolate 内的
/// 一份 Dart 对象（[OrtSharedState] 的内存实现），语义上就是「这个 isolate 看到的
/// 进程」。
library;

import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'package:fushi_asr_onnx_ffi/src/win32.dart';

/// 进程级 ORT 状态的读写面。只在 [OrtProcessState.locked] 的 body 里用。
abstract interface class OrtSharedState {
  /// 经 `OrtRuntime.selectCore` 选中、尚未或已经绑定的 core 路径；空串 = 没选。
  String get selectedCorePath;
  set selectedCorePath(String value);

  /// 本进程第一次建 `OrtEnv` 时实际绑定的库（之后每个 isolate 都只认它）。
  String get boundCorePath;
  set boundCorePath(String value);

  /// [boundCorePath] 的版本串（`1.31.0`）。
  String get boundVersion;
  set boundVersion(String value);

  /// 注册 CUDA 插件 EP 用的目录；空串 = 没注册过。
  String get cudaDir;
  set cudaDir(String value);

  /// 注册成功过（之后被空闲回收卸掉也仍为 true，下次建 CUDA 会话时重新装载）。
  bool get cudaRegistered;
  set cudaRegistered(bool value);

  /// 插件库此刻在 ORT 里装着。
  bool get cudaLoaded;
  set cudaLoaded(bool value);

  /// 注册时 ORT 报的 CUDA 设备数。
  int get cudaDeviceCount;
  set cudaDeviceCount(int value);

  /// 本进程（全部 isolate）此刻开着、或正在建的 CUDA 插件会话数。
  int get openCudaSessions;
  set openCudaSessions(int value);

  /// 每建一个 CUDA 会话加一；空闲回收据它判断「等待期间有没有新会话」。
  int get cudaGeneration;
  set cudaGeneration(int value);

  /// 最后一个 CUDA 会话关闭的时刻（ms since epoch）。
  int get lastCudaCloseMs;
  set lastCudaCloseMs(int value);

  /// 空闲回收守望 isolate 正在跑（进程里至多一个）。
  bool get idleWatcherRunning;
  set idleWatcherRunning(bool value);
}

/// 进程级状态的唯一入口。
abstract final class OrtProcessState {
  /// 测试注入：非 null 时 [locked] 直接用它（不碰内核对象）。
  static OrtSharedState? debugOverride;

  static _WindowsSharedState? _windows;
  static final _MemorySharedState _memory = _MemorySharedState();

  /// 在进程级互斥里执行 [body]。**body 必须同步**：Win32 互斥量按 OS 线程归属，
  /// isolate 跨 `await` 可能换线程，异步 body 会在别的线程上释放别人的锁。
  static T locked<T>(T Function(OrtSharedState state) body) {
    final OrtSharedState? override = debugOverride;
    if (override != null) return body(override);
    if (!Platform.isWindows) return body(_memory);
    final _WindowsSharedState shared = _windows ??= _WindowsSharedState.open();
    return shared.locked(body);
  }

  /// 在锁内取一份值拷贝（诊断 / 日志 / 测试用）。
  static OrtStateSnapshot snapshot() => locked(OrtStateSnapshot.of);
}

/// [OrtSharedState] 的值拷贝。
class OrtStateSnapshot {
  OrtStateSnapshot.of(OrtSharedState s)
      : selectedCorePath = s.selectedCorePath,
        boundCorePath = s.boundCorePath,
        boundVersion = s.boundVersion,
        cudaDir = s.cudaDir,
        cudaRegistered = s.cudaRegistered,
        cudaLoaded = s.cudaLoaded,
        cudaDeviceCount = s.cudaDeviceCount,
        openCudaSessions = s.openCudaSessions,
        cudaGeneration = s.cudaGeneration,
        lastCudaCloseMs = s.lastCudaCloseMs,
        idleWatcherRunning = s.idleWatcherRunning;

  final String selectedCorePath;
  final String boundCorePath;
  final String boundVersion;
  final String cudaDir;
  final bool cudaRegistered;
  final bool cudaLoaded;
  final int cudaDeviceCount;
  final int openCudaSessions;
  final int cudaGeneration;
  final int lastCudaCloseMs;
  final bool idleWatcherRunning;

  @override
  String toString() => 'OrtStateSnapshot(selected=$selectedCorePath, '
      'bound=$boundCorePath@$boundVersion, cudaDir=$cudaDir, '
      'registered=$cudaRegistered, loaded=$cudaLoaded, '
      'devices=$cudaDeviceCount, open=$openCudaSessions, '
      'generation=$cudaGeneration, lastClose=$lastCudaCloseMs, '
      'watcher=$idleWatcherRunning)';
}

/// 内存实现：非 Windows 的「本 isolate 即进程」，以及测试。
class _MemorySharedState implements OrtSharedState {
  @override
  String selectedCorePath = '';
  @override
  String boundCorePath = '';
  @override
  String boundVersion = '';
  @override
  String cudaDir = '';
  @override
  bool cudaRegistered = false;
  @override
  bool cudaLoaded = false;
  @override
  int cudaDeviceCount = 0;
  @override
  int openCudaSessions = 0;
  @override
  int cudaGeneration = 0;
  @override
  int lastCudaCloseMs = 0;
  @override
  bool idleWatcherRunning = false;
}

/// 给测试用的内存实现（同 [OrtProcessState.debugOverride] 搭配）。
OrtSharedState newInMemoryOrtSharedState() => _MemorySharedState();

/// 共享内存块的布局。只追加字段、不改已有偏移；改布局必须改 [_kLayoutVersion]
/// （名字里带版本号，新旧布局不会映射到同一块）。
const int _kPathChars = 1024;
const int _kVersionBytes = 64;
const int _kMagic = 0x4F525453; // 'ORTS'
const int _kLayoutVersion = 1;

final class _Block extends Struct {
  @Uint32()
  external int magic;
  @Uint32()
  external int layout;
  @Array(_kPathChars)
  external Array<Uint16> selectedCorePath;
  @Array(_kPathChars)
  external Array<Uint16> boundCorePath;
  @Array(_kVersionBytes)
  external Array<Uint8> boundVersion;
  @Array(_kPathChars)
  external Array<Uint16> cudaDir;
  @Int32()
  external int cudaRegistered;
  @Int32()
  external int cudaLoaded;
  @Int32()
  external int cudaDeviceCount;
  @Int32()
  external int idleWatcherRunning;
  @Int64()
  external int openCudaSessions;
  @Int64()
  external int cudaGeneration;
  @Int64()
  external int lastCudaCloseMs;
}

class _WindowsSharedState implements OrtSharedState {
  _WindowsSharedState._(this._mutex, this._block);

  factory _WindowsSharedState.open() {
    final Kernel32 k = Kernel32.instance;
    final int pid = k.getCurrentProcessId();
    final String base = 'Local\\fushi-asr-onnx-ffi-v$_kLayoutVersion-$pid';
    return using((Arena arena) {
      final Pointer<Void> mutex = k.createMutexW(
          nullptr, 0, '$base-lock'.toNativeUtf16(allocator: arena));
      if (mutex == nullptr) {
        throw StateError('CreateMutexW($base-lock) 失败'
            '（GetLastError=${k.getLastError()}）');
      }
      final int size = sizeOf<_Block>();
      final Pointer<Void> mapping = k.createFileMappingW(
          kInvalidHandleValue,
          nullptr,
          kPageReadWrite,
          0,
          size,
          '$base-state'.toNativeUtf16(allocator: arena));
      if (mapping == nullptr) {
        throw StateError('CreateFileMappingW($base-state) 失败'
            '（GetLastError=${k.getLastError()}）');
      }
      final Pointer<Void> view =
          k.mapViewOfFile(mapping, kFileMapAllAccess, 0, 0, size);
      if (view == nullptr) {
        throw StateError('MapViewOfFile($base-state) 失败'
            '（GetLastError=${k.getLastError()}）');
      }
      // 句柄与视图刻意不关：本 isolate 存活期间一直要用，进程退出时内核回收。
      return _WindowsSharedState._(mutex, view.cast<_Block>());
    });
  }

  final Pointer<Void> _mutex;
  final Pointer<_Block> _block;

  T locked<T>(T Function(OrtSharedState state) body) {
    final Kernel32 k = Kernel32.instance;
    final int wait = k.waitForSingleObject(_mutex, kInfinite);
    // WAIT_ABANDONED：持锁线程没释放就退出了（isolate 被杀）。锁照样归我们；
    // 块里的数据是那次写到一半的样子，但每个字段都是独立的定长写，不存在
    // 「结构撕裂」到不可读，按现值继续。
    if (wait != kWaitObject0 && wait != kWaitAbandoned) {
      throw StateError('WaitForSingleObject 失败：$wait');
    }
    try {
      final _Block b = _block.ref;
      if (b.magic != _kMagic) {
        // 新建的页文件映射保证全零；这里只补魔数与版本。
        b.magic = _kMagic;
        b.layout = _kLayoutVersion;
      }
      return body(this);
    } finally {
      k.releaseMutex(_mutex);
    }
  }

  _Block get _b => _block.ref;

  static String _readWide(Array<Uint16> a) {
    final List<int> units = <int>[];
    for (int i = 0; i < _kPathChars; i++) {
      final int u = a[i];
      if (u == 0) break;
      units.add(u);
    }
    return String.fromCharCodes(units);
  }

  static void _writeWide(Array<Uint16> a, String value) {
    final List<int> units = value.codeUnits;
    if (units.length >= _kPathChars) {
      throw ArgumentError.value(
          value, 'value', '路径超过 ${_kPathChars - 1} 个 UTF-16 单元，进程状态放不下');
    }
    for (int i = 0; i < units.length; i++) {
      a[i] = units[i];
    }
    a[units.length] = 0;
  }

  @override
  String get selectedCorePath => _readWide(_b.selectedCorePath);
  @override
  set selectedCorePath(String value) => _writeWide(_b.selectedCorePath, value);

  @override
  String get boundCorePath => _readWide(_b.boundCorePath);
  @override
  set boundCorePath(String value) => _writeWide(_b.boundCorePath, value);

  @override
  String get boundVersion {
    final List<int> bytes = <int>[];
    for (int i = 0; i < _kVersionBytes; i++) {
      final int c = _b.boundVersion[i];
      if (c == 0) break;
      bytes.add(c);
    }
    return String.fromCharCodes(bytes);
  }

  @override
  set boundVersion(String value) {
    final Uint8List ascii = Uint8List.fromList(
        value.codeUnits.map((int c) => c < 0x80 ? c : 0x3F).toList());
    final int n =
        ascii.length < _kVersionBytes ? ascii.length : _kVersionBytes - 1;
    for (int i = 0; i < n; i++) {
      _b.boundVersion[i] = ascii[i];
    }
    _b.boundVersion[n] = 0;
  }

  @override
  String get cudaDir => _readWide(_b.cudaDir);
  @override
  set cudaDir(String value) => _writeWide(_b.cudaDir, value);

  @override
  bool get cudaRegistered => _b.cudaRegistered != 0;
  @override
  set cudaRegistered(bool value) => _b.cudaRegistered = value ? 1 : 0;

  @override
  bool get cudaLoaded => _b.cudaLoaded != 0;
  @override
  set cudaLoaded(bool value) => _b.cudaLoaded = value ? 1 : 0;

  @override
  int get cudaDeviceCount => _b.cudaDeviceCount;
  @override
  set cudaDeviceCount(int value) => _b.cudaDeviceCount = value;

  @override
  int get openCudaSessions => _b.openCudaSessions;
  @override
  set openCudaSessions(int value) => _b.openCudaSessions = value;

  @override
  int get cudaGeneration => _b.cudaGeneration;
  @override
  set cudaGeneration(int value) => _b.cudaGeneration = value;

  @override
  int get lastCudaCloseMs => _b.lastCudaCloseMs;
  @override
  set lastCudaCloseMs(int value) => _b.lastCudaCloseMs = value;

  @override
  bool get idleWatcherRunning => _b.idleWatcherRunning != 0;
  @override
  set idleWatcherRunning(bool value) => _b.idleWatcherRunning = value ? 1 : 0;
}
