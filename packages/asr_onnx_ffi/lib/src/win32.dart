/// 本包 Windows 专属能力共用的 kernel32 最小绑定。
///
/// 只放真用到的几个入口：DLL 按指定搜索规则装载（选 core / nvcuda）、进程环境
/// 变量（CUDA 插件要改进程 `PATH`——`Platform.environment` 是只读快照，改不了也
/// 读不到别人改过的值）、命名互斥量与命名共享内存（进程级 ORT 状态，见
/// `ort_process_state.dart`）。
///
/// 只能在 Windows 上取 [Kernel32.instance]；别的平台调用方先判 `Platform.isWindows`。
library;

import 'dart:ffi';

import 'package:ffi/ffi.dart';

/// `LoadLibraryExW` 的 flag：依赖 DLL 先在被装载 DLL 自己的目录里找。
const int kLoadWithAlteredSearchPath = 0x00000008;

/// `LoadLibraryExW` 的 flag：只在 `%SystemRoot%\System32` 里找。
const int kLoadLibrarySearchSystem32 = 0x00000800;

/// `WaitForSingleObject` 的返回值。
const int kWaitObject0 = 0x00000000;
const int kWaitAbandoned = 0x00000080;

/// `WaitForSingleObject` 的无限等待。
const int kInfinite = 0xFFFFFFFF;

/// `CreateFileMappingW` / `MapViewOfFile` 的常量。
const int kPageReadWrite = 0x04;
const int kFileMapAllAccess = 0x000F001F;

/// `INVALID_HANDLE_VALUE`：`CreateFileMappingW` 用它表示「页文件背书」。
final Pointer<Void> kInvalidHandleValue = Pointer<Void>.fromAddress(-1);

/// kernel32 入口表（进程内装一次，isolate 各自持有一份函数指针，指向同一模块）。
final class Kernel32 {
  Kernel32._(DynamicLibrary lib)
      : loadLibraryExW = lib.lookupFunction<
            Pointer<Void> Function(Pointer<Utf16>, Pointer<Void>, Uint32),
            Pointer<Void> Function(
                Pointer<Utf16>, Pointer<Void>, int)>('LoadLibraryExW'),
        getEnvironmentVariableW = lib.lookupFunction<
            Uint32 Function(Pointer<Utf16>, Pointer<Utf16>, Uint32),
            int Function(Pointer<Utf16>, Pointer<Utf16>,
                int)>('GetEnvironmentVariableW'),
        setEnvironmentVariableW = lib.lookupFunction<
            Int32 Function(Pointer<Utf16>, Pointer<Utf16>),
            int Function(
                Pointer<Utf16>, Pointer<Utf16>)>('SetEnvironmentVariableW'),
        createMutexW = lib.lookupFunction<
            Pointer<Void> Function(Pointer<Void>, Int32, Pointer<Utf16>),
            Pointer<Void> Function(
                Pointer<Void>, int, Pointer<Utf16>)>('CreateMutexW'),
        waitForSingleObject = lib.lookupFunction<
            Uint32 Function(Pointer<Void>, Uint32),
            int Function(Pointer<Void>, int)>('WaitForSingleObject'),
        releaseMutex = lib.lookupFunction<Int32 Function(Pointer<Void>),
            int Function(Pointer<Void>)>('ReleaseMutex'),
        createFileMappingW = lib.lookupFunction<
            Pointer<Void> Function(Pointer<Void>, Pointer<Void>, Uint32, Uint32,
                Uint32, Pointer<Utf16>),
            Pointer<Void> Function(Pointer<Void>, Pointer<Void>, int, int, int,
                Pointer<Utf16>)>('CreateFileMappingW'),
        mapViewOfFile = lib.lookupFunction<
            Pointer<Void> Function(Pointer<Void>, Uint32, Uint32, Uint32, Size),
            Pointer<Void> Function(
                Pointer<Void>, int, int, int, int)>('MapViewOfFile'),
        getCurrentProcessId =
            lib.lookupFunction<Uint32 Function(), int Function()>(
                'GetCurrentProcessId'),
        getLastError = lib
            .lookupFunction<Uint32 Function(), int Function()>('GetLastError');

  static Kernel32? _instance;

  /// 只在 Windows 上取。
  static Kernel32 get instance =>
      _instance ??= Kernel32._(DynamicLibrary.open('kernel32.dll'));

  final Pointer<Void> Function(Pointer<Utf16>, Pointer<Void>, int)
      loadLibraryExW;
  final int Function(Pointer<Utf16>, Pointer<Utf16>, int)
      getEnvironmentVariableW;
  final int Function(Pointer<Utf16>, Pointer<Utf16>) setEnvironmentVariableW;
  final Pointer<Void> Function(Pointer<Void>, int, Pointer<Utf16>) createMutexW;
  final int Function(Pointer<Void>, int) waitForSingleObject;
  final int Function(Pointer<Void>) releaseMutex;
  final Pointer<Void> Function(
          Pointer<Void>, Pointer<Void>, int, int, int, Pointer<Utf16>)
      createFileMappingW;
  final Pointer<Void> Function(Pointer<Void>, int, int, int, int) mapViewOfFile;
  final int Function() getCurrentProcessId;

  /// 注意：Dart 运行时在两次 FFI 调用之间可能改写线程的 last-error，这里读到的
  /// 值只作诊断参考，不作分支判据。
  final int Function() getLastError;

  /// 装载 [path]（[flags] 见 `kLoad*`）；失败返回 null。模块留在进程里不释放
  /// ——调用方要的正是「先装进进程，之后按名字找到的就是它」。
  Pointer<Void>? loadLibrary(String path, int flags) => using((Arena arena) {
        final Pointer<Void> handle = loadLibraryExW(
            path.toNativeUtf16(allocator: arena), nullptr, flags);
        return handle == nullptr ? null : handle;
      });

  /// 读**进程**环境变量（不是 `Platform.environment` 的快照）；不存在返回 null。
  String? getEnvironment(String name) => using((Arena arena) {
        final Pointer<Utf16> key = name.toNativeUtf16(allocator: arena);
        final int needed = getEnvironmentVariableW(key, nullptr, 0);
        if (needed == 0) return null;
        final Pointer<Uint16> buffer = arena<Uint16>(needed);
        final int written =
            getEnvironmentVariableW(key, buffer.cast<Utf16>(), needed);
        if (written == 0 || written >= needed) return null;
        return buffer.cast<Utf16>().toDartString(length: written);
      });

  /// 写**进程**环境变量；[value] 为 null 删除。返回是否成功。
  bool setEnvironment(String name, String? value) => using((Arena arena) {
        final Pointer<Utf16> key = name.toNativeUtf16(allocator: arena);
        final Pointer<Utf16> v =
            value == null ? nullptr : value.toNativeUtf16(allocator: arena);
        return setEnvironmentVariableW(key, v) != 0;
      });
}
