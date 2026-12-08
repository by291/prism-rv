# Host I/O (`libuv`), User-Mode Networking (`libslirp`), & Device Tree (`libfdt`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `prism-rv`'s hand-rolled POSIX `::poll()` event loop, process-global `HostConsole` signal handlers, `lwIP` + manual DHCP/UDP NAT user-mode networking stack, and manual FDT v17 serializer with `libuv 1.53.0`, `libslirp 4.9.6`, and `libfdt 1.8.1`, while restoring a clean `src/io/` base layer and eliminating all remaining host I/O and networking concurrency races.

**Architecture:**
- **`src/io/io_event_loop.{hpp,cpp}` (`prism_io`):** Move `IoEventLoop` out of `src/machine/` into `src/io/` and back it with a single-threaded `libuv` pImpl (`<uv.h>` strictly `PRIVATE`), exposing `AddSignal`/`RemoveSignal` and `RunOnLoopSync` while keeping `Post()` strictly non-blocking.
- **`src/machine/host_console.{hpp,cpp}` & `src/debug/gdb_stub.cpp`:** Replace process-global `sig_atomic_t` / self-pipe signal plumbing in `HostConsole` with per-instance `IoEventLoop::AddSignal`, preserve raw `termios` `Session` while restoring `O_NONBLOCK` on exit, handle non-pollable stdin (`/dev/null` and regular files), and add `FD_CLOEXEC` to `GdbStub::SetNonBlocking`.
- **`src/net/user_net_backend.{hpp,cpp}` (`prism_net`):** Keep the `UserNetBackend` class name and public API, back it with `libslirp 4.9.6` (`SlirpConfig` v6) event-driven via `IoEventLoop` (`slirp_pollfds_fill_socket`/`poll`, `unregister_poll_socket` -> `RemoveFd`, zero 1 ms idle polling, `RunOnLoopSync` detach barrier), delete `dhcp_server.*`, `udp_nat.*`, `net_packets.hpp`, and retire `lwip` from `vcpkg.json`, `CMakeLists.txt`, and `cmake/vcpkg-ports/lwip/`.
- **`src/loader/fdt_builder.{hpp,cpp}` (`prism_loader`):** Keep `FdtBuilder`'s exact public API and structural depth/root validation while backing serialization with `libfdt`'s Sequential Write API (`fdt_create`, 2× `fdt_resize`, `fdt_finish`, `fdt_check_full`), and mark `CMakeLists.txt`'s `prism_libfdt` fallback include directory `SYSTEM INTERFACE`.

**Tech Stack:** C++20, CMake + Ninja + `vcpkg` manifest mode (`libuv 1.53.0`, `libslirp 4.9.6`, `dtc`/`libfdt 1.8.1`), GoogleTest, `clang-format`, macOS ARM64 (`kqueue`) & Linux ARM64/x86_64 (`epoll`), ASan/UBSan & TSan.

**Spec:** `docs/superpowers/specs/2026-12-08-libuv-libslirp-libfdt-design.md`

---

## Global Constraints

1. **Header hygiene:** `<uv.h>`, `<libslirp.h>`, `<glib.h>`, and `<libfdt.h>` MUST remain strictly `PRIVATE` inside `.cpp` files (never included in any `src/**/*.hpp`).
2. **Code style & readability:**
   - Strictly match `.clang-format` (`clang-format --dry-run --Werror` on every modified/created file).
   - Use **logical blank lines** separating distinct logical blocks (declarations, locking phases, setup, error paths, cleanup).
   - Write **detailed comments** explaining invariants, lock ordering, teardown barriers, and macOS/Linux OS or protocol nuances.
3. **Strict warnings & sanitizers:** Zero warnings under `-Wall -Wextra -Wpedantic -Werror` (`-DPRISM_WARNINGS_AS_ERRORS=ON`), zero ASan/UBSan/TSan issues.
4. **Build & test execution note:** `VCPKG_ROOT` (`/Users/by291/vcpkg`) and loopback TCP/UDP tests (`test_gdb_stub`, `test_net`) require running `cmake` and `ctest --timeout 120` with `BypassSandbox: true`. Always pass `--timeout 120` to `ctest`.
5. **Commit hygiene:** One clean, logically grouped Conventional Commit per task (5 commits total for implementation). Never use `phase*` or `track*` labels in commit messages or code comments. Never touch `tests/system/test_linux_boot.py`.

## Review Focus

- **Task 1 (`libuv` `IoEventLoop`):** Strict single-thread `uv_loop_t` ownership; non-blocking `Post()` lock order; `PollOnce` `uv_update_time()` + timeout timer + empty-loop immediate return; `oneshot` `HasActiveFdWatches()` zero-gap invariant; `UV_DISCONNECT` mapping for EOF and `ERR|HUP`-only watches; thread-safe `Stop()` and clean `~IoEventLoop()` handle close drain (`uv_loop_close == 0`).
- **Task 2 (`HostConsole` & `GdbStub`):** Zero process-global signal state left in `host_console.cpp`; `fcntl(F_GETFL)` restored on `Session` exit; non-pollable stdin (`/dev/null` and regular files) drains cleanly to EOF; `DetachFromEventLoop()` synchronous barrier cannot race with `DetachSelfOnEof()`; `FD_CLOEXEC` set in `gdb_stub.cpp`.
- **Task 3 (`libslirp` `UserNetBackend`):** Zero deprecated `libslirp` calls (`slirp_pollfds_fill_socket`, `register_poll_socket`/`unregister_poll_socket`, `timer_new_opaque`, `SlirpConfig` v6); `unregister_poll_socket` removes `IoEventLoop` watch synchronously before `::close(fd)`; `DetachFromEventLoop()` removes all watches/timers strictly before `slirp_cleanup()`; zero 1 ms idle timer when `timeout_ms == UINT32_MAX`; ephemeral `host_port == 0` preserved across `Reset()`; `SendFrame()` + `DetachFromEventLoop()` TSan-clean; multi-instance safe.
- **Task 4 (`lwip` retirement):** Clean removal of `cmake/vcpkg-ports/lwip/`, `"lwip"` from `vcpkg.json`, and `lwip` lookup from `CMakeLists.txt`; fresh configure & build succeeds with zero `lwip` references left in build/source/tests.
- **Task 5 (`libfdt` `FdtBuilder`):** Public API identical; `depth_`/`saw_root_`/`invalid_` validation retained; 2× `fdt_resize` growth on `-FDT_ERR_NOSPACE` (capped at `16 MiB`); `Finish() const` copies buffer, finishes, resizes to `fdt_totalsize`, and verifies `fdt_check_full == 0`; `prism_libfdt` fallback uses `SYSTEM INTERFACE`; `test_fdt_boot.cpp` updated (`off_mem_rsvmap == 48U`) + 12 KiB growth + `dtc` check.

---

## Task 1: Relocate `IoEventLoop` to `src/io/` and Re-Implement on `libuv 1.53.0`

**Files:**
- Move/Create: `src/io/io_event_loop.hpp` (from `src/machine/io_event_loop.hpp`)
- Move/Create: `src/io/io_event_loop.cpp` (from `src/machine/io_event_loop.cpp`)
- Delete: `src/machine/io_event_loop.hpp`, `src/machine/io_event_loop.cpp`
- Modify: `CMakeLists.txt` (`prism_io` source path + `PRIVATE prism_libuv` + comment)
- Modify: `src/machine/host_console.hpp` (`#include "io/io_event_loop.hpp"`)
- Modify: `src/machine/machine.cpp` (`#include "io/io_event_loop.hpp"`)
- Modify: `src/net/udp_nat.hpp` (`#include "io/io_event_loop.hpp"`)
- Modify: `src/net/user_net_backend.hpp` (`#include "io/io_event_loop.hpp"`)
- Modify: `tests/unit/test_net.cpp` (`#include "io/io_event_loop.hpp"`)
- Modify: `tests/unit/test_machine_components.cpp` (`#include "io/io_event_loop.hpp"`, new `IoEventLoop` tests, fix L928 `wake_count` `WaitUntil`)

**Steps:**

- [ ] **Step 1: Relocate files and update all include paths and `CMakeLists.txt`**
  - Move `src/machine/io_event_loop.{hpp,cpp}` to `src/io/io_event_loop.{hpp,cpp}` (using `git mv` or write + remove).
  - Update the 6 `#include "machine/io_event_loop.hpp"` sites (`src/machine/host_console.hpp`, `src/machine/machine.cpp`, `src/net/udp_nat.hpp`, `src/net/user_net_backend.hpp`, `tests/unit/test_net.cpp`, `tests/unit/test_machine_components.cpp`) to `#include "io/io_event_loop.hpp"`.
  - In `CMakeLists.txt` (`prism_io`, around lines 310-320), change source to `src/io/io_event_loop.cpp`, add `prism_libuv` under `PRIVATE`, and update the target comment to describe the `libuv`-backed host async I/O event loop.

- [ ] **Step 2: Update `src/io/io_event_loop.hpp` with pImpl + signal + sync-barrier API**
  - Preserve all existing public types (`WatchId`, `TimerId`, `kInvalidWatchId`, `kInvalidTimerId`, `PollEvents`, `operator|`, `operator&`, `HasEvent`, `FdCallback`, `TimerCallback`, `TaskCallback`) and all existing public methods on `IoEventLoop`.
  - Add:
    ```cpp
    using SignalId = uint64_t;
    inline constexpr SignalId kInvalidSignalId = 0ULL;
    using SignalCallback = std::function<void(int signum)>;
    ```
    and on `IoEventLoop`:
    ```cpp
    SignalId AddSignal(int signum, SignalCallback cb);
    bool RemoveSignal(SignalId id);
    void RunOnLoopSync(TaskCallback task);
    ```
  - Replace all private POSIX pipe/vector members with `struct Impl; std::unique_ptr<Impl> impl_;` so `<uv.h>` and all `libuv` internals stay strictly inside `src/io/io_event_loop.cpp`.
  - Document concurrency/lifetime invariants cleanly in the file banner and method comments.

- [ ] **Step 3: Write failing unit tests first (TDD RED) in `tests/unit/test_machine_components.cpp`**
  - Add targeted tests for the new `IoEventLoop` capabilities and edge cases:
    1. `IoEventLoopTest.RunOnLoopSyncExecutesOnIoThreadAndSupportsReentrancy`: verifies `RunOnLoopSync` executes on the background loop thread (comparing `std::this_thread::get_id()`), supports nested/re-entrant `RunOnLoopSync` without deadlocking, and executes inline when stopped.
    2. `IoEventLoopTest.SignalWatchDeliversAndRemovesCleanly`: registers a `SIGUSR1` watch on a running `IoEventLoop`, sends `::raise(SIGUSR1)`, waits with `WaitUntil` for callback delivery with `signum == SIGUSR1`, removes the watch via `RemoveSignal`, and verifies `RemoveSignal` returns `true` once and `false` for invalid/already-removed IDs.
    3. `IoEventLoopTest.ConcurrentStopCallsAreSafe`: launches a running loop with an active timer and has two threads call `Stop()` concurrently; verifies clean join with zero races under TSan.
    4. `IoEventLoopTest.PollOnceRespectsDisconnectAndNonZeroTimeout`: verifies pipe EOF triggers `PollEvents::kHangUp` (or `kRead` + `kHangUp`), verifies `PollOnce(50)` returns `0` immediately when no user handles exist, and verifies `PollOnce(20)` on an idle watch returns `0` after timeout rather than hanging.
  - Also harden the preexisting minor timing window at `tests/unit/test_machine_components.cpp:928` (`VirtBoardAsyncIoTest.SharedPoolAttachedAndDrainsCleanlyOnResetAndShutdown`): replace the immediate `EXPECT_GE(wake_count.load(...), 1)` with `EXPECT_TRUE(prism::test::WaitUntil([&]() { return wake_count.load(std::memory_order_acquire) >= 1; }))`.

- [ ] **Step 4: Implement `src/io/io_event_loop.cpp` on `libuv 1.53.0` (TDD GREEN)**
  - Carefully implement every design invariant inside `struct IoEventLoop::Impl`:
    - `uv_loop_t loop_{}` initialized via `uv_loop_init(&impl->loop_)`; `uv_async_t wake_async_{}` initialized via `uv_async_init` (never closed until destructor); `uv_timer_t poll_timeout_timer_{}` initialized via `uv_timer_init` (unref'd or stopped when unused so it never keeps `UV_RUN_DEFAULT` alive unexpectedly).
    - Lifecycle synchronization: `std::mutex lifecycle_mu_`, `std::condition_variable lifecycle_cv_`, `std::thread io_thread_`, `std::atomic<bool> running_{false}`, `bool stopping_ = false`, `std::atomic<std::thread::id> io_thread_id_{}` (or guarded under `lifecycle_mu_` + cached `std::thread::id` set before loop starts and cleared after join — wait: `std::thread::id` may not be lock-free in `std::atomic`, so guard `io_thread_id_` under `task_mu_` or `lifecycle_mu_` to stay 100% portable and TSan-clean!).
    - **Thread-safe `Start()` / `Stop()`:**
      - `Start()`: locks `lifecycle_mu_`, rejects if `running_ || stopping_`, spawns `io_thread_` which sets `io_thread_id_` (under lock before signaling startup ready), runs `uv_run(&loop_, UV_RUN_DEFAULT)` in a loop while `!stop_requested_`, and exits when `stop_requested_` is observed on `wake_async_` (`uv_stop(&loop_)`). `Start()` waits on `lifecycle_cv_` until `io_thread_` has recorded `io_thread_id_` and entered running state so `IsRunning()` and `IsOnIoThread()` are immediately consistent on return.
      - `Stop()`: locks `lifecycle_mu_`. If another thread is already stopping (`stopping_ == true`), waits on `lifecycle_cv_` until `!running_ && !stopping_` and returns. If `!running_`, returns immediately. Otherwise sets `stopping_ = true`, sets `stop_requested_ = true` under `task_mu_`, calls `uv_async_send(&wake_async_)`, releases `lifecycle_mu_`, joins `io_thread_`, re-acquires `lifecycle_mu_`, clears `running_ = false`, `stopping_ = false`, `stop_requested_ = false`, `io_thread_id_ = {}`, and notifies `lifecycle_cv_`.
    - **Non-blocking `Post(TaskCallback)`:** locks `task_mu_`, pushes `task` into `pending_tasks_`, unlocks `task_mu_`, calls `uv_async_send(&wake_async_)`. Never blocks.
    - **`RunOnLoopSync(TaskCallback)`:**
      - Checks if caller is on `io_thread_id_` or `!running_`: if so, executes `task()` directly inline.
      - Otherwise, creates a stack-allocated `SyncOp { TaskCallback fn; std::mutex mu; std::condition_variable cv; bool done = false; }`, enqueues a wrapper onto `sync_ops_` (or `pending_tasks_`) under `task_mu_` (carefully re-checking `running_` while holding `lifecycle_mu_` or draining remaining `pending_tasks_` before `io_thread_` exits so a concurrent `Stop()` can NEVER strand a waiter!), calls `uv_async_send(&wake_async_)`, and waits on `op.cv` until `op.done`.
      - **Crucial race guard:** On `io_thread_` shutdown, drain ALL remaining `pending_tasks_` and `sync_ops_` after observing `stop_requested_` and right before exiting (while preventing new `RunOnLoopSync` waiters once `stop_requested_` is set, falling back to inline execution only after `io_thread_` has joined!). Specifically: if `RunOnLoopSync` checks `lifecycle_mu_` and sees `stopping_`, wait on `lifecycle_cv_` until `!stopping_ && !running_` and then run inline; while `running_ && !stopping_`, increment an `in_flight_sync_calls_` counter under `lifecycle_mu_` (or hold `sync_enqueue_mu_` synced with `Stop()`), enqueue, `uv_async_send`, wait, and decrement so `Stop()` drains all enqueued sync ops before `io_thread_` exits! That guarantees zero deadlock and zero lost wakeups.
    - **Handle wrappers (`PollWatch`, `TimerWatch`, `SignalWatch`):**
      - Heap-allocated (`new` / freed inside `uv_close`'s `close_cb`) because `uv_close` invokes `close_cb` asynchronously on the next loop turn.
      - Track `std::unordered_map<WatchId, PollWatch*> watches_`, `timers_`, `signals_`, plus `std::atomic<size_t> active_fd_watches_{0}`.
      - `PollEvents` <-> `uv_poll_event` conversion:
        - `kRead` -> `UV_READABLE | UV_DISCONNECT`
        - `kWrite` -> `UV_WRITABLE`
        - `kError` or `kHangUp` -> `UV_DISCONNECT`
        - Callback: `if (status < 0) revents |= kError;` `if (events & UV_READABLE) revents |= kRead;` `if (events & UV_WRITABLE) revents |= kWrite;` `if (events & UV_DISCONNECT) revents |= kHangUp;`
      - `AddFd`: reject `fd < 0 || !cb`. Inside loop thread: allocate `PollWatch`, `uv_poll_init(&loop_, &w->handle, fd)`. If `uv_poll_init` fails (e.g., `/dev/null` or regular file), delete `w` and return `kInvalidWatchId`. If `interest != kNone`, call `uv_poll_start(&w->handle, mask, OnPoll)` (if that fails, `uv_close` with deleter and return `kInvalidWatchId`), mark `w->armed = true`, increment `active_fd_watches_`.
      - `oneshot` callback invariant: before calling `cb`, if `w->oneshot`, call `uv_poll_stop(&w->handle)`, set `w->armed = false`, and set `w->in_oneshot_callback = true` (do NOT decrement `active_fd_watches_` yet!). Record a `uint64_t rearm_gen = w->rearm_gen` and a local `bool* destroyed_flag` (or `w->alive` token / check map lookup by `WatchId`!). After `cb` returns, check if `w` is still in `watches_` (not removed by `cb`): if still present, clear `w->in_oneshot_callback = false`; if `!w->armed` (i.e. `cb` did not re-arm it via `UpdateFd`), decrement `active_fd_watches_`. Note: if `RemoveFd` is called inside `cb` while `in_oneshot_callback == true`, `RemoveFd` decrements `active_fd_watches_` once so the count stays exact! And if `UpdateFd` re-arms `w` while `in_oneshot_callback == true`, `active_fd_watches_` stays unchanged (still counted as 1) and `w->armed` becomes `true`. Trace all 3 branches carefully and comment them explicitly!
      - `UpdateFd`: if `interest == kNone`, stop handle and decrement `active_fd_watches_` if previously armed (and not in `oneshot` callback? No, if `in_oneshot_callback`, decrement when transitioning to disarmed or let post-callback handle it cleanly). If `interest != kNone`, call `uv_poll_start` and increment `active_fd_watches_` only if it wasn't already counted as active (`!w->counted_active`). Using a single explicit boolean `bool counted_active = false;` on `PollWatch` makes `active_fd_watches_` 100% bug-proof across every combination of `AddFd`, `UpdateFd`, `RemoveFd`, and `oneshot` callbacks!
      - `AddTimer`: reject `!cb`. Clamp `interval < 0` to `0`. Call `uv_update_time(&loop_)` before `uv_timer_start` so newly added timers when `!running_` measure from current monotonic time. For one-shot timers (`!repeating`), erase from `timers_` and `uv_close` immediately when firing (copying `TimerCallback cb = std::move(t->cb)` first so re-entrant `RemoveTimer` is a safe no-op).
      - `AddSignal`: reject `signum <= 0 || !cb`. `uv_signal_init` + `uv_signal_start`. `RemoveSignal`: `uv_signal_stop` + `uv_close` + erase from `signals_`.
      - `PollOnce(int timeout_ms)`:
        - Return `0` if `IsRunning()`.
        - Call `uv_update_time(&loop_)`.
        - Reset `iteration_dispatched_ = 0U`.
        - Drain `pending_tasks_` first (counting each task in `iteration_dispatched_`). If any tasks were drained or `timeout_ms == 0`, call `uv_run(&loop_, UV_RUN_NOWAIT)` and return `iteration_dispatched_`.
        - Check whether any active user handles exist (`!watches_.empty() || !timers_.empty() || !signals_.empty()` — specifically whether any handle is active/ref'd or closing). If no user handles exist, call `uv_run(&loop_, UV_RUN_NOWAIT)` to finish any pending `uv_close` callbacks and return `iteration_dispatched_` immediately without sleeping!
        - If `timeout_ms > 0`: arm `poll_timeout_timer_` with `uv_timer_start(&poll_timeout_timer_, OnPollTimeout, static_cast<uint64_t>(timeout_ms), 0ULL)`, run `uv_run(&loop_, UV_RUN_ONCE)`, then `uv_timer_stop(&poll_timeout_timer_)`, and drain any tasks posted by callbacks during that turn (`uv_run(&loop_, UV_RUN_NOWAIT)` if tasks remain).
        - If `timeout_ms < 0`: run `uv_run(&loop_, UV_RUN_ONCE)`.
        - Note on `uv_ref`/`uv_unref`: `wake_async_` MUST be `uv_unref`'d while stopped (or only `uv_ref`'d during `ThreadMain()`) so `UV_RUN_ONCE` in `PollOnce()` does not stay artificially alive when no user handles exist, while `ThreadMain()` keeps `wake_async_` `uv_ref`'d so `uv_run(&loop_, UV_RUN_DEFAULT)` blocks cleanly waiting for `Post`/`AddFd`/`Stop` even when zero user handles are registered!
      - `~IoEventLoop()`: call `Stop()`, close all remaining `watches_`, `timers_`, `signals_`, `poll_timeout_timer_`, and `wake_async_` via `uv_close`, loop `uv_run(&loop_, UV_RUN_DEFAULT)` until all close callbacks have run and freed heap handles, then call `uv_loop_close(&loop_)`.

- [ ] **Step 5: Build and verify across `default`, `asan-ubsan`, and `tsan`**
  - Run `clang-format --dry-run --Werror` on all modified/created files.
  - Configure and build `default` (`-DPRISM_WARNINGS_AS_ERRORS=ON`), `asan-ubsan`, and `tsan` (`BypassSandbox: true`).
  - Run `ctest --preset default --output-on-failure --timeout 120 -R "IoEventLoopTest|HostConsoleTest|VirtBoardAsyncIoTest|NetTest"` and then full `default` and `tsan` suites (`BypassSandbox: true`).

- [ ] **Step 6: Commit**
  - Stage only Task 1 files and commit:
    ```bash
    git commit -m "refactor(io): move IoEventLoop to src/io and back it with libuv"
    ```

---

## Task 2: Migrate `HostConsole` Signals onto `IoEventLoop` and Add `GdbStub` `FD_CLOEXEC`

**Files:**
- Modify: `src/machine/host_console.hpp`
- Modify: `src/machine/host_console.cpp`
- Modify: `src/debug/gdb_stub.cpp`
- Modify: `tests/unit/test_machine_components.cpp`

**Steps:**

- [ ] **Step 1: Write failing regression tests first (TDD RED) in `tests/unit/test_machine_components.cpp`**
  - Add targeted tests in `HostConsoleTest`:
    1. `HostConsoleTest.RegularFileAndDevNullStdinDrainToEofCleanly`: creates a temp regular file containing `"hi\n"` and attaches `HostConsole` to a running `IoEventLoop`, verifying all bytes arrive via `on_rx_byte` and `on_eof_notify` fires with `CanPollStdin() == false`; also opens `/dev/null` and attaches `HostConsole`, verifying immediate clean EOF notification without crashing or hanging.
    2. `HostConsoleTest.SessionRestoresOriginalStdinStatusFlags`: opens a pipe (or socketpair/pty if available, or tests `Session` + `AttachToEventLoop` on a non-blocking-modified fd — specifically tests that if `stdin_fd` starts without `O_NONBLOCK` and `HostConsole` attaches/detaches, or if `Session` saves/restores `fcntl(F_GETFL)`, `O_NONBLOCK` is not leaked after `Session` exits; note: for a non-TTY pipe, also verify `Session` restores `O_NONBLOCK` when `AttachToEventLoop` (`uv_poll_init`) flipped `O_NONBLOCK` on `stdin_fd`!). Wait — check that detail! `uv_poll_init` sets `O_NONBLOCK` on ANY fd (TTY or pipe). Saving & restoring `fcntl(stdin_fd_, F_GETFL, 0)` in `Session::Impl` whenever `enable_stdin_ && stdin_fd_ >= 0` (not only when `isatty()`) restores `O_NONBLOCK` for both TTYs AND pipes in unit tests! Let's ensure `Session::Impl` saves `orig_fl_ = ::fcntl(stdin_fd_, F_GETFL, 0)` whenever `enable_stdin_ && stdin_fd_ >= 0` and restores it in `~Impl()`.
    3. `HostConsoleTest.ConcurrentDetachAndEofAreRaceFree`: runs a tight loop (e.g., 30 iterations) creating a pipe, attaching `HostConsole` to a running `IoEventLoop`, closing the pipe write end from one thread while calling `DetachFromEventLoop()` from another, then destroying `HostConsole` immediately — proving zero UAF/data races under ASan and TSan.
    4. `HostConsoleTest.SignalWatchesDeliverSigwinchWhenAttached`: verifies `HostConsole` cleans up signal watches cleanly and delivers `SIGINT` via `IoEventLoop` without touching any process-global `sig_atomic_t` (note: since `TtyActive()` is false for a pipe in headless unit tests, verify `BeginSession()` / `ResetRunState()` / `TriggerInterruptForTest()` plus, if we want to test `SIGWINCH`/`SIGINT` on `HostConsole` directly, verify `openpty()` if available or test `IoEventLoop::AddSignal` + `HostConsole` attach/detach lifecycle cleanly).

- [ ] **Step 2: Update `src/machine/host_console.hpp` and `src/machine/host_console.cpp` (TDD GREEN)**
  - In `src/machine/host_console.hpp`:
    - Update comments (remove references to `SIGWINCH` self-pipe and global `SIGINT` handler; describe `IoEventLoop::AddSignal` integration).
    - Replace `winch_watch_id_` and `winch_read_fd_` with:
      ```cpp
      std::mutex attach_mu_;
      IoEventLoop* attached_loop_ = nullptr;
      WatchId watch_id_ = kInvalidWatchId;
      SignalId sigint_signal_id_ = kInvalidSignalId;
      SignalId winch_signal_id_ = kInvalidSignalId;
      bool detached_ = true;
      bool eof_notified_ = false;
      ```
    - Add `std::atomic<bool> sigint_received_{false};` (and keep `test_sigint_` or unify them cleanly via `sigint_received_`).
  - In `src/machine/host_console.cpp`:
    - Delete ALL process-global signal state and helpers: `g_os_sigint_received`, `g_winch_write_fd`, `HandleSigint`, `HandleSigwinch`, `ConfigureNonBlockingCloexec`, `DrainPipeNonBlocking`, and all `winch_pipe` code.
    - In `HostConsole::Session::Impl`:
      - Keep `tcgetattr` / `tcsetattr` raw mode setup (`~(ICANON | ECHO | ISIG)`, `~IXON`, preserving `OPOST`) when `enable_stdin_ && ::isatty(stdin_fd_) == 1`.
      - Also save `orig_fl_ = ::fcntl(stdin_fd_, F_GETFL, 0)` whenever `enable_stdin_ && stdin_fd_ >= 0`, and restore `::fcntl(stdin_fd_, F_SETFL, orig_fl_)` in `~Impl()` so `uv_poll_init`'s `O_NONBLOCK` never leaks back to the host shell or parent process.
    - In `AttachToEventLoop(IoEventLoop& loop, ...)`:
      - First detach any previous attachment cleanly.
      - Validate `stdin_fd_ >= 0 && ::fcntl(stdin_fd_, F_GETFD) >= 0`; if invalid/closed, mark `stdin_eof_` and invoke `on_eof_notify` immediately.
      - Under `attach_mu_`, record `attached_loop_ = &loop; detached_ = false; eof_notified_ = false;` (release lock before calling `loop.AddSignal`/`loop.AddFd`).
      - If `TtyActive()`:
        - Register `SIGINT` via `loop.AddSignal(SIGINT, ...)` which sets `sigint_received_.store(true, std::memory_order_release)` and calls `on_eof_notify` (if set) so parked WFI harts wake immediately.
        - If `on_resize` is provided, register `SIGWINCH` via `loop.AddSignal(SIGWINCH, ...)` which queries `QueryTerminalSize(cols, rows)` and forwards to `on_resize(cols, rows)`.
      - For `stdin_fd_`: check `::fstat(stdin_fd_, &st)`.
        - If `!S_ISREG(st.st_mode)`: attempt `loop.AddFd(stdin_fd_, PollEvents::kRead, ...)`.
        - If `S_ISREG(st.st_mode)` OR `AddFd` returned `kInvalidWatchId` (e.g., `/dev/null` on macOS `kqueue` or Linux `epoll`): schedule a `loop.Post(...)` chunk-drain helper that reads up to 64 bytes per posted step (checking `!detached_` under `attach_mu_` before touching `this` state) into `ProcessInputBytes` and re-posts while more bytes remain, calling `DetachSelfOnEof` once `::read` returns `0` or an unrecoverable error (or `exit_requested`).
      - Note on `DetachFromEventLoop()`:
        - Acquire `attach_mu_`, copy out `loop = attached_loop_`, `watch = watch_id_`, `sigint = sigint_signal_id_`, `winch = winch_signal_id_`, mark `detached_ = true`, clear `watch_id_ = kInvalidWatchId`, `sigint_signal_id_ = kInvalidSignalId`, `winch_signal_id_ = kInvalidSignalId`, `attached_loop_ = nullptr`, then release `attach_mu_`.
        - If `loop != nullptr`: remove `watch`, `sigint`, `winch` (if valid), AND ALWAYS call `loop->RunOnLoopSync([]() {})` as a final synchronous barrier so any in-flight `DetachSelfOnEof()` or posted regular-file drain task has strictly completed before `DetachFromEventLoop()` returns!
      - Note on `DetachSelfOnEof()`:
        - Runs on the loop thread; under `attach_mu_`, checks if already `detached_` or `eof_notified_`, marks `eof_notified_ = true` and `stdin_eof_.store(true, ...)`, steals `watch_id_` and `winch_signal_id_` (leaving `sigint_signal_id_` active until `DetachFromEventLoop()`), unlocks `attach_mu_`, removes those two handles on `loop`, and invokes `on_eof_notify`.

- [ ] **Step 3: Add `FD_CLOEXEC` to `src/debug/gdb_stub.cpp`**
  - In `src/debug/gdb_stub.cpp:71-77`, update `SetNonBlocking(int fd)` (or add `FD_CLOEXEC` inside it and update its comment/name `ConfigureNonBlockingCloexec` or keep `SetNonBlocking` setting both `O_NONBLOCK` and `FD_CLOEXEC` with a clear comment):
    ```cpp
    bool SetNonBlocking(int fd) noexcept {
      const int fd_flags = ::fcntl(fd, F_GETFD, 0);
      if (fd_flags >= 0) {
        (void)::fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC);
      }

      const int flags = ::fcntl(fd, F_GETFL, 0);
      if (flags < 0) {
        return false;
      }

      return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
    }
    ```
  - Verify `SetNonBlocking` is called on both the listening socket and accepted client sockets in `src/debug/gdb_stub.cpp`.

- [ ] **Step 4: Build and verify across `default`, `asan-ubsan`, and `tsan`**
  - Run `clang-format --dry-run --Werror` on all modified files.
  - Build and run `HostConsoleTest|GdbStubTest|IoEventLoopTest` across `default`, `asan-ubsan`, and `tsan` (`BypassSandbox: true`, `--timeout 120`).

- [ ] **Step 5: Commit**
  - Stage only Task 2 files and commit:
    ```bash
    git commit -m "refactor(console): migrate HostConsole signals to IoEventLoop and add GdbStub FD_CLOEXEC"
    ```

---

## Task 3: Replace `lwIP` User-Mode Networking Stack with `libslirp 4.9.6`

**Files:**
- Modify: `src/net/net_config.hpp` (remove `dns_upstream_ip`, `dns_upstream_port`, `ResolveHostDnsServer`)
- Modify: `src/net/net_config.cpp` (remove `ResolveHostDnsServer` implementation)
- Modify: `src/net/user_net_backend.hpp` (pImpl `SlirpState`, remove `DhcpServer`/`UdpNatProxy`/`lwIP` members & comments)
- Modify: `src/net/user_net_backend.cpp` (complete `libslirp 4.9.6` event-driven implementation)
- Delete: `src/net/dhcp_server.hpp`, `src/net/dhcp_server.cpp`, `src/net/udp_nat.hpp`, `src/net/udp_nat.cpp`, `src/net/net_packets.hpp`
- Modify: `src/devices/net_backend.hpp` (update comment from `lwIP` to `libslirp`)
- Modify: `CMakeLists.txt` (update `prism_net` sources & link `PkgConfig::SLIRP` `PRIVATE` instead of `lwip::lwip`)
- Modify: `tests/unit/test_net.cpp` (inline packet builders, drop `ResolveHostDnsServer` assertions, end-to-end `UserNetBackend` DHCP + UDP NAT loopback + adapted ARP/ICMP/TCP/hostfwd/Reset + concurrent `SendFrame`/`DetachFromEventLoop` TSan stress test + multi-instance test)

**Steps:**

- [ ] **Step 1: Clean up `src/net/net_config.{hpp,cpp}`, `src/devices/net_backend.hpp`, delete retired `src/net/` files, and wire `PkgConfig::SLIRP` in `CMakeLists.txt`**
  - Remove `dns_upstream_ip`, `dns_upstream_port`, and `ResolveHostDnsServer` from `src/net/net_config.{hpp,cpp}`. Keep `MakeIpv4`, `ParseIpv4`, `FormatIpv4`, `HostFwdRule`, `UserNetConfig`, `ParseHostFwdRule`, `ParseNetOption` unchanged.
  - Delete `src/net/dhcp_server.{hpp,cpp}`, `src/net/udp_nat.{hpp,cpp}`, and `src/net/net_packets.hpp`.
  - Update `src/devices/net_backend.hpp:9` comment from `lwIP` to `libslirp`.
  - In `CMakeLists.txt` (`prism_net`, lines 321-336), update comment, set sources to `src/net/net_config.cpp` and `src/net/user_net_backend.cpp`, and replace `lwip::lwip` with `PkgConfig::SLIRP` under `PRIVATE`. (Do NOT remove `find_package(lwip)` / `vcpkg.json` / `cmake/vcpkg-ports/lwip/` yet — that is Task 4 so each commit is cleanly scoped.)

- [ ] **Step 2: Rewrite `src/net/user_net_backend.hpp` and `src/net/user_net_backend.cpp` on `libslirp 4.9.6`**
  - In `src/net/user_net_backend.hpp`:
    - Keep the exact public class name `UserNetBackend final : public NetBackend` and public API: `kMaxPendingTxFrames = 256U`, `Create(const UserNetConfig&)`, `~UserNetBackend()`, `AttachToEventLoop(IoEventLoop&)`, `DetachFromEventLoop()`, `BoundHostFwdPorts() const`, `SetRxCallback`, `SendFrame`, `Reset`.
    - Hide all `libslirp` types (`Slirp*`, `SlirpCb`, poll entries, active `WatchId` map, explicit slirp timers, hostfwd port capture state) inside `struct Impl;` (`std::unique_ptr<Impl> impl_;`). Never include `<libslirp.h>` in the header.
    - Guard TX queue and attachment state cleanly under `tx_mu_` (`pending_tx_frames_`, `tx_drain_scheduled_`, `accepting_tx_`, `io_loop_`) and `rx_cb_mu_` (`rx_cb_`).
  - In `src/net/user_net_backend.cpp`:
    - Include `<slirp/libslirp.h>` (check `pkg-config --cflags slirp` — in vcpkg `slirp.pc` sets `-I.../include/slirp` so `<libslirp.h>` works; verify with `pkg-config` or `libslirp.h` include path).
    - Build `SlirpConfig cfg{}` with `cfg.version = 6U;` (`SLIRP_CONFIG_VERSION_MAX`), `cfg.in_enabled = true`, `cfg.in6_enabled = false`, `cfg.restricted = 0`, `cfg.disable_host_loopback = false`, `cfg.enable_emu = false`, `cfg.disable_dns = false`, `cfg.disable_dhcp = false`, `cfg.if_mtu = 0`, `cfg.if_mru = 0`, and network-byte-order `in_addr`s (`htonl(cfg_.gateway_ip & cfg_.netmask)`, `htonl(cfg_.netmask)`, `htonl(cfg_.gateway_ip)`, `htonl(cfg_.guest_ip)`, `htonl(cfg_.dns_ip)`).
    - Validate `UserNetConfig` upfront in `Create()`:
      - Non-zero `netmask`, valid `gateway_ip` / `guest_ip` / `dns_ip` in subnet, valid `hostfwd_rules` (`protocol == "tcp"`, valid IPv4 `bind_addr` and `guest_ip`, `guest_port != 0`).
    - Implement `SlirpCb` v6 callbacks (ZERO deprecated fields/functions):
      - `send_packet`: copies `rx_cb_` under `rx_cb_mu_`, invokes it if non-null, always returns `static_cast<slirp_ssize_t>(len)`.
      - `guest_error`: safe no-op (logs at debug or ignores cleanly without throwing).
      - `clock_get_ns`: `std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()`.
      - `timer_new = nullptr;` (use `timer_new_opaque` instead!).
      - `timer_new_opaque`, `timer_mod`, `timer_free`: maintain a `SlirpTimer` struct owning `{SlirpTimerId id; void* cb_opaque; TimerId io_timer_id = kInvalidTimerId; int64_t expire_time_ms = -1; bool active = false;}` tracked in `impl_->slirp_timers`. When `timer_mod` is called with `expire_time` (absolute ms on `clock_get_ns() / 1'000'000`), cancel previous `io_timer_id`, compute `delay_ms = std::max<int64_t>(0, expire_time - now_ms)`, and if attached to `io_loop_`, register a one-shot `IoEventLoop` timer that calls `slirp_handle_timer(slirp_, t->id, t->cb_opaque)` followed by `SyncSlirpPollState()`. Also arm pending active `slirp_timers` in `AttachToEventLoop()` and cancel their `io_timer_id` in `DetachAllHandlesOnIoThread()`.
      - `init_completed`: captures `impl_->slirp = slirp`.
      - `register_poll_socket`: if `impl_->capturing_hostfwd` is true, records `impl_->captured_hostfwd_fd = fd`.
      - `unregister_poll_socket`: if `io_loop_ != nullptr` and `fd` is in `active_watches_`, immediately calls `io_loop_->RemoveFd(watch_id)` and erases `fd` from `active_watches_` **before** `libslirp` calls `::close(fd)`. Also clears `poll_entries_` entry if needed so stale fds are never re-polled.
      - `notify`: if `io_loop_ != nullptr`, posts a `SyncSlirpPollState()` kick (guarded by `sync_kick_scheduled_` or safe inline check when on I/O thread).
    - **Ephemeral `host_port == 0` capture & `Reset()`:**
      - Helper `RegisterHostFwdRules(bool capture_initial_ports)`: for each rule `i`, parse `host_addr` and `guest_addr` via `::inet_pton`, select `uint16_t port = capture_initial_ports ? rule.host_port : bound_hostfwd_ports_[i]`. Arm `capturing_hostfwd = true; captured_hostfwd_fd = SLIRP_INVALID_SOCKET;`, call `slirp_add_hostfwd(slirp, /*is_udp=*/0, host_addr, static_cast<int>(port), guest_addr, static_cast<int>(rule.guest_port))`, disarm `capturing_hostfwd = false`. On failure (`< 0`), return `Status::Error(...)`. If `capture_initial_ports`: if `rule.host_port == 0`, query `::getsockname(captured_hostfwd_fd, ...)` to extract the OS-assigned `ntohs(sin.sin_port)` (failing cleanly if `captured_hostfwd_fd == SLIRP_INVALID_SOCKET` or `getsockname` fails) and store in `bound_hostfwd_ports_`; else store `rule.host_port`.
      - In `Reset()` (caller guarantees `IoEventLoop` is stopped): ensure handles are detached (`DetachFromEventLoop()` if still attached), clear `pending_tx_frames_` under `tx_mu_`, call `slirp_cleanup(impl_->slirp); impl_->slirp = nullptr;`, recreate `slirp_new(...)`, and re-register all rules using `bound_hostfwd_ports_` (`capture_initial_ports = false`) so listening ports stay pinned across warm reboots.
    - **Event-driven `SyncSlirpPollState()` (zero 1 ms polling):**
      - Must run strictly on the I/O thread (or inline when `!io_loop_->IsRunning()`).
      - Guard against re-entrancy (`if (in_sync_poll_state_) { resync_requested_ = true; return; }`) because `slirp_pollfds_poll` or callbacks can trigger `notify()` / `unregister_poll_socket()`.
      - Clear `poll_entries_`, set `uint32_t timeout_ms = UINT32_MAX;`, call `slirp_pollfds_fill_socket(slirp, &timeout_ms, OnAddPollSocket, this)`.
      - Map `SLIRP_POLL_IN -> PollEvents::kRead`, `SLIRP_POLL_OUT -> PollEvents::kWrite`, `SLIRP_POLL_ERR -> PollEvents::kError`, `SLIRP_POLL_HUP -> PollEvents::kHangUp`, `SLIRP_POLL_PRI -> PollEvents::kRead` (fallback `PollEvents::kHangUp` if `events != 0` produced `kNone`).
      - Reconcile `active_watches_` (`unordered_map<int, ActiveWatch>`) against `poll_entries_`:
        1. Remove watches whose `fd` is no longer in `poll_entries_` via `io_loop_->RemoveFd(w.watch_id)`.
        2. For each entry in `poll_entries_`: if `fd` is already in `active_watches_`, update `poll_idx` and call `io_loop_->UpdateFd` only if `interest` changed; otherwise call `io_loop_->AddFd(fd, interest, [this, fd](int, PollEvents revents) { OnSlirpFdReady(fd, revents); })`.
      - Reconcile `slirp_timeout_timer_id_`:
        - Remove existing `slirp_timeout_timer_id_` if active.
        - If `timeout_ms != UINT32_MAX`: arm one-shot `io_loop_->AddTimer(std::chrono::milliseconds(timeout_ms), /*repeating=*/false, [this]() { OnSlirpTimeout(); })`.
        - If `timeout_ms == UINT32_MAX`: leave `slirp_timeout_timer_id_ = kInvalidTimerId` (zero idle wakeups!).
      - In `OnSlirpFdReady(int fd, PollEvents revents)`:
        - Map `revents` back to `SLIRP_POLL_IN | SLIRP_POLL_OUT | SLIRP_POLL_ERR | SLIRP_POLL_HUP`.
        - Store in `poll_entries_[it->second.poll_idx].revents`, call `slirp_pollfds_poll(slirp, 0, OnGetRevents, this)`, then `SyncSlirpPollState()`.
      - In `OnSlirpTimeout()`:
        - Clear `slirp_timeout_timer_id_ = kInvalidTimerId`, zero all `poll_entries_[i].revents`, call `slirp_pollfds_poll(slirp, 0, OnGetRevents, this)`, then `SyncSlirpPollState()`.
    - **Race-free `SendFrame()`, `AttachToEventLoop()`, `DetachFromEventLoop()`, and `~UserNetBackend()`:**
      - `SendFrame()`: ignore `< 14` byte frames; lock `tx_mu_`, if `!accepting_tx_ || io_loop_ == nullptr`, return immediately. If `pending_tx_frames_.size() >= kMaxPendingTxFrames`, drop frame (TCP retransmits) and return. Push copy of frame; if `!tx_drain_scheduled_`, set `tx_drain_scheduled_ = true` and call `io_loop_->Post([this]() { DrainPendingTxFrames(); })` (note: `IoEventLoop::Post` is strictly non-blocking so calling it under `tx_mu_` guarantees `DetachFromEventLoop()` cannot observe a null/freed `io_loop_` after `tx_mu_` is released, and lock order is always `VirtioMmioDevice::mu_` -> `tx_mu_` -> `IoEventLoop::task_mu_`, never reversed!).
      - `DrainPendingTxFrames()`: swap `pending_tx_frames_` to local vector and set `tx_drain_scheduled_ = false` under `tx_mu_` (also check `accepting_tx_`; if false, drop and return). Feed each frame to `slirp_input(slirp, frame.data(), static_cast<int>(frame.size()))`, then call `SyncSlirpPollState()`.
      - `AttachToEventLoop(IoEventLoop& io_loop)`: detach any previous loop; under `tx_mu_`, set `io_loop_ = &io_loop; accepting_tx_ = true;`; invoke `io_loop.RunOnLoopSync([this]() { SyncSlirpPollState(); ArmPendingSlirpTimers(); })`.
      - `DetachFromEventLoop()`: under `tx_mu_`, grab `IoEventLoop* loop = io_loop_;` and set `accepting_tx_ = false;` (no new `Post` can occur). Release `tx_mu_`. If `loop != nullptr`: call `loop->RunOnLoopSync([this]() { DetachAllHandlesOnIoThread(); })` which removes ALL `active_watches_`, `slirp_timeout_timer_id_`, and active `slirp_timers` on the loop thread and clears `poll_entries_`. Then under `tx_mu_`, set `io_loop_ = nullptr; tx_drain_scheduled_ = false; pending_tx_frames_.clear();`.
      - `~UserNetBackend()`: call `DetachFromEventLoop()` strictly BEFORE `slirp_cleanup(impl_->slirp)` so every `uv_poll_t` is closed before `libslirp` closes sockets!

- [ ] **Step 3: Update `tests/unit/test_net.cpp` for `libslirp` + add concurrency & multi-instance tests**
  - Remove `#include "net/dhcp_server.hpp"`, `#include "net/net_packets.hpp"`, `#include "net/udp_nat.hpp"`.
  - Inline minimal Ethernet / ARP / IPv4 / UDP / ICMP / TCP test packet builders and checksum helpers in an anonymous namespace inside `tests/unit/test_net.cpp`.
  - Update `NetTest.HostFwdAndNetOptionParser`: keep all `ParseHostFwdRule` and `ParseNetOption` checks; remove retired `ResolveHostDnsServer` assertions.
  - Replace `DhcpServerAssignsGuestLease` with `UserNetDhcpAssignsGuestLease`: drives a real `UserNetBackend` over `IoEventLoop` with DHCP DISCOVER -> OFFER -> REQUEST -> ACK and verifies offered/acked IP `10.0.2.15`, subnet mask `255.255.255.0`, router `10.0.2.2`, and DNS `10.0.2.3`.
  - Replace `UdpNatForwardsDnsAndLoopbackDatagrams` with `UserNetUdpNatForwardsLoopbackDatagrams`: binds a local UDP echo server on `127.0.0.1:<port>`, sends a guest UDP datagram from `10.0.2.15:45001` to `10.0.2.2:<port>` through `UserNetBackend`, verifies the echo server receives it and the reply arrives back as an Ethernet/IPv4/UDP frame to `10.0.2.15:45001`.
  - Adapt `UserNetArpIcmpTcpOutboundBackpressureHostFwdAndReset`:
    - Allow `10.0.2.3` ARP reply MAC `52:55:0a:00:02:03` (matching `libslirp`'s per-virtual-IP MAC convention `52:55:<ip>`).
    - Allow Ethernet frame padding (`>=` expected length instead of exact unpadded length where `libslirp` pads to 60 bytes).
    - Rename `lwip_port` local variable to `slirp_port`.
    - After `Reset()`, when the host connects to the preserved `hostfwd` port, answer `libslirp`'s ARP Who-Has `10.0.2.15` (or send a gratuitous ARP / ARP reply from guest `10.0.2.15`) so the fresh `Slirp*` instance delivers the queued inbound `SYN` cleanly.
  - Add `NetTest.ConcurrentSendFrameAndDetachAreRaceFree`: spins up a running `IoEventLoop` + `UserNetBackend`, blasts guest frames from a worker thread via `SendFrame()` while another thread repeatedly calls `DetachFromEventLoop()` / `AttachToEventLoop()` / `DetachFromEventLoop()`, proving zero races under TSan and zero crashes under ASan.
  - Add `NetTest.MultipleConcurrentUserNetInstancesCoexist`: instantiates two `UserNetBackend` instances simultaneously (impossible under `lwIP`'s global singleton) and verifies both answer ARP cleanly without interfering.

- [ ] **Step 4: Build and verify across `default`, `asan-ubsan`, and `tsan`**
  - Run `clang-format --dry-run --Werror` on all modified files.
  - Build and run `NetTest` + full suite across `default`, `asan-ubsan`, and `tsan` (`BypassSandbox: true`, `--timeout 120`).

- [ ] **Step 5: Commit**
  - Stage only Task 3 files (including deleted `src/net/dhcp_server.*`, `src/net/udp_nat.*`, `src/net/net_packets.hpp`) and commit:
    ```bash
    git commit -m "refactor(net): replace lwIP user-mode stack with libslirp"
    ```

---

## Task 4: Retire `lwip` Port, Manifest Entry, and CMake Lookup

**Files:**
- Delete: `cmake/vcpkg-ports/lwip/` (entire directory: `CMakeLists.txt`, `arch/cc.h`, `lwip-config.cmake.in`, `lwipopts.h`, `portfile.cmake`, `sys_arch.c`, `transparent-proxy.patch`, `vcpkg.json`)
- Modify: `vcpkg.json` (remove `"lwip"`)
- Modify: `CMakeLists.txt` (remove `find_package(lwip CONFIG REQUIRED)` and `lwip::lwip` from the target verification loop)

**Steps:**

- [ ] **Step 1: Delete `cmake/vcpkg-ports/lwip/` and remove `lwip` from `vcpkg.json` and `CMakeLists.txt`**
  - Remove `cmake/vcpkg-ports/lwip/` completely.
  - Remove `"lwip",` from `vcpkg.json`.
  - Remove `find_package(lwip CONFIG REQUIRED)` (line 19) and `lwip::lwip` (line 61) from `CMakeLists.txt`.
  - Verify `grep -rn "lwip" src/ tests/ CMakeLists.txt vcpkg.json cmake/` returns zero matches.

- [ ] **Step 2: Reconfigure and verify `default`, `asan-ubsan`, and `tsan`**
  - Run `cmake --preset default -DPRISM_WARNINGS_AS_ERRORS=ON && cmake --build --preset default --parallel` (`BypassSandbox: true`).
  - Run `ctest --preset default --output-on-failure --timeout 120 -j 8` (`BypassSandbox: true`).

- [ ] **Step 3: Commit**
  - Stage only Task 4 changes and commit:
    ```bash
    git commit -m "build(vcpkg): remove retired lwip port and manifest dependency"
    ```

---

## Task 5: Re-Implement `FdtBuilder` on `libfdt 1.8.1` Sequential Write API

**Files:**
- Modify: `CMakeLists.txt` (fix `prism_libfdt` fallback to `SYSTEM INTERFACE`, link `prism_libfdt` `PRIVATE` on `prism_loader`, update `prism_loader` comment)
- Modify: `src/loader/fdt_builder.hpp` (replace manual `structs_`/`strings_`/`string_offsets_` with `buf_`, explicit constructor, keep exact public API, update stale "Zero-Dependency" comments)
- Modify: `src/loader/fdt_builder.cpp` (implement `FdtBuilder` via `libfdt` Sequential Write API + 2× `fdt_resize` + `fdt_finish` + `fdt_check_full`, update stale header comment)
- Modify: `tests/unit/test_fdt_boot.cpp` (update `off_mem_rsvmap` assertion at L182 to `48U`, add 12 KiB `fdt_resize` dynamic growth + `dtc` validation test)

**Steps:**

- [ ] **Step 1: Write failing dynamic-growth test and update `off_mem_rsvmap` expectation in `tests/unit/test_fdt_boot.cpp` (TDD RED)**
  - In `tests/unit/test_fdt_boot.cpp:182`, update `EXPECT_EQ(ReadBe32(dtb, 16U), 40U);` to `EXPECT_EQ(ReadBe32(dtb, 16U), 48U);  // off_mem_rsvmap (16-byte aligned by libfdt)`.
  - Add `FdtBootTest.FdtBuilderDynamicGrowthExceedingInitialBuffer`:
    - Builds a valid FDT with a large binary property (e.g., 12 KiB payload + multiple string/u32/u64 properties) far exceeding `FdtBuilder`'s `4096U` initial buffer so `fdt_resize` runs at least twice (4 KiB -> 8 KiB -> 16 KiB).
    - Calls `Finish()` twice on the same `const FdtBuilder` to verify `Finish() const` remains idempotent and non-mutating.
    - Verifies the returned DTB passes `dtc -I dtb -O dts` (when `dtc` is available, matching `BuildVirtFdtSingleAndMultiHartValidatesWithDtc`) and contains the expected node/property data.

- [ ] **Step 2: Update `CMakeLists.txt` for `prism_libfdt` and `prism_loader`**
  - Fix line 46: `target_include_directories(prism_libfdt SYSTEM INTERFACE "${PRISM_FDT_INCLUDE_DIR}")` so C99 flexible array members in `fdt.h` never trigger `-Wpedantic -Werror`.
  - In `prism_loader` (lines 295-308), update comment (remove "zero-dependency") and add `prism_libfdt` under `PRIVATE`.

- [ ] **Step 3: Refactor `src/loader/fdt_builder.hpp` and `src/loader/fdt_builder.cpp` on `libfdt` (TDD GREEN)**
  - In `src/loader/fdt_builder.hpp`:
    - Keep the exact public interface unchanged (`kFdtMagic`, `kFdtVersion`, `kFdtLastCompVersion`, `BeginNode`, `EndNode`, `PropEmpty`, `PropU32`, `PropU64`, `PropU32Array`, `PropU64Array`, `PropString`, `PropStringList`, `PropBytes`, `Finish() const`).
    - Declare `FdtBuilder();` explicitly (defined in `.cpp`).
    - Remove `#include <unordered_map>` if no longer needed; keep `<libfdt.h>` strictly out of `fdt_builder.hpp`.
    - Replace private serializer helpers and `structs_`/`strings_`/`string_offsets_` with:
      ```cpp
      static constexpr size_t kInitialBufferBytes = 4096U;
      static constexpr size_t kMaxBufferBytes = 16U * 1024U * 1024U;

      bool GrowBuffer();
      void AppendProperty(std::string_view name, const void* data, size_t len);

      std::vector<uint8_t> buf_;
      int depth_ = 0;
      bool saw_root_ = false;
      bool invalid_ = false;
      ```
    - Update the file banner comment to describe `libfdt` Sequential Write API backing and retained structural validation.
  - In `src/loader/fdt_builder.cpp`:
    - Include `<libfdt.h>` inside `src/loader/fdt_builder.cpp` only.
    - Constructor `FdtBuilder::FdtBuilder()`: allocate `buf_(kInitialBufferBytes, 0U)`, run `fdt_create(buf_.data(), static_cast<int>(buf_.size()))` and `fdt_finish_reservemap(buf_.data())`; set `invalid_ = true` if either returns `< 0`.
    - Helper `WithGrowth(fn)` (local template or method): calls `fn()`, and while it returns `-FDT_ERR_NOSPACE`, calls `GrowBuffer()` (which doubles `buf_.size()` up to `kMaxBufferBytes`, allocates `new_buf`, calls `fdt_resize(buf_.data(), new_buf.data(), static_cast<int>(new_buf.size()))`, and swaps `buf_.swap(new_buf)`). Any other negative error or exhausted cap sets `invalid_ = true`.
    - `BeginNode(std::string_view name)`:
      - Keep exact structural checks: if `invalid_`, return; if `depth_ == 0`: if `saw_root_` (second root) or `!name.empty()`, set `invalid_ = true` and return, else set `saw_root_ = true`.
      - Construct NUL-terminated `const std::string name_z(name);` and call `fdt_begin_node(buf_.data(), name_z.c_str())` under `WithGrowth`. On success increment `depth_`.
    - `EndNode()`:
      - If `invalid_` or `depth_ <= 0`, set `invalid_ = true` and return.
      - Call `fdt_end_node(buf_.data())` under `WithGrowth`. On success decrement `depth_`.
    - Property methods:
      - If `invalid_` or `depth_ <= 0`, set `invalid_ = true` and return.
      - `PropEmpty`: `AppendProperty(name, nullptr, 0U)` (calls `fdt_property(buf_.data(), name_z.c_str(), nullptr, 0)` — never uses `fdt_property_string`).
      - `PropU32`: `const fdt32_t be = cpu_to_fdt32(value); AppendProperty(name, &be, sizeof(be));`.
      - `PropU64`: `const fdt64_t be = cpu_to_fdt64(value); AppendProperty(name, &be, sizeof(be));`.
      - `PropU32Array`: build `std::vector<fdt32_t>` via `cpu_to_fdt32`, pass to `AppendProperty`.
      - `PropU64Array`: build `std::vector<fdt64_t>` via `cpu_to_fdt64`, pass to `AppendProperty`.
      - `PropString`: build `std::string buf(value); buf.push_back('\0');`, pass `buf.data(), buf.size()` to `AppendProperty`.
      - `PropStringList`: concatenate each `sv` + `'\0'` into `std::vector<char>`, pass to `AppendProperty`.
      - `PropBytes`: pass `bytes.empty() ? nullptr : bytes.data(), bytes.size()` to `AppendProperty` (guarding `len <= static_cast<size_t>(std::numeric_limits<int>::max())`).
    - `Finish() const`:
      - If `invalid_ || !saw_root_ || depth_ != 0`, return `Status::Error(ErrorCode::INVALID_ARGUMENT, ...)`.
      - Copy `std::vector<uint8_t> out = buf_;`.
      - Run `fdt_finish(out.data())` with local 2× `fdt_resize` retry loop (up to `kMaxBufferBytes`) if `-FDT_ERR_NOSPACE`.
      - Trim `out.resize(static_cast<size_t>(fdt_totalsize(out.data())))`.
      - Validate `if (fdt_check_full(out.data(), out.size()) != 0)` -> return `Status::Error(ErrorCode::INTERNAL_ERROR, ...)`.
      - Return `out`.
    - Leave `BuildVirtFdt` logic completely unchanged (it already calls `FdtBuilder`'s public API!).

- [ ] **Step 4: Build and verify across `default`, `debug`, `asan-ubsan`, and `tsan`**
  - Run `clang-format --dry-run --Werror` on all modified files.
  - Build and run `FdtBootTest` across `default`, `asan-ubsan`, and `tsan` (`BypassSandbox: true`, `--timeout 120`).

- [ ] **Step 5: Commit**
  - Stage only Task 5 files and commit:
    ```bash
    git commit -m "refactor(loader): back FdtBuilder with libfdt sequential write API"
    ```

---

## Final Verification Gate (After All 5 Tasks + Whole-Branch Review)

- [ ] Run `clang-format --dry-run --Werror` across all `src/` and `tests/` files.
- [ ] Configure, build (`-DPRISM_WARNINGS_AS_ERRORS=ON`), and run full `ctest --output-on-failure --timeout 120 -j 8` across all 4 presets:
  1. `default`
  2. `debug`
  3. `asan-ubsan`
  4. `tsan`
- [ ] Verify `git status` is clean, zero leftover `.superpowers/sdd/` workspace files exist, and `git log --oneline -n 8` shows clean, logically grouped Conventional Commits.

---

## Self-Review

- **Spec coverage:** Every single requirement in `docs/superpowers/specs/2026-12-08-libuv-libslirp-libfdt-design.md` (§5.1–§5.3, §6.1–§6.3, §7.1–§7.2, Non-Goals, Anti-Goals, Global Constraints) maps 1:1 to Tasks 1–5.
- **No placeholders or ambiguity:** Exact file paths, exact `libuv`/`libslirp`/`libfdt` APIs (`SlirpConfig` v6, `slirp_pollfds_fill_socket`, `register_poll_socket`/`unregister_poll_socket`, `timer_new_opaque`, `fdt_create`/`fdt_resize`/`fdt_finish`/`fdt_check_full`), exact lock ordering, and exact commit messages are specified.
- **Consistency:** Task 1 updates include paths for all existing `src/net/` files so every intermediate commit compiles and passes CTest cleanly; Task 3 deletes retired `src/net/` files and switches `prism_net` to `PkgConfig::SLIRP`; Task 4 retires `lwip` cleanly without breaking any prior commit; Task 5 migrates `FdtBuilder` independently.
