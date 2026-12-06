#pragma once

// =============================================================================
// core/status.hpp — Exception-Free Error Propagation (`Status` & `Result<T>`)
// =============================================================================
//
// Defines `ErrorCode`, `Status`, and `Result<T>` used across `prism-rv` in place
// of C++ exception handling. Programmer misuse such as calling `.Value()` on an
// error `Result<T>` aborts deterministically rather than raising an exception.
// =============================================================================

#include <cassert>
#include <concepts>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

#include <fmt/format.h>

namespace prism {

// Coarse error classification attached to non-OK `Status` values.
enum class ErrorCode {
    OK = 0,            // Operation succeeded
    INVALID_ARGUMENT,  // Invalid caller argument or configuration
    OUT_OF_RANGE,      // Index, address, or displacement out of bounds
    OVERFLOW_ERROR,    // Numeric or capacity overflow
    IO_ERROR,          // Host OS, file, or memory-mapping I/O failure
    ELF_ERROR,         // Invalid or unsupported ELF64 binary
    JIT_ERROR,         // JIT assembler, trampoline, or code-cache failure
    INTERNAL_ERROR,    // Unexpected internal invariant violation
};

// Lightweight success-or-error status value carrying an `ErrorCode` and message.
class [[nodiscard]] Status {
  public:
    Status() noexcept = default;

    static Status Ok() noexcept { return Status{}; }

    static Status Error(ErrorCode code, std::string msg) {
        if (code == ErrorCode::OK) {
            assert(false && "Status::Error called with ErrorCode::OK");
            code = ErrorCode::INTERNAL_ERROR;
        }
        return Status(code, std::move(msg));
    }

    template <class... Args>
    static Status Errorf(ErrorCode code, fmt::format_string<Args...> fmt_str, Args&&... args) {
        return Error(code, fmt::format(fmt_str, std::forward<Args>(args)...));
    }

    bool IsOk() const noexcept { return code_ == ErrorCode::OK; }
    ErrorCode Code() const noexcept { return code_; }
    const std::string& Message() const noexcept { return message_; }
    explicit operator bool() const noexcept { return IsOk(); }

    bool operator==(const Status&) const noexcept = default;

  private:
    Status(ErrorCode code, std::string msg) noexcept : code_(code), message_(std::move(msg)) {}

    ErrorCode code_ = ErrorCode::OK;  // Classification of success or failure
    std::string message_;             // Human-readable error context when `!IsOk()`
};

// Discriminated sum type holding either a `T` value or a non-OK `Status`.
template <typename T>
class [[nodiscard]] Result {
  public:
    Result(const T& value)
        requires std::copy_constructible<T>
        : data_(value) {}

    Result(T&& value)
        requires std::move_constructible<T>
        : data_(std::move(value)) {}

    Result(Status status) : data_(std::move(status)) {
        const auto* st = std::get_if<Status>(&data_);
        if (st == nullptr || st->IsOk()) {
            assert(false && "Result<T> cannot be constructed from Status::Ok()");
            std::abort();
        }
    }

    bool IsOk() const noexcept { return std::holds_alternative<T>(data_); }
    explicit operator bool() const noexcept { return IsOk(); }

    const Status& GetStatus() const noexcept {
        if (const auto* st = std::get_if<Status>(&data_)) {
            return *st;
        }
        static const Status kOkStatus = Status::Ok();
        return kOkStatus;
    }

    T& Value() & noexcept {
        if (auto* val = std::get_if<T>(&data_)) {
            return *val;
        }
        assert(false && "Result::Value() called on error Result");
        std::abort();
    }

    const T& Value() const& noexcept {
        if (const auto* val = std::get_if<T>(&data_)) {
            return *val;
        }
        assert(false && "Result::Value() called on error Result");
        std::abort();
    }

    T&& Value() && noexcept {
        if (auto* val = std::get_if<T>(&data_)) {
            return std::move(*val);
        }
        assert(false && "Result::Value() called on error Result");
        std::abort();
    }

  private:
    std::variant<T, Status> data_;  // Holds `T` on success or non-OK `Status` on error
};

}  // namespace prism
