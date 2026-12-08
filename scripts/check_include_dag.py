#!/usr/bin/env python3
"""Verify the strict 6-layer src/ include DAG and third-party header hygiene.

Enforces three architectural invariants across every `.hpp` and `.cpp` under
`src/` (after stripping `//` and `/* ... */` comments while preserving exact
line numbers for accurate `file:line` diagnostics):

1. Strict 6-Layer Module DAG & Directory Registration
   - Every top-level subdirectory under `src/` must be explicitly registered
     in `ALLOWED_EDGES`. Adding an unregistered directory fails loudly until
     its layer placement is reviewed and recorded.
   - Every cross-module quoted include (`#include "<to_dir>/..."` or relative
     `../<to_dir>/...`) must be permitted by `ALLOWED_EDGES[from_dir]`.

     Layer 0: core      -> {}
     Layer 1: io        -> {core}
              fs        -> {core}
              debug     -> {core}
              ir        -> {core}
              mmu       -> {core}
     Layer 2: runtime   -> {core, mmu}
              loader    -> {core, mmu}
              frontend  -> {core, ir, mmu}
              jit       -> {core, ir, mmu}
              devices   -> {core, fs, mmu}
     Layer 3: net       -> {core, devices, io}
     Layer 4: machine   -> {core, debug, devices, frontend, fs, io, ir, jit,
                            loader, mmu, net}
     Layer 5: . (main)  -> {core, fs, machine, net}

2. Kahn's Topological Sort Acyclicity Gate
   - Runs Kahn's algorithm on both the `ALLOWED_EDGES` policy graph and the
     live observed include graph to guarantee zero dependency cycles.

3. Third-Party Header Hygiene (both `<...>` and `"..."` includes)
   - Forbids `uv.h`, `libslirp.h`, `slirp/libslirp.h`, `glib.h`, `libfdt.h`,
     and `spdlog/...` in ANY `.hpp` under `src/` so external C/logging headers
     stay confined to `.cpp` translation units.
   - Forbids `asmjit/...` anywhere outside `src/jit/`, and inside `src/jit/`
     permits `asmjit/...` ONLY in `.cpp` files and the 4 explicitly internal
     emitter/trampoline headers.
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import re
import sys

# =============================================================================
# Architectural Policy Tables
# =============================================================================

# Strict 6-layer module DAG allowlist. Keys are top-level subdirectories under
# `src/` (plus `"."` for top-level files like `src/main.cpp`), and values are
# the exact set of other modules each module is allowed to `#include`.
ALLOWED_EDGES: dict[str, set[str]] = {
    # Layer 0: Pure shared contracts and fundamental types.
    "core": set(),
    # Layer 1: Independent foundational subsystems depending only on `core`.
    "io": {"core"},
    "fs": {"core"},
    "debug": {"core"},
    "ir": {"core"},
    "mmu": {"core"},
    # Layer 2: Execution, translation, loading, and device models.
    "runtime": {"core", "mmu"},
    "loader": {"core", "mmu"},
    "frontend": {"core", "ir", "mmu"},
    "jit": {"core", "ir", "mmu"},
    "devices": {"core", "fs", "mmu"},
    # Layer 3: Host networking backends bridging `devices` and `io`.
    "net": {"core", "devices", "io"},
    # Layer 4: Full virtual machine composition and hart orchestration.
    "machine": {
        "core",
        "debug",
        "devices",
        "frontend",
        "fs",
        "io",
        "ir",
        "jit",
        "loader",
        "mmu",
        "net",
    },
    # Layer 5: CLI entrypoint (`src/main.cpp`).
    ".": {"core", "fs", "machine", "net"},
}

# Exact third-party header paths forbidden in ANY `.hpp` under `src/`.
FORBIDDEN_PUBLIC_HEADERS: frozenset[str] = frozenset(
    {
        "uv.h",
        "libslirp.h",
        "slirp/libslirp.h",
        "glib.h",
        "libfdt.h",
    }
)

# Third-party header path prefixes forbidden in ANY `.hpp` under `src/`.
FORBIDDEN_PUBLIC_PREFIXES: tuple[str, ...] = ("spdlog/",)

# The only headers inside `src/jit/` allowed to include `asmjit/...`.
# All other `.hpp` files in `src/jit/` (and all files outside `src/jit/`) must
# keep `asmjit` out of their public header surface.
ALLOWED_ASMJIT_HEADERS: frozenset[str] = frozenset(
    {
        "jit/jit_abi_offsets.hpp",
        "jit/trampoline_common.hpp",
        "jit/arm64/arm64_emitter.hpp",
        "jit/x86_64/x86_64_emitter.hpp",
    }
)

# Source file extensions governed by this gate.
SOURCE_EXTENSIONS: frozenset[str] = frozenset({".hpp", ".cpp"})

# =============================================================================
# Comment Stripping & `#include` Extraction
# =============================================================================

# Single-pass lexer matching C++ raw string literals, normal string/char
# literals, `//` line comments (including backslash continuations), and
# `/* ... */` block comments. Preserving string/char literals prevents
# comment delimiters inside literals (e.g. `"http://..."`) from corrupting
# subsequent lines.
_CPP_LEXER_RE = re.compile(
    r'R"(?P<delim>[^ ()\\\t\r\n]{0,16})\([\s\S]*?\)(?P=delim)"'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|'(?:\\.|[^'\\\n])*'"
    r"|(?P<line_comment>//(?:\\\r?\n|[^\n])*)"
    r"|(?P<block_comment>/\*[\s\S]*?\*/)"
)

# Matches preprocessor `#include` directives after comment stripping.
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*(?:"([^"]+)"|<([^>]+)>)')

# Replaces any non-newline character with a space so line numbers remain exact.
_NON_NEWLINE_RE = re.compile(r"[^\n]")


def strip_cpp_comments(source: str) -> str:
    """Strip C++ comments and raw string contents while preserving newlines.

    Every stripped character other than `\\n` is replaced with a space so line
    numbers (and leading whitespace before `#include`) remain 100% intact.
    """

    def _replace(match: re.Match[str]) -> str:
        text = match.group(0)
        if (
            match.group("line_comment") is not None
            or match.group("block_comment") is not None
            or text.startswith('R"')
        ):
            return _NON_NEWLINE_RE.sub(" ", text)
        return text

    return _CPP_LEXER_RE.sub(_replace, source)


def extract_includes(source: str) -> list[tuple[int, str, bool, str]]:
    """Return `(line_no, target, is_quoted, raw_syntax)` for each `#include`."""
    stripped = strip_cpp_comments(source)
    includes: list[tuple[int, str, bool, str]] = []

    for line_no, line in enumerate(stripped.splitlines(), start=1):
        match = _INCLUDE_RE.match(line)
        if not match:
            continue

        quoted_target = match.group(1)
        angled_target = match.group(2)

        if quoted_target is not None:
            normalized = quoted_target.replace("\\", "/")
            includes.append((line_no, normalized, True, f'"{quoted_target}"'))
        else:
            assert angled_target is not None
            normalized = angled_target.replace("\\", "/")
            includes.append((line_no, normalized, False, f"<{angled_target}>"))

    return includes


# =============================================================================
# Graph Analysis (Kahn's Topological Sort)
# =============================================================================


def kahn_topological_sort(
    graph: dict[str, set[str]],
) -> tuple[list[list[str]], list[str]]:
    """Run layer-by-layer Kahn's topological sort over a dependency graph.

    `graph[module]` is the set of modules that `module` depends on.
    Dependencies appear in earlier layers than their dependents (e.g., Layer 0
    is `core`, Layer 5 is `.`).

    Returns `(layers, cycle_nodes)` where `cycle_nodes` is empty iff the graph
    is a strict DAG.
    """
    nodes: set[str] = set(graph.keys())
    for deps in graph.values():
        nodes.update(deps)

    in_degree: dict[str, int] = {node: 0 for node in nodes}
    dependents: dict[str, set[str]] = {node: set() for node in nodes}

    for node, deps in graph.items():
        for dep in deps:
            if dep == node:
                # Self-edge creates a trivial 1-node cycle.
                in_degree[node] += 1
                dependents[node].add(node)
                continue
            in_degree[node] += 1
            dependents[dep].add(node)

    frontier: deque[str] = deque(
        sorted(node for node, deg in in_degree.items() if deg == 0)
    )
    layers: list[list[str]] = []
    visited_count = 0

    while frontier:
        layer = list(frontier)
        frontier.clear()
        layers.append(layer)
        visited_count += len(layer)

        next_ready: list[str] = []
        for node in layer:
            for dependent in sorted(dependents[node]):
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    next_ready.append(dependent)

        frontier.extend(sorted(next_ready))

    if visited_count != len(nodes):
        cycle_nodes = sorted(node for node, deg in in_degree.items() if deg > 0)
        return layers, cycle_nodes

    return layers, []


# =============================================================================
# Gate Checks
# =============================================================================


def resolve_quoted_target_module(
    file_path: Path,
    src_root: Path,
    target: str,
    known_modules: set[str],
) -> str | None:
    """Resolve the destination module directory for a quoted `#include`.

    Returns `None` when the include is intra-directory (e.g. `"foo.hpp"`) or
    does not target a module directory under `src_root`.
    """
    # Handle relative includes (`../<module>/...` or `./...`) so they cannot
    # sidestep the DAG check.
    if target.startswith("./") or target.startswith("../") or target == "..":
        resolved = (file_path.parent / target).resolve()
        try:
            rel_parts = resolved.relative_to(src_root).parts
        except ValueError:
            return None
        if len(rel_parts) >= 2:
            return rel_parts[0]
        return "."

    parts = target.split("/")
    if len(parts) >= 2 and parts[0] in known_modules:
        return parts[0]

    return None


def check_third_party_hygiene(
    display_path: str,
    rel_posix: str,
    from_dir: str,
    suffix: str,
    line_no: int,
    target: str,
    raw_syntax: str,
) -> list[str]:
    """Enforce third-party header containment on both `<...>` and `"..."`."""
    violations: list[str] = []

    # Rule 3a: External C/logging headers must never leak into any `.hpp`.
    if suffix == ".hpp":
        is_forbidden_exact = target in FORBIDDEN_PUBLIC_HEADERS
        is_forbidden_prefix = any(
            target.startswith(prefix) for prefix in FORBIDDEN_PUBLIC_PREFIXES
        )
        if is_forbidden_exact or is_forbidden_prefix:
            violations.append(
                f"{display_path}:{line_no}: forbidden third-party include "
                f"{raw_syntax} in header (.hpp); confine to .cpp files"
            )

    # Rule 3b: `asmjit/...` is strictly confined to `src/jit/` `.cpp` files and
    # the 4 internal JIT emitter/trampoline headers.
    if target.startswith("asmjit/") or target == "asmjit.h":
        if from_dir != "jit":
            violations.append(
                f"{display_path}:{line_no}: forbidden asmjit include "
                f"{raw_syntax} outside src/jit/"
            )
        elif suffix != ".cpp" and rel_posix not in ALLOWED_ASMJIT_HEADERS:
            allowed_list = ", ".join(sorted(ALLOWED_ASMJIT_HEADERS))
            violations.append(
                f"{display_path}:{line_no}: forbidden asmjit include "
                f"{raw_syntax} in public JIT header '{rel_posix}'; only .cpp "
                f"files and internal headers ({allowed_list}) may include asmjit"
            )

    return violations


def run_checks(
    src_root: Path,
    verbose: bool = False,
) -> tuple[list[str], dict[str, set[str]], list[list[str]], int, int]:
    """Run all 3 architectural gates against `src_root`.

    Returns `(violations, observed_edges, policy_layers, file_count, include_count)`.
    """
    violations: list[str] = []
    resolved_root = src_root.resolve()
    root_label = resolved_root.name

    # Gate 2a: Verify `ALLOWED_EDGES` policy itself is a strict acyclic DAG.
    policy_layers, policy_cycle = kahn_topological_sort(ALLOWED_EDGES)
    if policy_cycle:
        violations.append(
            f"{root_label}:0: ALLOWED_EDGES policy contains a cycle involving: "
            f"{', '.join(policy_cycle)}"
        )

    # Gate 1a: Discover all top-level subdirectories under `src_root` and fail
    # loudly on any unregistered directory.
    discovered_dirs: set[str] = set()
    for entry in sorted(resolved_root.iterdir()):
        if entry.is_dir() and not entry.name.startswith("."):
            discovered_dirs.add(entry.name)
            if entry.name not in ALLOWED_EDGES:
                violations.append(
                    f"{root_label}/{entry.name}:1: unregistered top-level "
                    f"directory '{entry.name}' under {root_label}/; register "
                    f"it in ALLOWED_EDGES in scripts/check_include_dag.py"
                )

    known_modules: set[str] = (set(ALLOWED_EDGES.keys()) - {"."}) | discovered_dirs
    observed_edges: dict[str, set[str]] = {
        module: set() for module in ALLOWED_EDGES
    }
    for extra_dir in discovered_dirs:
        observed_edges.setdefault(extra_dir, set())

    # Scan every `.hpp` and `.cpp` under `src_root`.
    source_files = sorted(
        path
        for path in resolved_root.rglob("*")
        if path.is_file() and path.suffix in SOURCE_EXTENSIONS
    )

    include_count = 0

    for file_path in source_files:
        rel_path = file_path.relative_to(resolved_root)
        rel_posix = rel_path.as_posix()
        display_path = f"{root_label}/{rel_posix}"
        from_dir = "." if len(rel_path.parts) == 1 else rel_path.parts[0]

        source_text = file_path.read_text(encoding="utf-8")
        includes = extract_includes(source_text)
        include_count += len(includes)

        for line_no, target, is_quoted, raw_syntax in includes:
            # Gate 3: Third-party header hygiene checks BOTH `<...>` and `"..."`.
            violations.extend(
                check_third_party_hygiene(
                    display_path=display_path,
                    rel_posix=rel_posix,
                    from_dir=from_dir,
                    suffix=file_path.suffix,
                    line_no=line_no,
                    target=target,
                    raw_syntax=raw_syntax,
                )
            )

            # Gate 1b: Module DAG edge checks apply to quoted project includes.
            if not is_quoted:
                continue

            to_dir = resolve_quoted_target_module(
                file_path=file_path,
                src_root=resolved_root,
                target=target,
                known_modules=known_modules,
            )
            if to_dir is None or to_dir == from_dir:
                continue

            observed_edges.setdefault(from_dir, set()).add(to_dir)

            if from_dir in ALLOWED_EDGES and to_dir not in ALLOWED_EDGES[from_dir]:
                allowed_sorted = sorted(ALLOWED_EDGES[from_dir])
                allowed_desc = (
                    ", ".join(allowed_sorted) if allowed_sorted else "(none)"
                )
                violations.append(
                    f"{display_path}:{line_no}: forbidden include {raw_syntax} "
                    f"({from_dir} -> {to_dir}); allowed dependencies for "
                    f"'{from_dir}': {allowed_desc}"
                )

    # Gate 2b: Verify the live observed include graph has zero cycles.
    _, observed_cycle = kahn_topological_sort(observed_edges)
    if observed_cycle:
        violations.append(
            f"{root_label}:0: observed include graph contains a cycle "
            f"involving: {', '.join(observed_cycle)}"
        )

    if verbose and not violations:
        print(f"Include DAG & header hygiene OK ({resolved_root})")
        print("")
        print("Verified 6-layer topological order (Kahn's algorithm):")
        for layer_idx, layer in enumerate(policy_layers):
            print(f"  Layer {layer_idx}: {', '.join(layer)}")

        print("")
        print("Observed cross-module edges:")
        total_edges = 0
        for module in [m for layer in policy_layers for m in layer]:
            deps = sorted(observed_edges.get(module, set()))
            total_edges += len(deps)
            deps_desc = ", ".join(deps) if deps else "(none)"
            print(f"  {module:10s} -> {deps_desc}")

        print("")
        print(
            f"Summary: {len(source_files)} files scanned, "
            f"{include_count} #include directives checked, "
            f"{total_edges} cross-module DAG edges verified, "
            f"0 violations."
        )

    return violations, observed_edges, policy_layers, len(source_files), include_count


# =============================================================================
# CLI Entrypoint
# =============================================================================


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse CLI arguments."""
    default_src_root = Path(__file__).resolve().parent.parent / "src"
    parser = argparse.ArgumentParser(
        description=(
            "Verify prism-rv's strict 6-layer src/ include DAG, Kahn's "
            "acyclicity invariant, and third-party header hygiene."
        )
    )
    parser.add_argument(
        "--src-root",
        type=Path,
        default=default_src_root,
        help="Path to the src/ directory to inspect (default: <repo>/src).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verified topological order, observed edges, and counts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the include DAG and header hygiene gate."""
    args = parse_args(sys.argv[1:] if argv is None else argv)

    if not args.src_root.is_dir():
        print(
            f"error: --src-root '{args.src_root}' is not an existing directory",
            file=sys.stderr,
        )
        return 2

    violations, _, _, _, _ = run_checks(args.src_root, verbose=args.verbose)
    if violations:
        for violation in violations:
            print(violation, file=sys.stderr)
        print(
            f"\nFound {len(violations)} include DAG / header hygiene "
            f"violation(s).",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
