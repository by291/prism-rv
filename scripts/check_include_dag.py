#!/usr/bin/env python3
"""Verify the 6-layer src/ include DAG and third-party header hygiene.

Enforces three architectural invariants across every `.hpp` and `.cpp` under
`src/` (after comment stripping that preserves exact line numbers):
  1. Strict 6-layer module DAG & explicit registration of every top-level dir.
  2. Kahn's topological sort acyclicity on both the policy and observed graphs.
  3. Third-party header containment: C/logging headers stay out of `.hpp` files,
     and `asmjit/` stays inside `src/jit/` `.cpp` files plus 4 internal headers.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Strict 6-layer module allowlist. Every top-level directory under `src/` (plus
# `"."` for `src/main.cpp`) must be registered here; values list allowed deps.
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

# External C/logging headers forbidden in any `.hpp` under `src/`.
FORBIDDEN_PUBLIC_HEADERS = frozenset(
    {"uv.h", "libslirp.h", "slirp/libslirp.h", "glib.h", "libfdt.h"}
)
FORBIDDEN_PUBLIC_PREFIXES = ("spdlog/",)

# Only these internal JIT headers (plus `.cpp` files in `src/jit/`) may pull in
# `asmjit/`; all public JIT headers and non-JIT modules stay asmjit-free.
ALLOWED_ASMJIT_HEADERS = frozenset(
    {
        "jit/jit_abi_offsets.hpp",
        "jit/trampoline_common.hpp",
        "jit/arm64/arm64_emitter.hpp",
        "jit/x86_64/x86_64_emitter.hpp",
    }
)

SOURCE_EXTENSIONS = frozenset({".hpp", ".cpp"})

# Match raw/normal string & char literals alongside comments so comment markers
# inside literals (e.g. `"http://..."`) never mask real `#include` lines.
_CPP_LEXER_RE = re.compile(
    r'R"(?P<delim>[^ ()\\\t\r\n]{0,16})\([\s\S]*?\)(?P=delim)"'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|'(?:\\.|[^'\\\n])*'"
    r"|(?P<comment>//(?:\\\r?\n|[^\n])*|/\*[\s\S]*?\*/)"
)
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*(?:"([^"]+)"|<([^>]+)>)')
_NON_NEWLINE_RE = re.compile(r"[^\n]")


def strip_cpp_comments(source: str) -> str:
    """Replace comments and raw string bodies with spaces, preserving `\\n`."""

    def _replace(match: re.Match[str]) -> str:
        text = match.group(0)
        if match.group("comment") is not None or text.startswith('R"'):
            return _NON_NEWLINE_RE.sub(" ", text)
        return text

    return _CPP_LEXER_RE.sub(_replace, source)


def extract_includes(source: str) -> list[tuple[int, str, bool, str]]:
    """Return `(line_no, normalized_target, is_quoted, raw_syntax)` entries."""
    includes: list[tuple[int, str, bool, str]] = []
    for line_no, line in enumerate(strip_cpp_comments(source).splitlines(), 1):
        match = _INCLUDE_RE.match(line)
        if not match:
            continue
        quoted, angled = match.group(1), match.group(2)
        if quoted is not None:
            includes.append((line_no, quoted.replace("\\", "/"), True, f'"{quoted}"'))
        else:
            includes.append((line_no, angled.replace("\\", "/"), False, f"<{angled}>"))
    return includes


def kahn_topological_sort(
    graph: dict[str, set[str]],
) -> tuple[list[list[str]], list[str]]:
    """Return `(layers, cycle_nodes)` via layer-by-layer Kahn's sort.

    `graph[m]` is the set of modules `m` depends on; dependencies appear in
    earlier layers than their dependents. `cycle_nodes` is empty iff acyclic.
    """
    nodes = set(graph).union(*graph.values())
    in_degree = {n: 0 for n in nodes}
    dependents: dict[str, set[str]] = {n: set() for n in nodes}

    for node, deps in graph.items():
        for dep in deps:
            in_degree[node] += 1
            dependents[dep].add(node)

    frontier = sorted(n for n, deg in in_degree.items() if deg == 0)
    layers: list[list[str]] = []
    visited = 0

    while frontier:
        layers.append(frontier)
        visited += len(frontier)
        next_ready: list[str] = []
        for node in frontier:
            for dep_of in sorted(dependents[node]):
                in_degree[dep_of] -= 1
                if in_degree[dep_of] == 0:
                    next_ready.append(dep_of)
        frontier = sorted(next_ready)

    if visited != len(nodes):
        return layers, sorted(n for n, deg in in_degree.items() if deg > 0)
    return layers, []


def resolve_quoted_target_module(
    file_path: Path, src_root: Path, target: str, known_modules: set[str]
) -> str | None:
    """Resolve the destination module for a quoted `#include`, or `None`."""
    # Resolve relative paths (`./`, `../`) so they cannot sidestep DAG checks.
    if target.startswith(("./", "../")) or target == "..":
        try:
            parts = (file_path.parent / target).resolve().relative_to(src_root).parts
        except ValueError:
            return None
        return parts[0] if len(parts) >= 2 else "."

    parts = target.split("/")
    return parts[0] if len(parts) >= 2 and parts[0] in known_modules else None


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

    if suffix == ".hpp" and (
        target in FORBIDDEN_PUBLIC_HEADERS
        or target.startswith(FORBIDDEN_PUBLIC_PREFIXES)
    ):
        violations.append(
            f"{display_path}:{line_no}: forbidden third-party include "
            f"{raw_syntax} in header (.hpp); confine to .cpp files"
        )

    if target.startswith("asmjit/") or target == "asmjit.h":
        if from_dir != "jit":
            violations.append(
                f"{display_path}:{line_no}: forbidden asmjit include "
                f"{raw_syntax} outside src/jit/"
            )
        elif suffix != ".cpp" and rel_posix not in ALLOWED_ASMJIT_HEADERS:
            allowed = ", ".join(sorted(ALLOWED_ASMJIT_HEADERS))
            violations.append(
                f"{display_path}:{line_no}: forbidden asmjit include "
                f"{raw_syntax} in public JIT header '{rel_posix}'; only .cpp "
                f"files and internal headers ({allowed}) may include asmjit"
            )

    return violations


def run_checks(
    src_root: Path, verbose: bool = False
) -> tuple[list[str], dict[str, set[str]], list[list[str]], int, int]:
    """Run all architectural gates against `src_root`."""
    violations: list[str] = []
    root = src_root.resolve()
    root_label = root.name

    policy_layers, policy_cycle = kahn_topological_sort(ALLOWED_EDGES)
    if policy_cycle:
        violations.append(
            f"{root_label}:0: ALLOWED_EDGES policy contains a cycle involving: "
            f"{', '.join(policy_cycle)}"
        )

    # Every non-hidden top-level directory under `src/` must be registered.
    discovered_dirs: set[str] = set()
    for entry in sorted(root.iterdir()):
        if entry.is_dir() and not entry.name.startswith("."):
            discovered_dirs.add(entry.name)
            if entry.name not in ALLOWED_EDGES:
                violations.append(
                    f"{root_label}/{entry.name}:1: unregistered top-level "
                    f"directory '{entry.name}' under {root_label}/; register "
                    f"it in ALLOWED_EDGES in scripts/check_include_dag.py"
                )

    known_modules = (set(ALLOWED_EDGES) - {"."}) | discovered_dirs
    observed_edges: dict[str, set[str]] = {
        m: set() for m in (set(ALLOWED_EDGES) | discovered_dirs)
    }

    source_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix in SOURCE_EXTENSIONS
    )
    include_count = 0

    for file_path in source_files:
        rel_path = file_path.relative_to(root)
        rel_posix = rel_path.as_posix()
        display_path = f"{root_label}/{rel_posix}"
        from_dir = "." if len(rel_path.parts) == 1 else rel_path.parts[0]

        includes = extract_includes(file_path.read_text(encoding="utf-8"))
        include_count += len(includes)

        for line_no, target, is_quoted, raw_syntax in includes:
            violations.extend(
                check_third_party_hygiene(
                    display_path,
                    rel_posix,
                    from_dir,
                    file_path.suffix,
                    line_no,
                    target,
                    raw_syntax,
                )
            )

            if not is_quoted:
                continue

            to_dir = resolve_quoted_target_module(
                file_path, root, target, known_modules
            )
            if to_dir is None or to_dir == from_dir:
                continue

            observed_edges.setdefault(from_dir, set()).add(to_dir)
            if from_dir in ALLOWED_EDGES and to_dir not in ALLOWED_EDGES[from_dir]:
                allowed = ", ".join(sorted(ALLOWED_EDGES[from_dir])) or "(none)"
                violations.append(
                    f"{display_path}:{line_no}: forbidden include {raw_syntax} "
                    f"({from_dir} -> {to_dir}); allowed dependencies for "
                    f"'{from_dir}': {allowed}"
                )

    _, observed_cycle = kahn_topological_sort(observed_edges)
    if observed_cycle:
        violations.append(
            f"{root_label}:0: observed include graph contains a cycle "
            f"involving: {', '.join(observed_cycle)}"
        )

    if verbose and not violations:
        print(f"Include DAG & header hygiene OK ({root})\n")
        print("Verified 6-layer topological order (Kahn's algorithm):")
        for idx, layer in enumerate(policy_layers):
            print(f"  Layer {idx}: {', '.join(layer)}")

        print("\nObserved cross-module edges:")
        total_edges = 0
        for module in (m for layer in policy_layers for m in layer):
            deps = sorted(observed_edges.get(module, set()))
            total_edges += len(deps)
            print(f"  {module:10s} -> {', '.join(deps) or '(none)'}")

        print(
            f"\nSummary: {len(source_files)} files scanned, "
            f"{include_count} #include directives checked, "
            f"{total_edges} cross-module DAG edges verified, 0 violations."
        )

    return violations, observed_edges, policy_layers, len(source_files), include_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify prism-rv's 6-layer src/ include DAG and header hygiene."
    )
    parser.add_argument(
        "--src-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "src",
        help="Path to the src/ directory to inspect (default: <repo>/src).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verified topological order, observed edges, and counts.",
    )
    args = parser.parse_args(argv)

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
            f"\nFound {len(violations)} include DAG / header hygiene violation(s).",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
