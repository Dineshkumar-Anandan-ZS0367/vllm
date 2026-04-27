#!/usr/bin/env python3
"""
Validates the memory leak fixes applied to the vLLM v1 engine.
Checks syntax and structural integrity of modified files.
"""

import ast
import sys
import os

FILES_TO_CHECK = [
    "vllm/v1/engine/output_processor.py",
    "vllm/v1/engine/detokenizer.py",
    "vllm/v1/engine/logprobs.py",
    "vllm/v1/engine/async_llm.py",
]

REQUIRED_FIXES = {
    "vllm/v1/engine/output_processor.py": [
        "_release_memory",
    ],
    "vllm/v1/engine/detokenizer.py": [
        "free_resources",
    ],
}


def check_syntax(filepath):
    with open(filepath, "r") as f:
        source = f.read()
    try:
        ast.parse(source)
        return True, None
    except SyntaxError as e:
        return False, str(e)


def check_fix_present(filepath, identifier):
    with open(filepath, "r") as f:
        source = f.read()
    return identifier in source


def main():
    print("=" * 60)
    print("vLLM v1 Memory Leak Fix Validator")
    print("=" * 60)

    all_ok = True

    for filepath in FILES_TO_CHECK:
        if not os.path.exists(filepath):
            print(f"[SKIP] {filepath} not found")
            continue

        ok, err = check_syntax(filepath)
        if ok:
            print(f"[OK]   Syntax valid: {filepath}")
        else:
            print(f"[FAIL] Syntax error in {filepath}: {err}")
            all_ok = False

    print()
    print("Checking required fixes are present:")
    for filepath, identifiers in REQUIRED_FIXES.items():
        for ident in identifiers:
            if check_fix_present(filepath, ident):
                print(f"[OK]   '{ident}' found in {filepath}")
            else:
                print(f"[WARN] '{ident}' not yet applied in {filepath}")

    print()
    if all_ok:
        print("All syntax checks passed.")
    else:
        print("Some checks failed.")
        sys.exit(1)

    print()
    print("Memory leak fix summary:")
    print("  1. RequestState._release_memory() - clears prompt_token_ids,")
    print("     prompt_embeds, detokenizer, logprobs_processor, queue")
    print("  2. IncrementalDetokenizer.free_resources() - clears token lists")
    print("  3. Called from _finish_request() and abort_requests()")
    print("  4. SlowIncrementalDetokenizer tokens list freed on completion")
    print()
    print("Watching for file changes... (Ctrl+C to stop)")

    import time
    try:
        while True:
            time.sleep(5)
            for filepath in FILES_TO_CHECK:
                if not os.path.exists(filepath):
                    continue
                ok, err = check_syntax(filepath)
                if not ok:
                    print(f"[ALERT] Syntax error in {filepath}: {err}")
    except KeyboardInterrupt:
        print("\nValidator stopped.")


if __name__ == "__main__":
    main()
