"""Compile a Python DSL file with: python -m frisk.language source.py -o graph.mlir."""
import argparse
import ast
import json
from pathlib import Path
import runpy
import sys

from .compiler import CompileError, GraphVerificationError, compile
from .kernel import Kernel


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--kernel", help="decorated kernel name (optional if exactly one exists)")
    parser.add_argument("-o", "--output", default="-", help="GraphIR file, or - for stdout")
    parser.add_argument("--dump-ast", type=Path, help="also write the captured Python AST")
    parser.add_argument("--verify-tool", type=Path, help="path to FriskGraphOpt")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--no-locations", action="store_true")
    parser.add_argument("--dim", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--launch-config", type=Path, help="write launch dimensions evaluated with --dim")
    args = parser.parse_args(argv)
    try:
        # Like a normal module import, this executes top-level Python. The
        # decorator captures kernels; their bodies are never called here.
        namespace = runpy.run_path(str(args.source.resolve()))
        kernels = {name: value for name, value in namespace.items() if isinstance(value, Kernel)}
        if args.kernel:
            if args.kernel not in kernels:
                parser.error(f"no @kernel_global named {args.kernel!r}")
            kernel = kernels[args.kernel]
        elif len(kernels) == 1:
            kernel = next(iter(kernels.values()))
        else:
            parser.error("use --kernel to select one decorated kernel")
        module = compile(kernel, verify=not args.no_verify, tool=args.verify_tool,
                         locations=not args.no_locations)
        bindings = {}
        for entry in args.dim:
            name, value = entry.split("=", 1)
            if name in bindings:
                raise ValueError(f"duplicate --dim {name}")
            bindings[name] = int(value)
        config = module.launch_config(**bindings) if args.launch_config else None
        if args.output == "-":
            print(module.text, end="")
        else:
            module.write(args.output)
        if args.dump_ast:
            args.dump_ast.write_text(ast.dump(kernel.ast, indent=2) + "\n", encoding="utf-8")
        if args.launch_config:
            args.launch_config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    except (CompileError, GraphVerificationError, OSError, ValueError, TypeError, SyntaxError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
