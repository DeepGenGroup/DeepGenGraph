#!/usr/bin/env python3
"""Report attention LLVM loops and AMDGCN resource/spill metrics (UTF-8/16).

Instruction counts are static counts, not measured GPU execution costs.
Compare LLVM with LLVM, or assembly with assembly; neither predicts speedup.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def decode(path):
    data = path.read_bytes()
    return data.decode('utf-16' if data.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8')


def llvm_report(text):
    function = re.search(r'^define amdgpu_kernel void @[^\n]+\n(.*?)^}', text, re.M | re.S)
    if not function:
        raise ValueError('No AMDGPU kernel definition')
    blocks = {'entry': []}
    current = 'entry'
    for line in function[1].splitlines():
        label = re.match(r'^([\w.-]+):', line)
        if label:
            current = label[1]
            blocks[current] = []
        else:
            blocks[current].append(line)
    graph = {name: re.findall(r'label %([\w.-]+)', '\n'.join(body))
             for name, body in blocks.items()}
    # SCCs identify repeated bodies even after loop peeling and branch folding.
    serial, indices, low, stack, onstack, components = 0, {}, {}, [], set(), []

    def visit(node):
        nonlocal serial
        indices[node] = low[node] = serial
        serial += 1
        stack.append(node)
        onstack.add(node)
        for target in graph[node]:
            if target not in graph:
                raise ValueError(f'Unknown LLVM block {target}')
            if target not in indices:
                visit(target)
                low[node] = min(low[node], low[target])
            elif target in onstack:
                low[node] = min(low[node], indices[target])
        if low[node] == indices[node]:
            component = []
            while True:
                target = stack.pop()
                onstack.remove(target)
                component.append(target)
                if target == node:
                    break
            if len(component) > 1 or node in graph[node]:
                components.append(component)

    for node in graph:
        if node not in indices:
            visit(node)

    def count(body):
        return dict(mma=len(re.findall(r'v_mmac_f32', body)),
                    lane_shuffles=body.count('@llvm.amdgcn.ds.bpermute'),
                    dma128=body.count('buffer_load_dwordx4'),
                    dma64=body.count('buffer_load_dwordx2'),
                    dma_resources=len(set(re.findall(
                        r'buffer_load_dwordx[24][^\n]*<4 x i32> (%[\w.$-]+)', body))),
                    global_loads=len(re.findall(r'\bload .*ptr addrspace\(1\)', body)),
                    barriers=len(re.findall(r'call void @llvm.amdgcn.s.barrier\(', body)),
                    dma_waits=body.count('s_waitcnt vmcnt(0)'),
                    conditional_branches=len(re.findall(r'\bbr i1 ', body)))

    loops = []
    definitions = dict(re.findall(r'^\s*(%[\w.$-]+) = (.*)$', function[1], re.M))
    for component in components:
        body = '\n'.join('\n'.join(blocks[name]) for name in component)
        counts = count(body)
        if counts['mma']:
            phis = set(re.findall(r'^\s*(%[\w.$-]+) = phi ', body, re.M))
            offsets = re.findall(r'buffer_load_dwordx[24][^\n]*\(i32 [^,]+, i32 (%[\w.$-]+),', body)
            def depends_on_phi(name, seen):
                if name in phis:
                    return True
                if name in seen:
                    return False
                seen.add(name)
                return any(depends_on_phi(v, seen) for v in
                           re.findall(r'%[\w.$-]+', definitions.get(name, '').split(';', 1)[0]))
            counts['loop_carried_dma_offsets'] = sum(depends_on_phi(v, set()) for v in offsets)
            loops.append(dict(blocks=len(component), **counts))
    return dict(kind='LLVM', lds_bytes=sum(map(int, re.findall(
        r'addrspace\(3\) global \[(\d+) x i8\]', text))),
        total=count(function[1]), repeated_mma_regions=loops)


def asm_report(text):
    start = re.search(r'^Attn(?:_p2)?:', text, re.M)
    if not start:
        raise ValueError('No Attn/Attn_p2 assembly entry')
    end = text.find('.Lfunc_end', start.end())
    body = text[start.end():end if end >= 0 else len(text)]
    instructions = Counter(re.findall(r'^\s+([sv]_[a-zA-Z0-9_]+|(?:buffer|global|scratch|ds)_[a-zA-Z0-9_]+)\s', body, re.M))
    metrics = {}
    for key, pattern in {
        'vgprs': r'; NumVgprs:\s*(\d+)', 'sgprs': r'; TotalNumSgprs:\s*(\d+)',
        'scratch_bytes_per_thread': r'; ScratchSize:\s*(\d+)',
        'vgpr_spills': r'\.vgpr_spill_count:\s*(\d+)',
        'sgpr_spills': r'\.sgpr_spill_count:\s*(\d+)',
        'lds_bytes': r'\.group_segment_fixed_size:\s*(\d+)',
        'occupancy_reported': r'; Occupancy:\s*(\d+)',
    }.items():
        match = re.search(pattern, text[start.start():])
        metrics[key] = int(match[1]) if match else None
    return dict(kind='AMDGCN', **metrics, instructions=sum(instructions.values()),
                opcode_counts=dict(sorted(instructions.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', type=Path, nargs='+')
    parser.add_argument('--json', type=Path)
    parser.add_argument('--compile-log', type=Path,
                        help='Include actual pass decisions from FriskExe stdout/stderr')
    args = parser.parse_args()
    reports = []
    for path in args.files:
        text = decode(path)
        report = llvm_report(text) if 'define amdgpu_kernel void ' in text else asm_report(text)
        reports.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **report))
    if args.compile_log:
        log = decode(args.compile_log)
        decisions = re.findall(
            r'^(?:Block lazy softmax base:|MaskAddBypassBlock:|Masked loop tails:|'
            r'Block IO specialization:|Invariant block inputs:|RetainInvariantFragments:|'
            r'MultiVersionBuffer shared-copy storage:|AutoPipeline shared-copy plan:|'
            r'AutoPipeline cross-iteration plan:|Cross BN K0 plan:|'
            r'V double buffer:|Shared execution plan:|Dynamic DMA windows:|'
            r'Loop layout handoff:|Canonical thread IDs:|Compact thread indices:|'
            r'OptimizeRegisterLifetimes:|Compact integer comparisons:).*$', log, re.M)
        reports.append(dict(path=str(args.compile_log), kind='Frisk pass decisions',
                            decisions=list(dict.fromkeys(decisions))))
    output = json.dumps(reports, indent=2) + '\n'
    if args.json:
        args.json.write_text(output)
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
