#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

"""Account for exclusive instrumented work in a debug server CPU trace."""
import argparse
import json
import math
import struct
from collections import Counter, defaultdict
from pathlib import Path

HEADER = struct.Struct('<QQII16B')
SAMPLE = struct.Struct('<QIIIBBBB')
WORK = ('Guest Service Schedule Parse Preflight Geometry Prepare Record Submit Retire '
        'Acquire WaitWorker WaitGpu WaitInput WaitRenderer WaitGuest WaitJobs Present '
        'Compile Worker WaitPipeline WaitPrefix WakeDelay').split()
UNKNOWN = (1 << 32) - 1


def analyze(data):
    if len(data) < HEADER.size:
        raise ValueError('missing CPU trace header')
    start, stop, count, lost, *apic = HEADER.unpack_from(data)
    if stop <= start or len(data) != HEADER.size + count * SAMPLE.size or count > 131072:
        raise ValueError('invalid time interval or sample count')
    traces = defaultdict(list)
    wake = defaultdict(list)
    skipped = Counter()
    for i, (t, duration, used, tid, work, detail, src, dst) in enumerate(
            SAMPLE.iter_unpack(memoryview(data)[HEADER.size:])):
        if work >= len(WORK) or src >= 16 or dst >= 16:
            raise ValueError('unknown CPU or trace version')
        if t < start or t + duration > stop:
            skipped['outside'] += 1
            continue
        if WORK[work] == 'WakeDelay':
            wake[dst].append(duration)
            continue
        # The hooks stop the child first. Reverse ties at equal boundaries.
        traces[tid].append((t, -(t + duration), -i, used, src, dst, WORK[work], detail))

    # Wall includes sleeping and preemption. Do not assign these to the CPU
    # where a thread happened to wake. CPU values on a migration are unplaced.
    cpus = defaultdict(Counter)
    active = Counter()
    waiting = Counter()
    unknown = Counter()
    migrations = Counter()
    for spans in traces.values():
        stack = []
        nodes = []
        for t, negative_end, _, used, src, dst, work, detail in sorted(spans):
            end = -negative_end
            while stack and t >= stack[-1][0]:
                stack.pop()
            if stack and end > stack[-1][0]:
                raise ValueError('non-nested work on one thread')
            if stack:
                stack[-1][1] += end - t
                if used == UNKNOWN:
                    stack[-1][3] = True
                else:
                    stack[-1][2] += used
                if src != stack[-1][4] or src != dst:
                    stack[-1][5] = True
            stack.append([end, 0, 0, False, src, False])
            nodes.append((stack[-1], end - t, used, src, dst, work))
        # Account in a separate pass over the tree nodes. Every child
        # subtracts its inclusive duration exactly once from its parent.
        for entry, elapsed, used, src, dst, work in nodes:
            _, child_wall, child_cpu, unavailable, _, moved = entry
            wall = elapsed - child_wall
            if used == UNKNOWN or unavailable:
                unknown[work] += wall
                continue
            cpu = max(0, used - child_cpu)
            if cpu > wall:
                skipped['clock_skew_ns'] += cpu - wall
                cpu = wall
            active[work] += cpu
            waiting[work] += wall - cpu
            if moved or src != dst:
                migrations[work] += cpu
            else:
                cpus[src][work] += cpu

    def ms(counter):
        return {name: round(value / 1e6, 5) for name, value in counter.most_common()}

    def quantile_ns(values, fraction):
        return sorted(values)[math.ceil(fraction * len(values)) - 1] if values else None

    per_cpu = []
    for cpu in range(16):
        if cpu >= 13 and cpu not in cpus and cpu not in wake and apic[cpu] == 255:
            continue
        known = apic[cpu] != 255
        siblings = [j for j, other in enumerate(apic) if known and other == (apic[cpu] ^ 1)]
        per_cpu.append(dict(cpu=cpu, apic=apic[cpu] if known else None, possible_smt=siblings,
                            instrumented_pct=round(sum(cpus[cpu].values()) * 100 / (stop - start), 3),
                            work_ms=ms(cpus[cpu]), wake_count=len(wake[cpu]),
                            wake_p99_ns=quantile_ns(wake[cpu], .99)))
    return dict(interval_ms=(stop - start) / 1e6, samples=count, lost=lost, skipped=dict(skipped),
                active_ms=ms(active), off_cpu_ms=ms(waiting), unavailable_ms=ms(unknown),
                unplaced_active_ms=ms(migrations), per_cpu=per_cpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    result = analyze(args.trace.read_bytes())
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + '\n')
    print('Captured %.1f ms, %d samples, %d lost' % (result['interval_ms'], result['samples'], result['lost']))
    print('CPU   APIC   Traced   p99 wake (us)   Top exclusive work (ms)')
    for row in result['per_cpu']:
        delay = row['wake_p99_ns']
        top = ', '.join(f'{name} {value:.2f}' for name, value in list(row['work_ms'].items())[:3])
        print(f"{row['cpu']:3d} {str(row['apic']):>6} {row['instrumented_pct']:7.2f}% "
              f"{str(round(delay / 1000, 1) if delay is not None else '-'):>14}   {top}")
    print('Only instrumented spans with stable CPU samples are placed.')
    for label in ('unplaced_active_ms', 'off_cpu_ms', 'unavailable_ms'):
        print(label, dict(list(result[label].items())[:6]))
    return int(bool(result['lost'] or result['skipped'].get('outside')))


if __name__ == '__main__':
    raise SystemExit(main())
