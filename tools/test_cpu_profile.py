# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

import unittest
import cpu_profile as p


def trace(*rows):
    data = p.HEADER.pack(100, 1000100, len(rows), 0, 4, 5, *([255] * 14))
    return data + b''.join(p.SAMPLE.pack(*r) for r in rows)


class CpuProfileTest(unittest.TestCase):
    def test_nested(self):
        data = trace((200, 100000, 90000, 3, 2, 0, 0, 0),
                     (100, 500000, 390000, 3, 1, 0, 0, 0),
                     (300, 40000, 0, 3, 22, 0, 1, 1),
                     (100, 1000000, 700000, 3, 0, 0, 0, 0))
        totals = p.analyze(data)
        self.assertEqual(totals['active_ms'], dict(Guest=.31, Service=.30, Schedule=.09))
        self.assertEqual(totals['per_cpu'][0]['instrumented_pct'], 70.0)
        self.assertEqual(totals['per_cpu'][0]['possible_smt'], [1])
        self.assertEqual(totals['per_cpu'][1]['wake_p99_ns'], 40000)

    def test_unavailable_and_migrated(self):
        data = trace((200, 100000, p.UNKNOWN, 3, 2, 0, 0, 0),
                     (100, 500000, 390000, 3, 1, 0, 0, 0),
                     (100, 1000000, 700000, 3, 0, 0, 0, 1))
        result = p.analyze(data)
        self.assertEqual(result['unplaced_active_ms'], dict(Guest=.31))
        self.assertEqual(result['unavailable_ms'], dict(Schedule=.1, Service=.4))
        self.assertFalse(result['per_cpu'][0]['work_ms'])

    def test_crossing_spans(self):
        with self.assertRaises(ValueError):
            p.analyze(trace((100, 50000, 100, 7, 2, 0, 0, 0), (200, 50000, 100, 7, 1, 0, 0, 0)))
        with self.assertRaises(ValueError):
            p.analyze(trace()[:-1])


if __name__ == '__main__':
    unittest.main()
