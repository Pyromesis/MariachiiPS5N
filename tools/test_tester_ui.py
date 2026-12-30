# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the inbox formatter functions in isolation with synthetic reports."""

from pathlib import Path
import shutil
import subprocess
import unittest


@unittest.skipUnless(shutil.which("node"), "Node.js is required for browser formatters")
class InspectorTests(unittest.TestCase):
    def check_formatter(self, name, checks):
        script = (Path(__file__).parent / "tester_hub/web/app.js").read_text(encoding="utf-8")
        start = script.index(f"  function {name}(")
        end = script.index("\n  }", start) + 4
        self.assertIn(name + "(detail)", script[end:], "formatter is disconnected")
        subprocess.run(["node", "-e", 'const assert = require("node:assert/strict");\n' +
                        script[start:end] + "\n" + checks], check=True)

    def test_selected_step_and_capture_controls(self):
        self.check_formatter("selectedInputs", """
const input = {frames:1, buttons:1, left:1, right:3, dpad:0};
const show = fields => selectedInputs({diagnostics:{step_input:{...input, ...fields}}});
for (let frames = 1; frames <= 60; ++frames) {
  const text = show({frames});
  if (frames > 1 && frames < 6) assert.equal(text, "");
  else assert.equal(text, "Selected inputs · " + frames + (frames === 1 ? " frame" : " frames") +
                   " · Left stick right · Right stick up · A");
}
assert.match(show({frames:7, dpad:1, buttons:0x4100}), /D-pad right .* ZL$/);
assert.match(show({left:0, right:0, buttons:0}), /Neutral$/);
for (const frames of [0, -1, 61, 7.1, NaN, null, undefined, "8", {}, [9]]) {
  assert.equal(show({frames}), "");
}
for (const patch of [{left:9}, {dpad:-1}, {right:null}, {buttons:65536}, {buttons:"1"}]) {
  assert.equal(show(patch), "");
}
for (const detail of [{}, {diagnostics:{}}, {diagnostics:{step_input:null}},
                     {diagnostics:{step_input:input, capture:{diagnostics_only:true}}},
                     {diagnostics:{step_input:input}, evidence:{diagnostics_only:true}}]) {
  assert.equal(selectedInputs(detail), "");
}
""")

    def test_crash_origin(self):
        self.check_formatter("crashContextLabel", """
for (const prior_session of [null, {title:"Recovered"}]) {
  const meta = {context_status:"orphaned", prior_session};
  assert.match(crashContextLabel({kind:"mcrash", meta}), /orphaned/i);
}
assert.equal(crashContextLabel({kind:"mcrash", meta:{prior_session:{}}}), "Prior session");
assert.equal(crashContextLabel({kind:"mcrash"}), "Prior session unknown");
assert.equal(crashContextLabel({kind:"unclean_exit", meta:{prior_session:{}}}), "Prior session");
""")


if __name__ == "__main__":
    unittest.main()
