# Contributing

Please open a focused issue for a new kernel or an API change. For incorrect results, include a minimal array example, expected scores, actual scores, OS, CPU and Blood version. Leave private images and customer data out of reports.

Build with Blood 0.0.25 and run `python build.py`, `python -m unittest -v` and `node verify_wasm.js`. Keep mask processing in Blood. Changes to the native core should include a regression test in `native/lib_tests.blood` and regenerate the WebAssembly file as described in the README.

For performance proposals, show correctness first. Include exact inputs, setup costs, raw samples and any regressions on the other workloads. Avoid timing concurrent benchmark jobs on the same machine. See [the protocol](BENCHMARKS.md).

Use [the project briefs](https://github.com/Bloodstride-Labs/.github/blob/main/PROJECTS.md) for independent libraries. Please keep unrelated packages out of this repository.

## Pull request requirements

Use the [PR template](.github/pull_request_template.md) and include verification results. All authors except harshitgupta31415 must declare AI use. If assisted, list the model names on a separate `Model:` line, describe their role and explain how you checked the result. Read the [submission rules](AGENTS.md#pull-requests).

Everyone who uses AI to write or edit any part of the code, PR title or PR description must star the target repository before submitting, even for a single line or a small wording change. You should also [follow Bloodstride Labs](https://github.com/Bloodstride-Labs) and [star the organization’s other repositories](https://github.com/Bloodstride-Labs?tab=repositories).
