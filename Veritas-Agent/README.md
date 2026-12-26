# Run Veritas on your Mac

Unzip so the existing project contains Veritas-Agent/ alongside product/ and contract.json. From the project root use Python 3.11+ and a signed-in Antigravity CLI.

    python3 -B Veritas-Agent/run.py

The launcher runs eight checker tests and starts agy -p in the current project. It can reopen up to three additional sessions if the CLI exits successfully without a handoff. It respects existing permissions and stops on CLI errors. Keep the Mac awake and the terminal open. Sessions use your Antigravity allowance. Training and inference stay on your computer. Setup may use the network for permitted data, packages and weights. Defaults allow 8 GiB new assets and 8 hours of training/evaluation across sessions. These are instructions to the coordinator, not OS-enforced limits. Edit AGENT.md before starting if needed.

If using the interactive Antigravity CLI instead, open the project root and paste this once:

    Read Veritas-Agent/AGENT.md and Veritas-Agent/BENCHMARK.md in full. Execute this assignment in the current Veritas repository now. Use parallel subagents when available, serialize heavy training, and return product/reports/local90/FINAL.md with measured scores and explicit blockers. Resume from existing state. Do not stop at planning.

Use only one launch method. A permission review, account quota, unavailable dataset or interrupted host may still require intervention. Running again resumes via the state file. Do not change a locked benchmark after seeing results. Output is product/reports/local90/FINAL.md. No trained weights or private datasets are bundled.

To check the scoring utilities only, run python3 -B Veritas-Agent/run.py --check. Those tests do not measure AI accuracy.
