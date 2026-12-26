# Veritas · Antigravity CLI build harness

One command submits the full assignment for both media forensics and evidence-based verification. The package contains engineering instructions, research data, local PDF search and independent structural checks. It contains no trained model or finished application.

## Run on this Mac

Open Terminal and use the already prepared folder.

```sh
cd "/Users/kunalkhande/Documents/Codex/2026-12-25/new-chat/Veritas-Harness" && python3 run.py
```

Requires Python 3.11+ and a signed-in Antigravity CLI (agy). The launcher uses the configured model with high reasoning effort, auto mode, the terminal sandbox and no print time limit. The build uses your Antigravity account and may use substantial quota. It submits one full assignment with one bounded corrective invocation if the first writes work but fails structural checks. No manual phase prompts. No blanket permission override. The generated source stays in product/ under this directory.

To review a run with permission dialogs use `python3 run.py --interactive` instead. It submits the brief automatically and stays in the CLI. Use `python3 audit.py` after leaving interactive mode. Some accounts may fall back from auto mode. If a required command was denied, review it interactively instead of disabling safeguards. The launcher cannot override provider limits, choose an unsupported effort level, authorize a license, provide missing GPU hours or guarantee performance.

## Optional controls

- `python3 run.py --check` checks local dependencies and research availability without asking an agent to work. It can rebuild the local index when the PDFs are present. It does not test login or remaining credits.
- `agy models` lists available models. If your chosen model supports maximum effort, use `python3 run.py --effort max`. An exact available model ID can also be supplied via `--model`.
- `python3 run.py --repairs 0` limits the build to a single noninteractive CLI invocation. Use the normal command again to resume from saved files after an interruption.
- `python3 -m unittest -v test_harness` runs local structural and simulated CLI tests. No live model or CLI request.
- `python3 audit.py` checks the product artifacts, route declarations, 112 research IDs, example citation references and status records. Exit 0 means the structural checks passed, 1 means absent or invalid evidence or a failed item, 2 means blockers remain. It does not independently prove training, accuracy or that generated logs describe real experiments. Read product/reports/run.json and the referenced evidence.

## Research

The catalogue preserves S01–S65, X01–X11, N01–N34 and P01–P02. It is a working list of source records, including two IEEE abstract leads, not a count of reviewed publications. It includes the supplied study notes and extra bibliography. Full texts stay outside the portable archive. The search index on the original Mac is local and rebuildable. CLI queries can send retrieved excerpts and project context to the selected coding agent under its account terms. Do not give it private uploads or secrets. Offline inference is a requirement for the product itself.

For a portable installation extract the ZIP as a new folder next to Deepfake-65-Papers, Deepfake-65-Study-Guide.pdf and Deepfake-Research-Update.pdf, or run `python3 papers.py index "/absolute/path/to/new-chat"` with Poppler pdftotext installed. This validates PDF checksums against the original collection and builds a local SQLite FTS5 index. On a different computer with no collection the supplied screening notes and URLs remain usable. Extracted tables and figures may require visual verification.

```sh
python3 papers.py status
python3 papers.py note S43 N04 X05
python3 papers.py find --id S43 DGM4 table
python3 papers.py page S43 22
```

The complete brief is Veritas-Build.md. Keep the whole folder for the one-command workflow. The standalone brief can also be pasted into an existing Antigravity session opened on the research project. The automatic audit and source catalogue require the full folder.

CLI references: [Flags](https://antigravity.google/docs/cli/reference/) · [Headless behavior](https://antigravity.google/docs/cli/headless/) · [Permissions](https://antigravity.google/docs/permissions/).
