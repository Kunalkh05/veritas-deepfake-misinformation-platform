"""Veritas CLI wrapping the unified Engine, offline training, evaluation, policy comparison, and benchmarks."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from veritas.config import Settings
from veritas.engine import Engine
from veritas.registry import MODEL_PROFILES
from veritas.retrieval.ingest import ingest_jsonl, ingest_text_file
from veritas.schemas import export_json_schema
from veritas.training.benchmark import (
    compare_fusion_policies,
    evaluate_predictions_jsonl,
    format_policy_comparison_markdown,
    load_policy_benchmark_jsonl,
    run_local_benchmark_suite,
)
from veritas.training.train import (
    run_all_training_smoke,
    train_audio_fixture_smoke,
    train_image_fixture_smoke,
    train_text_fixture_smoke,
    train_video_fixture_smoke,
)
from veritas.verification.fusion import ALL_FUSION_POLICIES, POLICY_ALIASES

_POLICY_CHOICES = list(ALL_FUSION_POLICIES) + list(POLICY_ALIASES.keys())


def _write_optional(path: Path | None, text: str) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + ("" if text.endswith("\n") else "\n"), encoding="utf-8")


def _dispatch_real_trainer(task: str, args: argparse.Namespace) -> tuple[int, dict]:
    module_map = {
        "image": "veritas.training.train_image",
        "video": "veritas.training.train_video",
        "audio": "veritas.training.train_audio",
        "news": "veritas.training.train_news",
    }
    mod_name = module_map[task]
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError:
        return 2, {
            "status": "blocked",
            "task": task,
            "reason": f"Real-data trainer module '{mod_name}' is not present. Use --smoke for procedural plumbing only.",
        }

    runner = getattr(mod, "run_training", None) or getattr(mod, "train_from_cli", None)
    if runner is None:
        return 2, {
            "status": "blocked",
            "task": task,
            "reason": f"Module '{mod_name}' found but exposes neither run_training() nor train_from_cli().",
        }
    if args.manifest is None or not args.manifest.is_file():
        return 2, {
            "status": "blocked",
            "task": task,
            "reason": f"Missing real dataset manifest (--manifest) for task={task}.",
        }
    res = runner(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
    )
    return 0, res if isinstance(res, dict) else {"status": "completed", "task": task, "result": res}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="veritas", description="Veritas Media Forensics & Claim Verification CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Analyze media and/or claim without starting a server")
    p_an.add_argument("--media", type=Path)
    p_an.add_argument("--claim")
    p_an.add_argument("--language")
    p_an.add_argument("--as-of")
    p_an.add_argument("--policy", choices=_POLICY_CHOICES)
    p_an.add_argument("--model-profile", choices=list(MODEL_PROFILES))
    p_an.add_argument("--use-fixtures", action="store_true")

    p_ing = sub.add_parser("ingest", help="Ingest JSONL or text evidence into SQLite store")
    p_ing.add_argument("path", type=Path)
    p_ing.add_argument("--source-id")
    p_ing.add_argument("--publisher", default="local_text")
    p_ing.add_argument("--published-at")
    p_ing.add_argument("--language", default="en")
    p_ing.add_argument("--fixture", action="store_true")

    p_srv = sub.add_parser("serve", help="Run loopback FastAPI server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--model-profile", choices=list(MODEL_PROFILES))

    p_sch = sub.add_parser("export-schema", help="Export versioned JSON Schema")
    p_sch.add_argument("output", type=Path)

    p_trn_s = sub.add_parser("train-smoke", help="Run procedural CPU training/reload plumbing smoke tests")
    p_trn_s.add_argument("--out-dir", type=Path, default=Path(".cache/train_smoke"))

    p_trn = sub.add_parser("train", help="Train a task model from a real manifest (or --smoke for plumbing only)")
    p_trn.add_argument("--task", choices=["image", "video", "audio", "news", "all"], required=True)
    p_trn.add_argument("--manifest", type=Path)
    p_trn.add_argument("--out-dir", type=Path, default=Path(".cache/train"))
    p_trn.add_argument("--epochs", type=int, default=12)
    p_trn.add_argument("--seed", type=int, default=17)
    p_trn.add_argument("--device", choices=["cpu", "mps", "auto"], default="cpu")
    p_trn.add_argument("--smoke", action="store_true", help="Explicitly run procedural plumbing smoke ONLY")

    p_eval = sub.add_parser("evaluate", help="Evaluate held-out predictions JSONL honestly against a manifest")
    p_eval.add_argument("--task", choices=["image", "video", "audio", "news"], required=True)
    p_eval.add_argument("--manifest", type=Path, required=True)
    p_eval.add_argument("--predictions", type=Path, required=True)
    p_eval.add_argument("--target", type=float, default=0.90)
    p_eval.add_argument("--out", type=Path)

    p_cmp = sub.add_parser("compare", help="Compare all 5 offline fusion policies on fixed evidence with a shared rule")
    p_cmp.add_argument("--input", type=Path, required=True, help="JSONL of fixed-evidence evaluation records")
    p_cmp.add_argument(
        "--policies",
        default=",".join(ALL_FUSION_POLICIES),
        help="Comma-separated list of policies to compare",
    )
    p_cmp.add_argument("--include-oof", action="store_true", help="Run optional OOF learned gate if enough labels exist")
    p_cmp.add_argument("--n-boot", type=int, default=500)
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.add_argument("--format", choices=["json", "markdown"], default="json")
    p_cmp.add_argument("--out", type=Path)

    p_bm = sub.add_parser("benchmark", help="Run local runtime latency/memory/disk telemetry benchmark")
    p_bm.add_argument("--repeats", type=int, default=5)
    p_bm.add_argument("--model-profile", choices=list(MODEL_PROFILES))
    p_bm.add_argument("--out", type=Path)

    p_prov = sub.add_parser("provision", help="Report model provisioning status (offline-safe; never silently fetches)")
    p_prov.add_argument("--list", action="store_true")
    p_prov.add_argument("--model-profile", choices=list(MODEL_PROFILES))

    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.cmd == "export-schema":
        export_json_schema(args.output)
        print(f"Exported schema to {args.output}")
        return 0

    if args.cmd == "train-smoke":
        res = run_all_training_smoke(args.out_dir)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "train":
        if args.smoke:
            out_dir: Path = args.out_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            if args.task == "all":
                res = run_all_training_smoke(out_dir)
            elif args.task == "image":
                res = train_image_fixture_smoke(out_dir / "fixture_image.pt", epochs=min(args.epochs, 4), seed=args.seed)
            elif args.task == "video":
                res = train_video_fixture_smoke(out_dir / "fixture_video.pt", epochs=min(args.epochs, 4), seed=args.seed)
            elif args.task == "audio":
                res = train_audio_fixture_smoke(out_dir / "fixture_audio.pt", epochs=min(args.epochs, 4), seed=args.seed)
            else:
                res = train_text_fixture_smoke(out_dir / "fixture_news.pt", epochs=min(args.epochs, 6), seed=args.seed)
            print(json.dumps(res, indent=2))
            return 0

        tasks = ["image", "video", "audio", "news"] if args.task == "all" else [args.task]
        exit_code = 0
        out_map: dict[str, dict] = {}
        for t in tasks:
            rc, r = _dispatch_real_trainer(t, args)
            out_map[t] = r
            if rc != 0:
                exit_code = rc
        payload = out_map[args.task] if args.task != "all" else out_map
        print(json.dumps(payload, indent=2))
        return exit_code

    if args.cmd == "evaluate":
        res = evaluate_predictions_jsonl(
            args.manifest,
            args.predictions,
            task=args.task,
            target_accuracy=args.target,
        )
        txt = json.dumps(res, indent=2)
        _write_optional(args.out, txt)
        print(txt)
        if res.get("status") != "evaluated":
            return 2
        return 0 if res.get("meets_target") else 2

    if args.cmd == "compare":
        records = load_policy_benchmark_jsonl(args.input)
        pol_list = [p.strip() for p in args.policies.split(",") if p.strip()]
        res = compare_fusion_policies(
            records,
            policies=pol_list,
            include_oof_router=args.include_oof,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        rendered = format_policy_comparison_markdown(res) if args.format == "markdown" else json.dumps(res, indent=2)
        _write_optional(args.out, rendered)
        print(rendered)
        return 0 if res.get("status") == "completed" else 2

    profile = getattr(args, "model_profile", None)
    eng = Engine(settings=settings, model_profile=profile)

    if args.cmd == "analyze":
        if args.use_fixtures:
            eng.ensure_test_corpus_loaded()
        report = eng.analyze(
            media=args.media,
            claim=args.claim,
            language=args.language,
            as_of=args.as_of,
            fusion_policy=args.policy,
            use_fixtures=args.use_fixtures,
        )
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "ingest":
        if args.path.suffix.lower() == ".jsonl":
            res = ingest_jsonl(eng.store, args.path, is_fixture=args.fixture)
        else:
            sid = args.source_id or f"txt_{args.path.stem}"
            res = ingest_text_file(
                eng.store,
                args.path,
                source_id=sid,
                publisher=args.publisher,
                published_at=args.published_at,
                language=args.language,
                is_fixture=args.fixture,
            )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "serve":
        import uvicorn
        from veritas.api.app import create_app

        if args.host not in ("127.0.0.1", "localhost", "::1") and not settings.api_token:
            raise SystemExit("Refusing non-loopback bind without VERITAS_API_TOKEN set.")
        app = create_app(
            settings=Settings.from_env(bind_host=args.host, bind_port=args.port),
            engine=eng,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.cmd == "benchmark":
        res = run_local_benchmark_suite(eng, repeats=args.repeats)
        txt = json.dumps(res, indent=2)
        _write_optional(args.out, txt)
        print(txt)
        return 0

    if args.cmd == "provision":
        print(json.dumps(eng.registry.list_manifests(), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
