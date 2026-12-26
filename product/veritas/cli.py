"""Veritas CLI wrapping the unified Engine, store ingestion, training smoke, and local API server."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from veritas.config import Settings
from veritas.engine import Engine
from veritas.retrieval.ingest import ingest_jsonl, ingest_text_file
from veritas.schemas import export_json_schema
from veritas.training.train import run_all_training_smoke


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="veritas", description="Veritas Media Forensics & Claim Verification CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Analyze media and/or claim without starting a server")
    p_an.add_argument("--media", type=Path)
    p_an.add_argument("--claim")
    p_an.add_argument("--language")
    p_an.add_argument("--as-of")
    p_an.add_argument("--policy", choices=["evidence_only", "always_included", "relevance_gated"])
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

    p_sch = sub.add_parser("export-schema", help="Export versioned JSON Schema")
    p_sch.add_argument("output", type=Path)

    p_trn = sub.add_parser("train-smoke", help="Run procedural CPU training/reload plumbing smoke tests")
    p_trn.add_argument("--out-dir", type=Path, default=Path(".cache/train_smoke"))

    p_prov = sub.add_parser("provision", help="Report model provisioning status (offline-safe; never silently fetches)")
    p_prov.add_argument("--list", action="store_true")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    eng = Engine(settings=settings)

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
        app = create_app(settings=Settings.from_env(bind_host=args.host, bind_port=args.port))
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.cmd == "export-schema":
        export_json_schema(args.output)
        print(f"Exported schema to {args.output}")
        return 0

    if args.cmd == "train-smoke":
        res = run_all_training_smoke(args.out_dir)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "provision":
        print(json.dumps(eng.registry.list_manifests(), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
