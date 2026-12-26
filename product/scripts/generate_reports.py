"""Generate reports/openapi.json, reports/example.json, schemas/report.v1.schema.json."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from veritas.api.app import create_app
from veritas.config import Settings
from veritas.engine import Engine
from veritas.schemas import export_json_schema

PRODUCT = Path(__file__).resolve().parents[1]


def main() -> None:
    export_json_schema(PRODUCT / "schemas" / "report.v1.schema.json")
    with tempfile.TemporaryDirectory() as td:
        cfg = Settings.from_env(data_dir=Path(td) / "d", model_dir=Path(td) / "m", profile="offline")
        eng = Engine(settings=cfg)
        eng.ensure_test_corpus_loaded()
        app = create_app(settings=cfg, engine=eng, start_worker=False)
        openapi = app.openapi()
        (PRODUCT / "reports" / "openapi.json").write_text(
            json.dumps(openapi, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        rep = eng.analyze(
            claim="This footage was recorded in Nagpur today. Pune metro line extension opened for passengers on 20 December 2026.",
            as_of="2026-12-25T12:00:00+05:30",
            fusion_policy="evidence_only",
            use_fixtures=True,
        )
        (PRODUCT / "reports" / "example.json").write_text(
            json.dumps(rep.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print("Exported schema, openapi.json, and example.json")


if __name__ == "__main__":
    main()
