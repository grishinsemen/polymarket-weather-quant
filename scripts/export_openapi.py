"""Export the live FastAPI OpenAPI 3.x specification to docs/api/openapi.yaml."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_SRC = REPO_ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from weather_quant.api.app import create_app  # noqa: E402


def main() -> None:
    app = create_app()
    schema = app.openapi()
    output_path = REPO_ROOT / "docs" / "api" / "openapi.yaml"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(
            schema,
            fh,
            sort_keys=False,
            allow_unicode=True,
            width=120,
        )
    paths_count = len(schema.get("paths", {}))
    schemas_count = len(schema.get("components", {}).get("schemas", {}))
    print(f"Exported OpenAPI spec to {output_path} ({paths_count} paths, {schemas_count} schemas)")


if __name__ == "__main__":
    main()
