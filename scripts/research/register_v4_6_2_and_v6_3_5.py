"""Register candidate models (v4.6.2, v4.6.3) and strategies (v6.3.5, v6.4.1) with is_active=False."""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from weather_quant.domain.models import ModelVersionRecord
from weather_quant.ml.quantile_mos import register_model_version
from weather_quant.storage.database import Database
from weather_quant.strategy.engine import (
    StrategyStore,
    v6_3_5_multi_kelly_strict_manifest,
    v6_4_1_multi_kelly_strict_manifest,
)


async def main() -> None:
    db = Database(str(ROOT / "data" / "weather_quant.db"))
    await db.initialize()
    try:
        models = {m.model_version: m for m in await db.list_model_versions()}
        v461 = models.get("emos-phys-ai-v4.6.1")
        if v461 is None:
            raise RuntimeError("Base model emos-phys-ai-v4.6.1 not found in data/weather_quant.db")

        now = datetime.now(timezone.utc)
        cfg_462 = {
            **dict(v461.config_json or {}),
            "dedupe_nbm_anchor": True,
            "skip_legacy_lamp_shift": True,
            "use_log_opinion_nowcast_blend": True,
        }
        m462 = ModelVersionRecord(
            model_version="emos-phys-ai-v4.6.2",
            model_type=v461.model_type,
            description=(
                "v4.6.2 P0+LogPool: v4.6.1 + NBM anchor deduplication, skip_legacy_lamp_shift=True, "
                "and log-opinion nowcast blending"
            ),
            feature_schema_hash=v461.feature_schema_hash,
            config_json=cfg_462,
            is_active=False,
            created_at_utc=now,
        )
        existing_models = {r.model_version for r in await db.list_model_versions()}
        if m462.model_version not in existing_models:
            await register_model_version(db, m462, activate=False)

        cfg_464 = {
            **cfg_462,
            "use_v4_5_intraday_nowcast": True,
        }
        m464 = ModelVersionRecord(
            model_version="emos-phys-ai-v4.6.4",
            model_type=v461.model_type,
            description=(
                "v4.6.4 Clean Intraday: v4.6.2 + use_v4_5_intraday_nowcast=True "
                "(keeps horizon_sigma_floor=0.90 and d1_boundary_corr=0.0 intact)"
            ),
            feature_schema_hash=v461.feature_schema_hash,
            config_json=cfg_464,
            is_active=False,
            created_at_utc=now,
        )
        if m464.model_version not in existing_models:
            await register_model_version(db, m464, activate=False)

        store = StrategyStore(db)
        await store.ensure_schema()
        await store.register_strategy_version(v6_3_5_multi_kelly_strict_manifest(now))
        await store.register_strategy_version(v6_4_1_multi_kelly_strict_manifest(now))

        print("Registered (all is_active=False):")
        for mv in ("emos-phys-ai-v4.6.1", "emos-phys-ai-v4.6.2", "emos-phys-ai-v4.6.4"):
            rec = next(r for r in await db.list_model_versions() if r.model_version == mv)
            print(f"  MODEL {rec.model_version} active={rec.is_active}")
        for sv in ("kelly-multi-strict-v6.3.3", "kelly-multi-strict-v6.3.5", "kelly-multi-strict-v6.4.1"):
            rec_s = next(r for r in await db.list_strategy_versions() if r.strategy_version == sv)
            print(f"  STRAT {rec_s.strategy_version} active={rec_s.is_active}")
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
