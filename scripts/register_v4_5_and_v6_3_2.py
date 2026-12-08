"""Register immutable candidate versions emos-phys-ai-v4.5 and kelly-multi-strict-v6.3.2 (is_active=False).

Does NOT modify or deactivate the currently active live model/strategy in data/weather_quant.db.
"""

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
    v6_3_2_multi_kelly_strict_manifest,
)

MODEL_VERSION_V4_5 = "emos-phys-ai-v4.5"
BASE_MODEL_VERSION = "emos-phys-ai-v4.4"


async def main() -> None:
    db_path = ROOT / "data" / "weather_quant.db"
    db = Database(str(db_path))
    await db.initialize()
    try:
        models = {m.model_version: m for m in await db.list_model_versions()}
        strategies = {s.strategy_version: s for s in await db.list_strategy_versions()}
        active_models_before = sorted(m.model_version for m in models.values() if m.is_active)
        active_strats_before = sorted(s.strategy_version for s in strategies.values() if s.is_active)

        base_v44 = models.get(BASE_MODEL_VERSION)
        if base_v44 is None:
            raise RuntimeError(f"Base model {BASE_MODEL_VERSION!r} not found in {db_path}")

        now = datetime.now(timezone.utc)
        v45_cfg = dict(base_v44.config_json or {})
        v45_cfg["use_v4_5_intraday_nowcast"] = True
        v45_cfg["max_pre_close_nowcast_weight"] = 0.965

        v45_rec = base_v44.model_copy(
            update={
                "model_version": MODEL_VERSION_V4_5,
                "description": (
                    "P0 #1 Intraday Nowcast Upgrade on top of v4.4: blends shadow AI hourly_std_c (w=0.50), "
                    "eliminates double-LAMP shift, damps dT/dt extrapolation (scale=0.35, decay=1.8h), "
                    "tightens future obs noise (0.25x, 1500 sims, alpha=1e-4) and raises post-peak cap to 0.995 "
                    "when lock_probability >= 0.98 & cushion >= 1.0C"
                ),
                "config_json": v45_cfg,
                "is_active": False,
                "created_at_utc": now,
            }
        )

        if MODEL_VERSION_V4_5 in models:
            print(f"[SKIP] Model {MODEL_VERSION_V4_5} already registered.")
        else:
            await register_model_version(db, v45_rec, activate=False)
            print(f"[OK] Registered immutable model {MODEL_VERSION_V4_5} (is_active=False).")

        store = StrategyStore(db)
        await store.ensure_schema()
        strat_manifest = v6_3_2_multi_kelly_strict_manifest(now)
        await store.register_strategy_version(strat_manifest)
        print(f"[OK] Registered immutable strategy {strat_manifest.strategy_version} (is_active=False).")

        # Verify live active versions were NOT changed
        models_after = await db.list_model_versions()
        strats_after = await db.list_strategy_versions()
        active_models_after = sorted(m.model_version for m in models_after if m.is_active)
        active_strats_after = sorted(s.strategy_version for s in strats_after if s.is_active)

        assert active_models_before == active_models_after, (
            f"Active models changed unexpectedly: {active_models_before} -> {active_models_after}"
        )
        assert active_strats_before == active_strats_after, (
            f"Active strategies changed unexpectedly: {active_strats_before} -> {active_strats_after}"
        )
        print(
            f"[VERIFIED] Live active versions untouched: "
            f"model={active_models_after}, strategy={active_strats_after}"
        )
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
