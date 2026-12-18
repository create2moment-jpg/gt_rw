"""Evidence platform: query-first evaluation over a versioned, materialised evidence layer.

Pipeline (owner brief docs/research/briefs/sensor_state_evaluation_platform_prompt.md, design
docs/architecture/EVIDENCE_PLATFORM_DESIGN.md §3):

    bundles --DatasetAdapter--> SourceBundle
            --StateExtractor--> scene_state / frame_state / object_state / track_state, prediction
            --MatchingEngine--> match (versioned by match_config)
            --EvaluationEngine--> evaluation_record
            --FpEnricher-------> fp_forensics (categories + context)
            --stores (SQLite)--> artifacts/evidence/<dataset_version>/evidence.sqlite + manifest.json
            --QueryEngine------> read-only SQL, cohort metrics, FP forensics (analysis.py)

Domain and analysis code depend on the protocols in ``domain.py`` and on plain SQL through a
``QueryEngine``; only ``stores.py`` knows about sqlite3 (brief §11). Python stdlib only.

Versions: every derived artifact records these (brief §12). Bump a version when the output of the
corresponding stage changes; the content-based cache then recomputes exactly the affected stages.
"""
from __future__ import annotations

EVIDENCE_SCHEMA_VERSION = "1.0.0"   # tables/columns (schemas/evidence_v1.md)
EXTRACTOR_VERSION = "1.0.0"         # scene/frame/object/track state + prediction extraction
MATCHER_VERSION = "1.0.0"           # match strategies
EVALUATOR_VERSION = "1.0.0"         # evaluation_record (errors, ID switches)
ENRICHMENT_VERSION = "1.2.0"        # fp_forensics (categories, context; 1.2: fov edges by camera sector, radar disagreement)
SIGNATURE_STAGE_VERSION = "1.0.0"   # fp_signature rows (sig:<model>:<config> stage; plus explain SIGNATURE_VERSION)
MANIFEST_SCHEMA = "gtdebug.evidence.manifest"
COHORT_SCHEMA = "gtdebug.evidence.cohort"


def versions() -> dict:
    return {"evidence_schema": EVIDENCE_SCHEMA_VERSION, "extractor": EXTRACTOR_VERSION,
            "matcher": MATCHER_VERSION, "evaluator": EVALUATOR_VERSION, "enrichment": ENRICHMENT_VERSION}
