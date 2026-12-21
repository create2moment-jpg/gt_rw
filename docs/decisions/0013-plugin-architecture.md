# 0013: Plugin architecture, configurator and supplier separation

- **Status:** Proposed (owner request 2026-12-21: "separate my employer code and the tool related code so that it becomes
  independent of supplier code and can be used for other features and functions; a plugin type design ... a configurator
  module with default configs; SOLID and separation of concerns; keep our sparse detection as the example solution").
- **Design:** [docs/architecture/PRODUCT_ARCHITECTURE.md](../architecture/PRODUCT_ARCHITECTURE.md).
- **Plan:** [roadmap/PLUGIN_MIGRATION_PLAN.md](../../roadmap/PLUGIN_MIGRATION_PLAN.md).
- **Changes to the reference:** none.

## Context
- All supplier imports are already confined to `adapters/capture` (about 105 lazy imports in 18 files) and the backend
  reads only bundles. But supplier and model-family knowledge leaked into the backend core as constants (config names,
  radar constants, camera model, loss profiles, class lists, Loomy source kinds), the schema carries 1v5r semantics, and
  the registries are static lists. There are about 12 infra → domain import violations.
- The workbench is meant to become a product (BACKLOG PR1-PR11) and to be maintained by Copilot after the handover.

## Decision
1. **Layers L0-L4** (contracts, kernel, domain plugins, integration plugins, solutions); dependencies point inward,
   enforced by stdlib AST tests and a supplier-name denylist scan.
2. **Plugins** are locally installed Python packages with a `plugin.toml` manifest, discovered by the entry-point group
   `gtwb.plugins` plus a configured local directory. Kinds: task, model_family, sensor, camera_model, application,
   dataset, integration, kernel feature. Contributions go to typed extension points (`typing.Protocol`s in `gtwb.api`).
3. **Capture** splits into a kernel and the Protocols `ModelRuntime`, `DataSource`, `BatchAdapter`, `HookBinding`,
   `Tap`, `Intervention`. Supplier specifics (including private supplier functions and `isinstance` checks) live only
   in the integration plugin.
4. **Bundle schema** = core + plugin-owned namespaces with their own semver; existing bundles load unchanged (legacy
   path tables); v1 frozen with a compatibility test.
5. **Configurator** extends the settings registry with two layers, `plugin defaults < solution profile`, below the
   existing ones. A solution profile composes plugins and overrides; the effective config (with source layer per key)
   and its hash are recorded in every run. Validation problems carry an in-GUI fix action.
6. **Security** guarantees are unchanged and centralised: the kernel owns the only process runner and the gates;
   integration plugins declare commands as data.
7. **Migration** is a strangler in phases (plan file), behaviour-preserving, each phase green and shippable; the repo
   split into a product and a private integration repository is the last step and needs PR1 (employer's answer).

## Alternatives considered
- **Keep one repo, hide supplier code behind feature flags:** cheapest, but supplier names and constants stay in the
  product, so it fails goal 1 and PR2.
- **Microservices per plugin:** strong isolation but needless operations cost for a single-user, loopback tool; the
  bundle file format and the existing process boundary (Run Control → commands) already give the isolation that
  matters.
- **A generic framework (pluggy, stevedore, import-linter):** would work; entry points + Protocols + AST tests cover the
  need with the standard library (decision 0003: no new dependency without the owner's OK). Re-evaluate if the hook
  calling convention grows beyond "list of contributions".

## Consequences
- Every static registry becomes discovery; tab and study gating becomes data (`needs` tokens).
- `run_capture.py` and `launcher.py` shrink as their supplier parts move out (this replaces handover step H5).
- A public demo integration is needed to prove independence (BACKLOG PR3).
- Cost: several sessions; capture phases need the bit-identity check on the A6000.
