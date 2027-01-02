// @ts-check
/**
 * Test entry: resolves the frontend base URL (default ../../frontend/, override ?base=...),
 * imports the test modules and runs them.
 */
import { run } from './runner.js';

const params = new URLSearchParams(location.search);
const base = new URL(params.get('base') || '../../frontend/', location.href).href;
const baseEl = document.getElementById('base');
if (baseEl) baseEl.textContent = base;

const SUITES = ['./test_core.js', './test_geometry.js', './test_data.js', './test_ui_logic.js', './test_profile.js', './test_insights.js'];
SUITES.push('./test_training.js');
SUITES.push('./test_cohorts.js');
SUITES.push('./test_player.js');
SUITES.push('./test_framebuffer.js');
SUITES.push('./test_explain.js');
SUITES.push('./test_whatif.js');
SUITES.push('./test_explain_population.js');
SUITES.push('./test_recorder.js');
SUITES.push('./test_patches.js');
SUITES.push('./test_featuremaps.js');
SUITES.push('./test_trainprobe.js');
SUITES.push('./test_resources.js');
SUITES.push('./test_settings.js');
SUITES.push('./test_settings_layout.js');
SUITES.push('./test_settings_paths.js');
SUITES.push('./test_update.js');
SUITES.push('./test_meters.js');
SUITES.push('./test_diagnostics.js');
SUITES.push('./test_player_health.js');
SUITES.push('./test_player_fp.js');
SUITES.push('./test_player_scans.js');
SUITES.push('./test_launcher.js');
SUITES.push('./test_launcher_browse.js');
SUITES.push('./test_scene_facts.js');
SUITES.push('./test_overnight_next.js');
SUITES.push('./test_night_menu.js');
SUITES.push('./test_run_menu.js');
SUITES.push('./test_seq_finder.js');
SUITES.push('./test_player_panes.js');
SUITES.push('./test_player_ref_lidar.js');
SUITES.push('./test_take_run.js');
SUITES.push('./test_training_run.js');
SUITES.push('./test_launcher_setups.js');
SUITES.push('./test_launcher_calm.js');
SUITES.push('./test_full_text.js');
SUITES.push('./test_log_search.js');
SUITES.push('./test_log_levels.js');
SUITES.push('./test_night_progress.js');
SUITES.push('./test_queries.js');
SUITES.push('./test_reference_metrics.js');
SUITES.push('./test_jobs.js');
SUITES.push('./test_ego_model.js');
SUITES.push('./test_aeb.js');
SUITES.push('./test_aeb_review.js');
SUITES.push('./test_radar_attrs.js');
SUITES.push('./test_negative_effects.js');
SUITES.push('./test_run_diff.js');
SUITES.push('./test_sensor_state.js');
SUITES.push('./test_sensor_state_races.js');
SUITES.push('./test_metrics.js');
SUITES.push('./test_metrics_range.js');
SUITES.push('./test_metrics_many.js');
SUITES.push('./test_metrics_weak.js');
SUITES.push('./test_metrics_report.js');
SUITES.push('./test_sets.js');
SUITES.push('./test_metrics_why.js');
SUITES.push('./test_mf_bridge.js');
SUITES.push('./test_nav_reload.js');
SUITES.push('./test_storage.js');
SUITES.push('./test_camera_dock.js');
SUITES.push('./test_surround.js');
SUITES.push('./test_camera_layout.js');
SUITES.push('./test_refpoints.js');
SUITES.push('./test_plugins.js');
SUITES.push('./test_registry.js');
SUITES.push('./test_scorecard.js');
SUITES.push('./test_compare_nights.js');
SUITES.push('./test_turning_card.js');
SUITES.push('./test_nav_fold.js');
SUITES.push('./test_debug_runs.js');
SUITES.push('./test_gt_quality.js');
SUITES.push('./test_scenarios.js');
SUITES.push('./test_head_training.js');
SUITES.push('./test_head_training_ledger.js');
SUITES.push('./test_head_training_slices.js');
SUITES.push('./test_head_training_heldout.js');
SUITES.push('./test_label_review.js');
SUITES.push('./test_label_path.js');
SUITES.push('./test_missing_labels.js');
SUITES.push('./test_data_quality.js');
SUITES.push('./test_performance.js');
SUITES.push('./test_tab_finder.js');
SUITES.push('./test_identity.js');
SUITES.push('./test_solution.js');
SUITES.push('./test_layouts.js');
SUITES.push('./test_gadgets.js');
SUITES.push('./test_gadgets_host.js');
SUITES.push('./test_gadgets_modules.js');
SUITES.push('./test_chart_lifecycle.js');
SUITES.push('./test_chart_lifecycle_tabs.js');
SUITES.push('./test_chart_lifecycle_ext.js');
SUITES.push('./test_result_layers.js');
SUITES.push('./test_result_layers_tracks.js');
SUITES.push('./test_result_layers_filter.js');
SUITES.push('./test_result_layers_picker.js');
SUITES.push('./test_result_layers_import.js');
SUITES.push('./test_storage_results.js');
SUITES.push('./test_dataset_versions.js');
SUITES.push('./test_docs.js');

(async () => {
  const out = /** @type {HTMLElement} */ (document.getElementById('results'));
  try {
    for (const s of SUITES) {
      const mod = await import(s);
      await mod.register(base);
    }
    await run(out);
  } catch (e) {
    out.textContent = `Failed to load tests: ${/** @type {any} */ (e).stack || e}`;
    /** @type {any} */ (window).__testResults = { total: 0, failed: 1, error: String(e) };
    document.title = 'FAIL (load error) · frontend tests';
  }
})();
