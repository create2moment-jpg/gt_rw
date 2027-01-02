// @ts-check
/**
 * The results of one evaluated model in the Sensor Player: the original data with the sensor state on, the boxes of this model alone, and only the
 * sequences it has results for in the sequence list. The one way there for the run menu, the Scorecard and "worst sequence".
 */
import { toast } from '../../components/ui.js';
import { firstRecording, recordingsOf } from './run_menu_logic.js';
import { CatalogueApi } from './result_layers_picker.js';
import { showRecording } from './scene_facts_open.js';
import { SensorStateApi } from './sensor_state_api.js';

/**
 * Throws the reason when the model has nothing to play; false = the player could not be opened (it said why).
 * @param {import('../registry.js').AppContext} ctx @param {string} model match set id
 * @param {{key?: string, title: string, recording?: string | null, frame?: number | null, beside?: string[], object?: string}} o object: stored key of an object to select there; frame: stored index of the frame to start at, when it starts at `recording`; beside: more models drawn with it (match set ids), on the sequences all have; key: its row in the run menu; recording: where to start (default: most evaluated frames)
 * @param {SensorStateApi} [api] @param {Pick<CatalogueApi, 'catalogue'>} [models] @returns {Promise<boolean>}
 */
export async function playModel(ctx, model, { key = '', title, recording = null, frame = null, beside = [], object = '' }, api = new SensorStateApi(ctx.client.base || ''), models = new CatalogueApi(ctx.client.base || '')) {
  const state = ctx.tabState('player');
  const catalogue = await models.catalogue();
  const first = firstRecording(catalogue, model);
  if (first.why) throw new Error(first.why);
  const own = recordingsOf(catalogue, model), more = beside.map((id) => new Set(recordingsOf(catalogue, id))), recordings = own.filter((r) => more.every((m) => m.has(r)));
  if (!recordings.length) throw new Error('these models have no sequence in common');
  const start = recording && (!beside.length || recordings.includes(recording)) ? recording : (recordings.includes(first.recording) ? first.recording : recordings[0]);
  state.resultLayersOpen = { recording: start, ids: [model, ...beside] };
  if (!await showRecording(ctx, start, api, { key, title, recordings }, start === recording ? frame : null, start === recording ? object : '')) { state.resultLayersOpen = null; return false; }
  toast(recordings.length === 1 ? beside.length ? 'These models have 1 sequence in common' : 'This run has 1 sequence' : `${recordings.length.toLocaleString('en-US')} sequences ${beside.length ? 'that all these models have' : 'of this run'}: choose one in the sequence list at the top`, 'info');
  return true;
}
