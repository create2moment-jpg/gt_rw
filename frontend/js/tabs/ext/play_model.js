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
 * @param {{key?: string, title: string, recording?: string | null}} o key: its row in the run menu; recording: where to start (default: most evaluated frames)
 * @param {SensorStateApi} [api] @param {Pick<CatalogueApi, 'catalogue'>} [models] @returns {Promise<boolean>}
 */
export async function playModel(ctx, model, { key = '', title, recording = null }, api = new SensorStateApi(ctx.client.base || ''), models = new CatalogueApi(ctx.client.base || '')) {
  const state = ctx.tabState('player');
  const catalogue = await models.catalogue();
  const first = firstRecording(catalogue, model);
  if (first.why) throw new Error(first.why);
  const start = recording || first.recording;
  state.resultLayersOpen = { recording: start, ids: [model] };
  const recordings = recordingsOf(catalogue, model);
  if (!await showRecording(ctx, start, api, { key, title, recordings })) { state.resultLayersOpen = null; return false; }
  toast(recordings.length === 1 ? 'This run has 1 sequence' : `${recordings.length.toLocaleString('en-US')} sequences of this run: choose one in the sequence list at the top`, 'info');
  return true;
}
