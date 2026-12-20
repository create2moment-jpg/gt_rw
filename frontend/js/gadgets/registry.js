// @ts-check
/**
 * The gadgets the workbench knows. A static table: a layout only ever names an id, the module is found here and nowhere else (never an
 * import() of a string that came from a file). To add a gadget: write js/gadgets/g_<name>.js (``export function mount(el, ctx, api)``) and add a
 * row below.
 *
 * @typedef {import('./host_logic.js').Need} Need
 * @typedef {import('./host_logic.js').Size} Size
 * @typedef {Object} GadgetInstance
 * @property {(snap: ReturnType<typeof import('./host_logic.js').snapshotFor>, signal: AbortSignal) => void | Promise<void>} update  may throw / reject; a rejected update shows the error card
 * @property {() => void} unmount
 * @property {() => void} [resize]
 *
 * @typedef {Object} GadgetApi
 * @property {string} tabId
 * @property {Size} size
 * @property {(text: string) => void} setTitle
 * @property {(tab: string) => void} openTab
 *
 * @typedef {Object} GadgetModule
 * @property {(el: HTMLElement, ctx: import('../tabs/registry.js').AppContext, api: GadgetApi) => GadgetInstance | Promise<GadgetInstance>} mount
 *
 * @typedef {Object} GadgetDef
 * @property {string} id
 * @property {string} title
 * @property {string} icon  one character
 * @property {Need[]} needs  what the gadget reads from the store; the host listens to these only
 * @property {Size} defaultSize
 * @property {(tabId: string) => boolean} [compatible]  absent = every tab
 * @property {boolean} [showsCamera]  shows the camera image: the camera dock steps aside while this gadget is on screen (bus 'gadgets-shown')
 * @property {() => Promise<GadgetModule>} load
 */
import { OWN_CAMERA_TABS } from '../components/cameraDock_logic.js';
import { isGadgetId } from './host_logic.js';

/** Tabs that never get a rail: Settings is where gadgets are managed and must stay as it is. */
export const NO_GADGET_TABS = ['settings'];

/** @type {Map<string, GadgetDef>} */
const GADGETS = new Map();
/** @param {GadgetDef} d */
const add = (d) => { GADGETS.set(d.id, Object.freeze(d)); };

add({
  id: 'camera', title: 'Camera (FC1 + boxes)', icon: '◫', needs: ['run', 'seq', 'frame', 'selection', 'filters'], defaultSize: 'm',
  // Detections and the Sensor Player already show the camera images
  compatible: (tab) => !OWN_CAMERA_TABS.includes(tab), showsCamera: true,
  load: () => import('./g_camera.js'),
});
add({
  id: 'bev_mini', title: 'BEV (mini)', icon: '◎', needs: ['run', 'seq', 'frame', 'selection', 'filters'], defaultSize: 'm',
  compatible: (tab) => !OWN_CAMERA_TABS.includes(tab),     // Detections and the Sensor Player have their own bird's-eye view
  load: () => import('./g_bev.js'),
});
add({
  id: 'frame', title: 'Frame card', icon: '▤', needs: ['run', 'seq', 'frame', 'selection'], defaultSize: 's',
  load: () => import('./g_frame.js'),
});

/** Does this tab get a gadget rail at all? @param {string} tabId */
export function tabSupportsGadgets(tabId) {
  return !NO_GADGET_TABS.includes(tabId);
}

/** The definition of an id, or undefined (unknown ids and anything that is not a plain id never reach the table). @param {unknown} id @returns {GadgetDef | undefined} */
export function gadgetDef(id) {
  return isGadgetId(id) ? GADGETS.get(id) : undefined;
}

/** Gadgets that may be placed on a tab. @param {string} tabId @returns {GadgetDef[]} */
export function gadgetsFor(tabId) {
  if (!tabSupportsGadgets(tabId)) return [];
  return Array.from(GADGETS.values()).filter((d) => !d.compatible || d.compatible(tabId));
}

export function allGadgets() {
  return Array.from(GADGETS.values());
}
