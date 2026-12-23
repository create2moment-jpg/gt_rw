// @ts-check
/** User mode / developer mode (Settings > Appearance). It only decides what is SHOWN: no protection, the backend's gates are the same in both. */
import { settings } from './settings.js';

export const DEVELOPER_KEY = 'appearance.developer_mode';
export const developerMode = () => settings.get(DEVELOPER_KEY, false) === true;
