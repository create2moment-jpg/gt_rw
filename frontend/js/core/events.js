// @ts-check
/**
 * Tiny event bus for app-wide, non-state signals (toasts, theme changes, focus requests).
 * Persistent state belongs in the store, not here.
 *
 * Event names used by the app:
 *   'toast'         {message: string, kind?: 'info'|'warn'|'error'}
 *   'theme'         'dark' | 'light'
 *   'focus-search'  undefined
 *   'frame-loaded'  {run, seq, index}
 *   'mode'          'api' | 'mock'
 */

/**
 * @typedef {Object} Emitter
 * @property {(type: string, fn: (payload: any) => void) => () => void} on
 * @property {(type: string, fn: (payload: any) => void) => void} off
 * @property {(type: string, payload?: any) => void} emit
 */

/** @returns {Emitter} */
export function createEmitter() {
  /** @type {Map<string, Set<(payload: any) => void>>} */
  const map = new Map();
  return {
    on(type, fn) {
      let set = map.get(type);
      if (!set) map.set(type, (set = new Set()));
      set.add(fn);
      return () => set && set.delete(fn);
    },
    off(type, fn) {
      map.get(type)?.delete(fn);
    },
    emit(type, payload) {
      const set = map.get(type);
      if (!set) return;
      for (const fn of Array.from(set)) {
        try {
          fn(payload);
        } catch (e) {
          console.error(`event handler for ${type} failed`, e);
        }
      }
    },
  };
}

export const bus = createEmitter();
