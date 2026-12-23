// @ts-check
/**
 * Global keyboard shortcuts. Ignored while typing in inputs (except Escape, which blurs).
 *
 *   Left / Right       previous / next frame        (Shift: 10 frames)
 *   Home / End         first / last frame
 *   Space              play / pause
 *   [ / ]              previous / next decoder layer
 *   /                  focus the search box of the current tab
 *   Esc                clear selection (or leave the focused input)
 *   1..9, 0            switch tab
 *   b                  bookmark current selection
 *   Shift+R            reload data (re-scan the runs, reload the current view)
 *   t                  toggle theme
 *   c                  show / hide the camera dock
 *   ?                  shortcut help
 */

/**
 * @typedef {Object} ShortcutHandlers
 * @property {(delta: number) => void} step
 * @property {(where: 'first' | 'last') => void} jump
 * @property {() => void} togglePlay
 * @property {(delta: number) => void} layer
 * @property {() => void} focusSearch
 * @property {() => void} clearSelection
 * @property {(key: string) => void} tabKey
 * @property {() => void} bookmark
 * @property {() => void} toggleTheme
 * @property {() => void} [reload]
 * @property {() => void} [cameraDock]
 * @property {() => void} help
 */

/** @param {EventTarget | null} t */
export function isTypingTarget(t) {
  const el = /** @type {HTMLElement | null} */ (t);
  if (!el || !el.tagName) return false;
  const tag = el.tagName;
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (tag === 'INPUT') {
    const type = /** @type {HTMLInputElement} */ (el).type;
    return !['checkbox', 'radio', 'button', 'range'].includes(type);
  }
  return !!el.isContentEditable;
}

/**
 * Map a key event to an action name (pure, testable).
 * @param {{key: string, shiftKey?: boolean, ctrlKey?: boolean, metaKey?: boolean, altKey?: boolean}} e
 * @returns {string | null}
 */
export function actionForKey(e) {
  if (e.ctrlKey || e.metaKey || e.altKey) return null;
  switch (e.key) {
    case 'ArrowLeft': return e.shiftKey ? 'step:-10' : 'step:-1';
    case 'ArrowRight': return e.shiftKey ? 'step:10' : 'step:1';
    case 'Home': return 'jump:first';
    case 'End': return 'jump:last';
    case ' ': return 'play';
    case '[': return 'layer:-1';
    case ']': return 'layer:1';
    case '/': return 'search';
    case 'Escape': return 'escape';
    case 'b': return 'bookmark';
    case 'R': return e.shiftKey ? 'reload' : null;
    case 't': return 'theme';
    case 'c': return 'camera';
    case '?': return 'help';
    default:
      if (/^[0-9]$/.test(e.key)) return `tab:${e.key}`;
      return null;
  }
}

/**
 * @param {ShortcutHandlers} hd
 * @returns {() => void} uninstall
 */
export function installShortcuts(hd) {
  /** @param {KeyboardEvent} e */
  const onKey = (e) => {
    const typing = isTypingTarget(e.target);
    if (typing) {
      if (e.key === 'Escape') /** @type {HTMLElement} */ (e.target).blur();
      return;
    }
    if (e.defaultPrevented) return;
    const a = actionForKey(e);
    if (!a) return;
    // Let focused buttons and the heads of foldable parts handle Space themselves.
    if (a === 'play' && e.target instanceof HTMLElement && e.target.matches('button, summary')) return;
    const [name, arg] = a.split(':');
    switch (name) {
      case 'step': hd.step(Number(arg)); break;
      case 'jump': hd.jump(/** @type {any} */ (arg)); break;
      case 'play': hd.togglePlay(); break;
      case 'layer': hd.layer(Number(arg)); break;
      case 'search': hd.focusSearch(); break;
      case 'escape': hd.clearSelection(); break;
      case 'tab': hd.tabKey(arg); break;
      case 'bookmark': hd.bookmark(); break;
      case 'theme': hd.toggleTheme(); break;
      case 'reload': if (!hd.reload) return; hd.reload(); break;
      case 'camera': if (!hd.cameraDock) return; hd.cameraDock(); break;
      case 'help': hd.help(); break;
      default: return;
    }
    e.preventDefault();
  };
  window.addEventListener('keydown', onKey);
  return () => window.removeEventListener('keydown', onKey);
}
