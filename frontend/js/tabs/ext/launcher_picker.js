// @ts-check
/**
 * Run Control, the command list: a search box "What do you want to do?" above the last used commands and the closed groups; typing shows one
 * flat list, best match first (searchCommands). Arrow keys move, Enter takes the first or the focused one, Esc clears the text and then closes.
 */
import { h, clear } from '../../core/util.js';
import { groupCommands } from './launcher_logic.js';
import { listedCommands, searchCommands, topCommands } from './launcher_calm_logic.js';

/** @typedef {import('./launcher_logic.js').LCommand} LCommand */

/**
 * @param {{commands: LCommand[], current: string, choose: (id: string) => void, close: (() => void) | null, developer?: boolean}} o ``close`` null = there is no form to go back to
 * @returns {{el: HTMLElement, focus: () => void}}
 */
export function commandPicker(o) {
  const listed = listedCommands(o.commands, o.developer !== false);
  const row = (/** @type {LCommand} */ c) => h('button', {
    type: 'button', class: `lc-cmd ${c.id === o.current ? 'on' : ''}`, 'aria-current': c.id === o.current ? 'true' : null, title: c.description, dataset: { command: c.id },
    onclick: () => o.choose(c.id),
  }, h('span', { class: 'lc-cmd-main' }, h('span', { class: 'lc-cmd-title' }, c.title, listed.includes(c) ? null : h('span', { class: 'lc-tag' }, 'developer command')), goalLine(c)),
  h('span', { class: 'lc-cmd-dur' }, c.duration));
  const search = /** @type {HTMLInputElement} */ (h('input', { type: 'search', class: 'input lc-cmd-search', placeholder: 'What do you want to do?', 'aria-label': 'What do you want to do?',
    spellcheck: 'false', autocomplete: 'off', oninput: () => draw() }));
  const list = h('div', { class: 'lc-cmd-found' });
  const el = h('div', { class: 'lc-picker', role: 'search' }, search, list);

  const all = () => {
    const top = topCommands(listed);
    return [h('div', { class: 'lc-group' }, top.label), h('div', { class: 'lc-cmdlist' }, top.commands.map(row)),
      h('div', { class: 'lc-group' }, listed.length < searchCommands(o.commands, '').length ? 'Daily commands (search by name for the others)' : 'All commands'),
      ...groupCommands(listed).map((g) => h('details', { class: 'lc-cmdgroup', name: 'lc-cmdgroup' },
        h('summary', null, h('span', null, g.group), h('span', { class: 'lc-cmd-dur' }, String(g.commands.length))),
        h('div', { class: 'lc-cmdlist' }, g.commands.map(row))))];
  };
  const reset = () => { search.value = ''; draw(); search.focus(); };
  const draw = () => {
    const q = search.value.trim();
    clear(list);
    if (!q) { list.append(...all()); return; }
    const found = searchCommands(o.commands, q);
    if (found.length) list.append(h('div', { class: 'lc-cmdlist' }, found.map(row)));
    else {
      list.append(h('div', { class: 'lc-cmd-none', role: 'status' }, `No command for "${q}"`, ' ',
        h('button', { type: 'button', class: 'lc-more', onclick: reset }, 'Show all')));
    }
  };

  el.addEventListener('keydown', (e) => {
    if (e.isComposing) return;
    if (e.key === 'Escape') {
      if (!search.value && !o.close) return;
      e.preventDefault();
      e.stopPropagation();   // the global shortcuts take the focus out of a text field on Esc: the next Esc would not come here
      if (search.value) reset(); else if (o.close) o.close();
      return;
    }
    const shown = /** @type {HTMLElement[]} */ ([...list.querySelectorAll('.lc-cmd, .lc-cmdgroup > summary')].filter((x) => {
      const group = x.closest('details');
      return !group || group.open || x.parentElement === group;   // what stands in a closed group is not on the page
    }));
    const at = shown.indexOf(/** @type {HTMLElement} */ (document.activeElement));
    if (e.key === 'ArrowDown') { e.preventDefault(); shown[Math.min(at + 1, shown.length - 1)]?.focus(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); (at > 0 ? shown[at - 1] : search).focus(); }
    else if (e.key === 'Enter' && e.target === search) {
      e.preventDefault();
      if (search.value.trim() && shown[0]) shown[0].click();
    }
  });
  draw();
  return { el, focus: () => search.focus() };
}

/** What you get from a command, in small text under its title. @param {LCommand} c */
export function goalLine(c) {
  const goal = /** @type {any} */ (c).goal;
  return goal ? h('span', { class: 'lc-cmd-goal' }, goal) : null;
}
