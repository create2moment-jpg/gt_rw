// @ts-check
/** The state of one label rule on the page GT quality (judged or not, the range) and the buttons that start judging in the player. Empty while the plug-in label_review is off. */
import { h, isAbortError } from '../../core/util.js';
import { LabelReviewApi } from './label_review_api.js';
import { LABEL_RULES, goOnText, limitsOf, stateText, usageText } from './label_review_logic.js';

const SOURCE = 'gt_quality';

/** Judge in the player until the user goes to another tab, however that happens. A player that is only rebuilt (theme, layout) goes on. @param {import('../registry.js').AppContext} ctx @param {import('./label_review_api.js').Want} want */
function startReview(ctx, want) {
  const player = ctx.tabState('player');
  player.labelReview = want;
  ctx.navigate('player');
  const stop = ctx.store.subscribe((s) => {
    if (s.tab === 'player') return;
    stop();
    if (player.labelReview === want) player.labelReview = null;
  }, (s) => [s.tab]);
}

/**
 * @param {import('../registry.js').AppContext} ctx @param {{rule: string, label_kind: string | null}} of @param {AbortSignal} signal @param {LabelReviewApi} [api]
 * @returns {HTMLElement} filled when the answer is there
 */
export function reviewLine(ctx, { rule, label_kind }, signal, api = new LabelReviewApi(ctx.client.base || '')) {
  const host = h('div', { class: 'gq-judge', hidden: true });
  if (!LABEL_RULES.has(rule)) return host;
  const start = (/** @type {'random' | 'largest'} */ order) => startReview(ctx, { source: SOURCE, rule, label_kind, order });
  const fill = async () => {
    try {
      const r = (await api.ask('summary', { source: SOURCE }, signal)).rules.find((/** @type {any} */ x) => x.rule === rule && x.label_kind === label_kind);
      if (!r || signal.aborted) return;
      const go = goOnText(r.summary), hints = [r.summary.range ? usageText(r.usage) : '', ...limitsOf(r)].filter(Boolean);
      host.replaceChildren(h('p', null, h('b', null, stateText(r.summary))), ...hints.map((t) => h('p', { class: 'cg-dim' }, t)),
        h('div', { class: 'gq-cases' }, go ? h('button', { type: 'button', class: 'btn btn-primary', title: 'One case of each sequence, drawn at random: only these can give a share', onclick: () => start('random') }, go) : '',
          r.fired ? h('button', { type: 'button', class: 'btn', title: 'The most striking cases, to find wrong labels quickly. They give no share', onclick: () => start('largest') }, 'Largest first') : ''));
    } catch (err) {
      if (signal.aborted || isAbortError(err) || (/** @type {any} */ (err).status === 404)) return;          // 404: switched off, the page is as without it
      host.replaceChildren(h('p', { role: 'alert' }, `The answers cannot be read: ${/** @type {any} */ (err).message || err} `, h('button', { type: 'button', class: 'btn btn-sm', onclick: () => { void fill(); } }, 'Try again')));
    }
    host.hidden = false;
  };
  void fill();
  return host;
}
