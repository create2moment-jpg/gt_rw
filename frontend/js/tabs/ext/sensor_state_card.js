// @ts-check
/**
 * Facts card of the selected object (Sensor Player, sensor state layer): a headline in plain words, the claimed point counts next to the
 * counts in the drawn box, the track over the recording as small strips with the play head (click = jump), and every stored fact by
 * group with unit, meaning on hover and the reason for each unknown value. Without a selection: the recording and the frame.
 */
import { h, clear, isAbortError, rafCoalesce } from '../../core/util.js';
import { palette, withAlpha } from '../../core/colors.js';
import { claimCheck, errorText, factGroups, formatCell } from './sensor_state_logic.js';
import { MODES, PALETTE, UNKNOWN_COLOR, boxLook, ofText, onExtension, trackSeries } from './sensor_state_model.js';
import { contentOf, sensorRows, splitRows, sourceText } from './sets_logic.js';
import { GROUPS, OPEN_GROUPS, SKIP, factMeaning, factName, laneText, plainValue } from './sensor_state_facts.js';

/** @typedef {import('./sensor_state_model.js').Row} Row */

const CACHE = 200;           // details kept in memory (one is about 5 KB)
const LABEL_W = 58;

export class FactsCard {
  /**
   * @param {HTMLElement} host
   * @param {{ctx: any, api: any, st: any, theme: () => 'dark' | 'light', env: () => any, selectKey: (k: string) => void, seek: (stored: number) => void}} o
   */
  constructor(host, o) {
    this.o = o;
    this.host = host;
    this.head = h('div', { class: 'ss-head' });
    this.claims = h('div', { class: 'ss-claims' });
    this.strip = new TrackStrip(o);
    this.facts = h('div', { class: 'ss-facts' });
    host.append(this.head, this.claims, this.strip.root, this.facts);
    /** @type {Map<string, any>} */
    this.cache = new Map();
    /** @type {Row | null} */
    this.row = null;
    this.key = '';
    /** the object whose details are on their way @type {string} */
    this.pending = '';
    /** @type {AbortController | null} */
    this.ctl = null;
  }

  /** The set the facts on screen were made with: the screen has one (the bar of the player); '' = as built. */
  chosen() { return this.o.env().sensorSet || ''; }

  /** The set of the screen changed: nothing of the old set is kept. */
  forget() {
    this.cache.clear();
    this.key = '';
    this.pending = '';
    if (this.ctl) this.ctl.abort();
  }

  destroy() {
    if (this.ctl) this.ctl.abort();
    this.strip.destroy();
  }

  /** @param {number | null} gtId selected box @param {Row | null} row its stored row, null = the store has none */
  render(gtId, row) {
    this.row = row;
    this.gtId = gtId;
    clear(this.head);
    if (gtId === null || !row) {
      this.key = '';
      this.pending = '';
      if (this.ctl) this.ctl.abort();
      clear(this.claims);
      clear(this.facts);
      this.strip.set(null);
      if (gtId !== null) this.head.append(h('div', { class: 'ss-title' }, 'No stored facts'), h('p', { class: 'dim' }, 'The store has no row for this box: it was added to the labels later, or this run uses other labels.'));
      else this.renderFrame();
      return;
    }
    this.renderHead(row);
    this.renderClaims();
    this.strip.set(row);
    this.loadFacts(row);
  }

  /** Nothing selected: what is on screen, and how to go on. */
  renderFrame() {
    const e = this.o.env();
    const rec = e.link ? e.recordings.get(e.link.recording_key) || {} : {};
    const pose = e.cur && e.link ? e.link.ego.find((/** @type {any} */ x) => x.frame_index === e.cur.at) : null;
    /** @type {[string, any][]} */
    const rows = [['objects here', e.cur ? e.cur.rows.length : null], ['in the recording', rec.objects], ['our speed', pose && pose.ego_speed_m_s !== null ? `${pose.ego_speed_m_s.toFixed(1)} m/s` : null],
      ['labels', rec.label_kind], ['road', [rec.road_type, rec.is_intersection === 'yes' ? 'intersection' : null].filter(Boolean).join(', ') || null],
      ['time, sky', [rec.time_of_day, rec.sky].filter(Boolean).join(', ') || null], ['radar', rec.radar_generation]];
    this.head.append(h('div', { class: 'ss-title' }, 'This frame'), h('dl', { class: 'ss-kv' }, rows.flatMap(([k, v]) => [h('dt', null, k), h('dd', v === null || v === undefined ? { class: 'ss-unknown' } : null, v === null || v === undefined ? 'unknown' : String(v))])),
      h('p', { class: 'ss-hint' }, 'Click a box to check its facts. ', h('kbd', null, ','), ' ', h('kbd', null, '.'), ' step through the objects by distance, ', h('kbd', null, 'o'), ' opens the table, ', h('kbd', null, 'v'), ' changes the colours.'));
  }

  /** @param {Row} row */
  renderHead(row) {
    const e = this.o.env(), th = this.o.theme();
    const look = boxLook(MODES[0], row, th);
    const vis = row.camera_visibility;
    const cat = (MODES[0].cats || []).find((c) => c.id === vis);
    const hider = row.hidden_by_object_key ? e.facts.byKey.get(row.hidden_by_object_key) : null;
    const share = row.hidden_by_traffic_share;
    const judged = ofText(e.setInfo, e.judged || []);
    this.head.append(
      h('div', { class: 'ss-title' }, h('span', null, row.class || 'object'), h('span', { class: 'ss-sub mono', title: `track ${row.track_id ?? 'unknown'}` }, row.track_id ? `track …${String(row.track_id).slice(-5)}` : 'no track')),
      h('div', { class: 'ss-verdict', title: `${factMeaning('camera_visibility')}${e.setInfo ? ` Seen with the sensor set ${e.setInfo.name}.` : judged ? ` Judged ${judged} only.` : ''}` }, h('span', { class: `ss-swatch${look.dash ? ' dashed' : ''}`, style: `--c:${look.color}` }), h('b', null, cat ? cat.label : 'visibility unknown'),
        judged ? h('span', { class: 'dim ss-judged' }, judged) : null,
        typeof share === 'number' && share > 0 ? h('span', { class: 'dim' }, `${Math.round(share * 100)} % covered`) : null));
    if (hider && share > 0) {
      this.head.append(h('button', { class: 'ss-hider', type: 'button', title: 'Select the box in front (key i)', onclick: () => this.o.selectKey(hider.object_key) },
        `behind ${hider.class} at ${fmt(hider.distance_m, 1)} m`, h('span', { 'aria-hidden': 'true' }, '→')));
    }
    const lane = row.road_place === 'lane' ? laneText(row.lane_rel) : plainValue(row.road_place);
    const tile = (/** @type {string} */ k, /** @type {any} */ v, /** @type {string} */ unit, /** @type {string} */ col) => h('div', { class: 'ss-tile', title: factMeaning(col) }, h('span', null, k),
      v === null || v === undefined ? h('b', { class: 'ss-unknown' }, 'unknown') : h('b', null, v, unit ? h('i', null, unit) : null));
    this.head.append(h('div', { class: 'ss-tiles' }, tile('distance', num(row.distance_m, 1), 'm', 'distance_m'), tile('speed', num(row.speed_m_s, 1), 'm/s', 'speed_m_s'),
      tile('road place', lane, '', 'road_place'), tile('direction', plainValue(row.direction), '', 'direction')));
    if (onExtension(row)) this.head.append(h('div', { class: 'ss-ext', title: factMeaning('path_beyond_m') }, `Road place on the extension, ${fmt(row.path_beyond_m, 1)} m past the path we drove: a weaker estimate`));
  }

  /** Stored counts, the counts in the drawn box, and why they differ. */
  renderClaims() {
    clear(this.claims);
    const { counts } = this.o.env();
    const list = Object.values(counts || {});
    if (!this.row || !list.length) return;
    const checks = list.map((c) => ({ c, r: c.off ? null : claimCheck(c.kind, c.stored, { count: c.count, ruleCount: c.ruleCount }, c.params, c.thin) }));
    this.claims.append(h('table', { class: 'ss-claim' }, h('thead', null, h('tr', null, h('th', null, 'Points inside'), h('th', { title: 'What the store says' }, 'stored'), h('th', { title: 'Counted here in the box as drawn' }, 'in the box'),
      h('th', { title: 'Counted here with the rule of the store: enlarged box, for lidar without the ground' }, 'same rule'))),
    h('tbody', null, checks.map(({ c, r }) => !r ? h('tr', { class: 'ss-off' }, h('td', null, h('span', { class: `ss-dot ss-dot-${c.kind}` }), c.kind), h('td', { colspan: '3', class: 'dim' }, 'not in this set')) : h('tr', null, h('td', null, h('span', { class: `ss-dot ss-dot-${c.kind}` }), c.kind, c.partial ? h('small', { class: 'dim', title: 'The player has one cloud of all radars: this count is of all radars, not only those of the set.' }, ' all radars') : null),
      h('td', r.stored === null ? { class: 'ss-unknown' } : null, r.stored === null ? 'unknown' : String(r.stored)), h('td', null, String(r.drawn)),
      h('td', { class: r.ruleCount === null || r.stored === null ? '' : r.ruleCount === r.stored ? 'ss-ok' : 'ss-diff' }, r.ruleCount === null ? '—' : `${r.ruleCount}${r.stored === null ? '' : r.ruleCount === r.stored ? ' ✓' : ' ≠'}`))))));
    if (list.some((c) => c.kind === 'radar' && !c.off && c.count > 0)) this.claims.append(h('p', { class: 'dim' }, 'The radar points of the box are orange in the views, also those above or below it: radar measures height only roughly, so height does not count.'));
    const why = [...new Set(checks.flatMap(({ r }) => (r ? r.reasons : [])))];
    if (why.length) this.claims.append(h('details', { class: 'ss-why' }, h('summary', null, 'Why the counts differ'), h('ul', null, why.map((x) => h('li', null, x)))));
  }

  /** @param {Row} row */
  async loadFacts(row) {
    const k = row.object_key, same = this.key === k, set = this.chosen(), ck = `${k}|${set}`;
    this.key = k;
    const hit = this.cache.get(ck);
    if (hit) { this.pending = ''; if (this.ctl) this.ctl.abort(); this.renderFacts(hit); return; }
    if (same && this.pending === ck) return;                      // asked already: a redraw does not start the request again
    if (this.ctl) this.ctl.abort();
    const ctl = (this.ctl = new AbortController());
    this.pending = ck;
    // the facts of the object before are not the facts of this one: say so until the answer comes
    clear(this.facts);
    this.facts.append(h('p', { class: 'ss-hint', role: 'status' }, 'Loading the facts …'));
    const e = this.o.env();
    try {
      const d = await this.o.api.object('', k, e.link.recording_key, ctl.signal, set);
      if (this.cache.size >= CACHE) this.cache.delete(this.cache.keys().next().value ?? '');
      this.cache.set(ck, d);
      if (this.key === k) { this.pending = ''; this.renderFacts(d); }
    } catch (err) {
      if (isAbortError(err) || this.key !== k) return;
      this.pending = '';
      clear(this.facts);
      this.facts.append(h('p', { class: 'ss-hint' }, errorText(err)));
    }
  }

  /** @param {any} detail */
  renderFacts(detail) {
    const { st } = this.o, e = this.o.env();
    clear(this.facts);
    this.facts.append(...this.setPart(detail));
    const order = Object.keys(GROUPS);
    const groups = factGroups(detail).sort((/** @type {any} */ a, /** @type {any} */ b) => (order.indexOf(a.group) + 1 || 99) - (order.indexOf(b.group) + 1 || 99));
    for (const g of groups) {
      const facts = g.facts.filter((/** @type {any} */ f) => !SKIP.has(f.name) && !(f.name.endsWith('_status') && f.raw === 'ok'));
      if (!facts.length) continue;
      const unknown = facts.filter((/** @type {any} */ f) => f.unknown && !notApplicable(f.reason)).length;
      const open = st.groups[g.group] ?? OPEN_GROUPS.includes(g.group);
      this.facts.append(h('details', { class: 'ss-group', open, ontoggle: (/** @type {Event} */ ev) => { st.groups[g.group] = /** @type {HTMLDetailsElement} */ (ev.target).open; } },
        h('summary', null, GROUPS[g.group] || g.group.replace(/_/g, ' '), unknown ? h('span', { class: 'dim' }, `${unknown} unknown`) : null),
        h('dl', { class: 'ss-kv' }, facts.flatMap((/** @type {any} */ f) => [h('dt', { title: factMeaning(f.name, f.meaning) }, factName(f.name)), this.value(f, e)]))));
    }
  }

  /** The card only names the set (the switch is in the bar of the player), then one line per camera and radar the set counts; the rest is folded. @param {any} detail */
  setPart(detail) {
    const info = detail.sensor && detail.sensor.set;
    if (!info || !this.chosen()) return [];
    const e = this.o.env();
    const rows = sensorRows((detail.sensor && detail.sensor.lines) || [], (key) => { const r = e.facts.byKey.get(key); return r ? `${r.class}, ${fmt(r.distance_m, 1)} m` : ''; }), part = splitRows(rows);
    const line = (/** @type {any} */ r) => h('div', { class: `ss-sline${r.off ? ' off' : ''}`, title: r.title || null }, h('span', null, r.sensor), h('span', null, r.text));
    const folded = [...(part.absent.length ? [h('div', { class: 'ss-sline' }, h('span', null, 'not in its image'), h('span', null, part.absent.join(', ')))] : []), ...part.rest.map(line)];
    return [h('div', { class: 'ss-set' }, h('span', { class: 'badge badge-neutral', title: [contentOf(info), sourceText(info.source), ...(info.notes || [])].filter(Boolean).join('\n') }, `seen with: ${info.name}`)),
      part.on.length ? h('div', { class: 'ss-slines' }, part.on.map(line)) : null,
      folded.length ? h('details', { class: 'ss-group' }, h('summary', null, 'Other sensors', h('span', { class: 'dim' }, `${folded.length}`)), h('div', { class: 'ss-slines' }, folded)) : null].filter(Boolean);
  }

  /** @param {any} f @param {any} e */
  value(f, e) {
    if (f.unknown && /^entered_ego_lane/.test(f.name) && this.row && onExtension(this.row)) return h('dd', { class: 'ss-unknown', title: 'Only judged beside the path we really drove.' }, 'unknown', h('small', null, 'on the extension'));
    if (f.unknown && notApplicable(f.reason)) return h('dd', { class: 'ss-unknown', title: 'The store leaves this empty because it does not apply to this object now.' }, 'does not apply');
    if (f.unknown) return h('dd', { class: 'ss-unknown', title: f.reason ? `unknown: ${reasonText(f.reason)}` : 'unknown' }, 'unknown', f.reason ? h('small', null, reasonText(f.reason)) : null);
    if (f.name === 'hidden_by_object_key') {
      const r = e.facts.byKey.get(f.raw);
      return h('dd', null, r ? h('button', { class: 'ss-link', type: 'button', onclick: () => this.o.selectKey(r.object_key) }, `${r.class}, ${fmt(r.distance_m, 1)} m`) : f.text);
    }
    if (typeof f.raw === 'number' && /_(share|cover)$/.test(f.name)) return h('dd', null, String(Math.round(f.raw * 100)), h('i', null, '%'));
    return h('dd', f.changed ? { class: 'ss-chg', title: 'Differs from the totals as built' } : null, String(plainValue(f.text)), f.unit ? h('i', null, f.unit) : null);
  }
}

/** Empty although the status of the group is ok: the value has no meaning for this object. @param {string} r */
function notApplicable(r) { return /^\w+_status is ok$/.test(r); }

/** "path_status is out_of_path" in words. @param {string} r */
function reasonText(r) {
  const m = /^(\w+_status) is (\w+)$/.exec(r);
  if (!m) return r;
  return String(plainValue(m[2])).replace(/_/g, ' ');
}

/** @param {any} v @param {number} d */
function num(v, d) { return typeof v === 'number' ? v.toFixed(d) : null; }
/** @param {any} v @param {number} d */
function fmt(v, d) { return num(v, d) ?? '?'; }

/** Small strips of one track over the recording: visibility, radar points, lidar points, distance; the play head; click or arrow keys jump. */
class TrackStrip {
  /** @param {any} o options of the card */
  constructor(o) {
    this.o = o;
    this.canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'ss-strip-canvas' }));
    this.info = h('div', { class: 'ss-strip-info' });
    this.root = h('div', { class: 'ss-strip', hidden: true }, h('div', { class: 'ss-sec' }, 'Track over the recording'), this.canvas, this.info);
    /** @type {Row | null} */
    this.row = null;
    /** @type {(Row | null)[]} */
    this.series = [];
    /** @type {number[]} */
    this.frames = [];
    this.hover = -1;
    this.draw = rafCoalesce(() => this.paint());
    this.ro = new ResizeObserver(() => this.draw());
    this.ro.observe(this.root);
    this.canvas.addEventListener('mousemove', (e) => { this.hover = this.at(e); this.draw(); });
    this.canvas.addEventListener('mouseleave', () => { this.hover = -1; this.draw(); });
    this.canvas.addEventListener('click', (e) => { const i = this.at(e); if (i >= 0) o.seek(this.frames[i]); });
  }

  destroy() { this.ro.disconnect(); }

  /** @param {Row | null} row */
  set(row) {
    this.row = row;
    const e = this.o.env();
    this.root.hidden = !row || row.track_id === null || row.track_id === undefined || !e.link;
    if (this.root.hidden || !row) return;
    this.frames = e.link.ego.map((/** @type {any} */ x) => x.frame_index);
    this.series = trackSeries(e.facts, String(row.track_id), this.frames);
    this.draw();
  }

  /** @param {MouseEvent} e column under the mouse, -1 outside */
  at(e) {
    const r = this.canvas.getBoundingClientRect(), n = this.frames.length;
    const i = Math.floor(((e.clientX - r.left - LABEL_W) / (r.width - LABEL_W)) * n);
    return i >= 0 && i < n ? i : -1;
  }

  paint() {
    if (this.root.hidden || !this.row) return;
    const W = Math.max(120, Math.floor(this.root.clientWidth)), rowsH = [12, 20, 20, 24], gap = 6;
    const H = rowsH.reduce((a, b) => a + b + gap, 0) - gap + 2, dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(W * dpr);
    this.canvas.height = Math.round(H * dpr);
    this.canvas.style.width = `${W}px`;
    this.canvas.style.height = `${H}px`;
    const c = /** @type {CanvasRenderingContext2D} */ (this.canvas.getContext('2d'));
    const pal = palette(), th = this.o.theme(), n = this.frames.length, s = this.series;
    const cw = (W - LABEL_W) / n, x = (/** @type {number} */ i) => LABEL_W + i * cw, pad = cw > 6 ? 1 : 0;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    c.font = '11px system-ui, "Segoe UI", sans-serif';
    c.textBaseline = 'middle';
    const label = (/** @type {string} */ t, /** @type {number} */ y) => { c.fillStyle = pal.textDim; c.fillText(t, 0, y); };
    let y = 1;
    label('visibility', y + 6);
    s.forEach((r, i) => {
      if (!r) return;
      const look = boxLook(MODES[0], r, th);
      c.fillStyle = look.unknown ? withAlpha(UNKNOWN_COLOR[th], 0.5) : look.color;
      c.beginPath();
      c.roundRect(x(i) + pad, y, Math.max(1, cw - 2 * pad), rowsH[0], cw > 8 ? 3 : 0);
      c.fill();
    });
    y += rowsH[0] + gap;
    for (const [k, name] of [['radar_points', 'radar'], ['lidar_points', 'lidar']]) {
      const hh = rowsH[1], mx = Math.max(1, ...s.map((r) => (r && r[k]) || 0));
      label(name, y + hh / 2);
      c.fillStyle = pal.grid;
      c.fillRect(LABEL_W, y + hh - 1, W - LABEL_W, 1);
      s.forEach((r, i) => {
        if (!r) return;
        const v = r[k];
        if (typeof v !== 'number') { c.fillStyle = withAlpha(UNKNOWN_COLOR[th], 0.5); c.fillRect(x(i) + cw / 2 - 1, y + hh - 5, 2, 2); return; }
        const b = v > 0 ? Math.max(2, (v / mx) * (hh - 2)) : 0;
        c.fillStyle = i === this.nowIndex() ? pal.text : pal.textDim;
        c.fillRect(x(i) + pad, y + hh - 1 - b, Math.max(1, cw - 2 * pad), b);
      });
      y += hh + gap;
    }
    const hh = rowsH[3], ds = s.map((r) => (r && typeof r.distance_m === 'number' ? r.distance_m : null)), known = /** @type {number[]} */ (ds.filter((v) => v !== null));
    label('distance', y + hh / 2);
    if (known.length) {
      const lo = Math.min(...known), hi = Math.max(...known), yy = (/** @type {number} */ v) => y + 2 + (hh - 4) * (1 - (v - lo) / (hi - lo || 1));
      c.strokeStyle = PALETTE[th][4];
      c.lineWidth = 2;
      c.beginPath();
      let pen = false;
      ds.forEach((v, i) => { if (v === null) { pen = false; return; } const px = x(i) + cw / 2; if (pen) c.lineTo(px, yy(v)); else c.moveTo(px, yy(v)); pen = true; });
      c.stroke();
      if (known.length === 1) { const i = ds.findIndex((v) => v !== null); c.fillStyle = PALETTE[th][4]; c.beginPath(); c.arc(x(i) + cw / 2, yy(known[0]), 3, 0, 7); c.fill(); }
    }
    const now = this.nowIndex();
    if (now >= 0) {
      c.strokeStyle = pal.select;
      c.lineWidth = 1.5;
      c.strokeRect(x(now) + 0.5, 0.75, Math.max(2, cw - 1), H - 1.5);
    }
    if (this.hover >= 0 && this.hover !== now) { c.fillStyle = withAlpha(pal.hover, 0.08); c.fillRect(x(this.hover), 0, cw, H); }
    this.describe(this.hover >= 0 ? this.hover : now);
  }

  nowIndex() {
    const e = this.o.env();
    return e.cur ? this.frames.indexOf(e.cur.at) : -1;
  }

  /** @param {number} i */
  describe(i) {
    const r = this.series[i];
    const n = (/** @type {any} */ v) => (typeof v === 'number' ? String(v) : 'unknown');
    this.info.textContent = i < 0 ? '' : r ? `frame ${this.frames[i]} · radar ${n(r.radar_points)} · lidar ${n(r.lidar_points)} · ${formatCell(r.distance_m, undefined)} m` : `frame ${this.frames[i]} · no label of this track`;
  }
}
