// @ts-check
/** The dataset versions of a results store in words (card "Results store", GET /api/x/result_layers/versions). No page needed
 * (tests/frontend/test_dataset_versions.js). A version here is other DATA: builds with the same data count once. The module decides the order: by the
 * number of the dataset, by build time where a number is missing. */

/** @typedef {{id: string, ids: string[], dataset: string, number: number | null, split: string | null, created_utc: string | null, sequences: number, labels: number | null}} DataVersion  newest first */

/** @param {DataVersion} v */
export const versionName = (v) => `${v.dataset}${v.number ? ` version ${v.number}` : ''}`;

/** @param {DataVersion} a @param {DataVersion} b versions of one dataset: only these are compared */
const related = (a, b) => a.dataset === b.dataset && a.split === b.split;

/** "NAME version 2, built 2026-12-23, 340 sequences"; the split only where the store holds several. @param {DataVersion} v @param {DataVersion[]} [list] */
export const versionText = (v, list = []) => [versionName(v), v.split && list.some((x) => x.split !== v.split) ? `split ${v.split}` : '', v.created_utc ? `built ${v.created_utc.slice(0, 10)}` : '', `${v.sequences.toLocaleString('en-US')} sequence${v.sequences === 1 ? '' : 's'}`].filter(Boolean).join(', ');

/** The one line of the card, '' when no dataset has two versions with other data. The pair is the one "What changed" compares. @param {DataVersion[] | null} list */
export function versionsLine(list) {
  const newest = (list || []).find((v, i, all) => all.slice(i + 1).some((o) => related(v, o)));
  if (!list || !newest) return '';
  const all = list.filter((v) => related(v, newest));
  return `Versions of the data: ${all.length}. Newest: ${versionText(newest, list)}. Before: ${versionText(all[1], list)}.`;
}

/** Said when the scene facts in use are not those of the newest version: the last build is used, or the one a results folder belongs to. '' when they
 * are, or when that is not known. @param {DataVersion[] | null} list @param {string | null | undefined} used */
export function inUseText(list, used) {
  const own = used && list ? list.find((v) => v.ids.includes(used)) : null;
  return !list || !own || list.find((v) => related(v, own)) === own ? '' : `In use here: ${versionText(own, list)}, not the newest.`;
}

/** What a result says that was matched with other data than the newest of its dataset, else ''. @param {DataVersion[] | null} list @param {string | null | undefined} matched */
export function olderText(list, matched) {
  const own = matched && list ? list.find((v) => v.ids.includes(matched)) : null;
  return !list || !own || list.find((v) => related(v, own)) === own ? '' : `its scores belong to older data: ${versionText(own, list)}`;
}

/** The version to offer when the one in use is not the newest of its dataset, else null. @param {DataVersion[] | null} list @param {string | null | undefined} used */
export function newerVersion(list, used) {
  const own = used && list ? list.find((v) => v.ids.includes(used)) : null;
  const newest = list && own ? list.find((v) => related(v, own)) : null;
  return newest && newest !== own ? newest : null;
}
