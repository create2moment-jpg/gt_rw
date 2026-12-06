// @ts-check
/** Run Control file browser: pure logic (launcher_browse_logic.js) and the API client URLs (launcher_api.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const B = await import(base + 'js/tabs/ext/launcher_browse_logic.js');
  const { LauncherApi } = await import(base + 'js/tabs/ext/launcher_api.js');
  const E = (/** @type {any} */ o) => ({ name: 'x', path: '/x', kind: 'file', target_kind: null, size: 1, mtime: 1, ckpt: false, ckpt_dir: false, exec: false, hidden: false, escapes: false, error: null, ...o });

  describe('launcher.browse.logic', () => {
    it('browseMode per field kind', () => {
      expect(B.browseMode('file')).toBe('file');
      expect(B.browseMode('python')).toBe('file');
      expect(B.browseMode('dir')).toBe('dir');
      expect(B.browseMode('path')).toBe('dir');
      expect(B.browseMode('int')).toBe(null);
      expect(B.browseMode('config')).toBe(null);
    });
    it('isAbs and parentOf for POSIX and Windows', () => {
      expect(B.isAbs('/a/b')).toBe(true);
      expect(B.isAbs('C:\\Users\\x')).toBe(true);
      expect(B.isAbs('rel/x')).toBe(false);
      expect(B.parentOf('/a/b/c.ckpt')).toBe('/a/b');
      expect(B.parentOf('/a')).toBe('/');
      expect(B.parentOf('/')).toBe(null);
      expect(B.parentOf('C:\\Users\\x')).toBe('C:\\Users');
      expect(B.parentOf('C:\\Users')).toBe('C:\\');
      expect(B.parentOf('C:\\')).toBe(null);
      expect(B.parentOf('/a/b/')).toBe('/a');
    });
    it('crumbs for a POSIX path with a root boundary', () => {
      const c = B.crumbs('/data/exps/runA', '/data/exps');
      expect(c.map((/** @type {any} */ x) => x.label).join('|')).toBe('/|data|exps|runA');
      expect(c.map((/** @type {any} */ x) => x.path).join('|')).toBe('/|/data|/data/exps|/data/exps/runA');
      expect(c.map((/** @type {any} */ x) => x.clickable).join()).toBe('false,false,true,true');
    });
    it('crumbs for a Windows path (case-insensitive root)', () => {
      const c = B.crumbs('C:\\Users\\x\\runs', 'c:\\users\\x');
      expect(c.map((/** @type {any} */ x) => x.path).join('|')).toBe('C:\\|C:\\Users|C:\\Users\\x|C:\\Users\\x\\runs');
      expect(c.map((/** @type {any} */ x) => x.clickable).join()).toBe('false,false,true,true');
    });
    it('insideRoot does not match a sibling with the same prefix', () => {
      expect(B.insideRoot('/data/exps2', '/data/exps')).toBe(false);
      expect(B.insideRoot('/data/exps/a', '/data/exps')).toBe(true);
      expect(B.insideRoot('/anything', '')).toBe(true);
    });
    it('crumbs for a UNC share keeps the share as the top', () => {
      const c = B.crumbs('\\\\srv\\share\\runs\\a', '\\\\srv\\share');
      expect(c.map((/** @type {any} */ x) => x.path).join('|')).toBe('\\\\srv\\share|\\\\srv\\share\\runs|\\\\srv\\share\\runs\\a');
      expect(c.every((/** @type {any} */ x) => x.clickable)).toBe(true);
    });
    it('startFolders resolves a relative value against the workspace, or skips it', () => {
      expect(B.startFolders('artifacts/runs/a.ckpt', 'file', '', [], '/ws').join()).toBe('/ws/artifacts/runs');
      expect(B.startFolders('./x/a.ckpt', 'file', '', [], 'C:\\ws').join()).toBe('C:\\ws\\x');
      expect(B.startFolders('~/a.ckpt', 'file', '', [], '/ws').length).toBe(0);
      expect(B.startFolders('x/a.ckpt', 'file', '', []).length).toBe(0);
    });
    it('isInterpreter: executables and python names, never folders', () => {
      expect(B.isInterpreter(E({ name: 'python3', exec: true }))).toBe(true);
      expect(B.isInterpreter(E({ name: 'python.exe' }))).toBe(true);
      expect(B.isInterpreter(E({ name: 'python3.11' }))).toBe(true);
      expect(B.isInterpreter(E({ name: 'notes.txt' }))).toBe(false);
      expect(B.isInterpreter(E({ name: 'python', kind: 'dir' }))).toBe(false);
    });
    it('startFolders: the value, then the last folder, then the roots', () => {
      const roots = [{ path: '/r1', exists: true }, { path: '/gone', exists: false }, { path: '/r2' }];
      expect(B.startFolders('/a/b/last.ckpt', 'file', '/last', roots).join()).toBe('/a/b,/last,/r1,/r2');
      expect(B.startFolders('/a/b/', 'dir', '', roots).join()).toBe('/a/b,/r1,/r2');
      expect(B.startFolders('', 'file', '/last', roots).join()).toBe('/last,/r1,/r2');
      expect(B.startFolders('relative/x.ckpt', 'file', '', roots).join()).toBe('/r1,/r2');
      expect(B.startFolders('', 'dir', '', []).length).toBe(0);
    });
    it('ckptInfo reads the reference checkpoint names', () => {
      const i = B.ckptInfo('step=1000-min-val_total_loss_epoch=1.023.ckpt');
      expect(`${i.step} ${i.mode} ${i.metric} ${i.value}`).toBe('1000 min val_total_loss_epoch 1.023');
      expect(B.ckptInfo('last.ckpt').last).toBe(true);
      expect(B.ckptInfo('epoch=7-step=10.ckpt').epoch).toBe(7);
      expect(JSON.stringify(B.ckptInfo('model.safetensors'))).toBe('{}');
      expect(B.infoText({ name: 'step=5-max-acc=0.9.ckpt' })).toBe('step 5 · acc 0.9 (max)');
      expect(B.infoText({ name: 'x', escapes: true })).toBe('outside the allowed folders');
    });
    it('isPickable / isEnterable', () => {
      const dir = E({ kind: 'dir' });
      const file = E({ kind: 'file', ckpt: true });
      const linkOut = E({ kind: 'symlink', target_kind: 'dir', escapes: true });
      const linkIn = E({ kind: 'symlink', target_kind: 'file' });
      expect(B.isPickable(file, 'file')).toBe(true);
      expect(B.isPickable(dir, 'file')).toBe(false);
      expect(B.isPickable(dir, 'dir')).toBe(true);
      expect(B.isPickable(file, 'dir')).toBe(false);
      expect(B.isPickable(linkOut, 'dir')).toBe(false);
      expect(B.isEnterable(linkOut)).toBe(false);
      expect(B.isPickable(linkIn, 'file')).toBe(true);
      expect(B.isEnterable(E({ kind: 'symlink', target_kind: 'dir' }))).toBe(true);
      expect(B.isPickable(E({ kind: 'symlink', target_kind: 'broken' }), 'file')).toBe(false);
    });
    it('filterEntries is a case-insensitive substring match', () => {
      const rows = [{ name: 'Last.ckpt' }, { name: 'notes.txt' }];
      expect(B.filterEntries(rows, 'LAST').length).toBe(1);
      expect(B.filterEntries(rows, '  ').length).toBe(2);
    });
    it('last folder per field', () => {
      const m = B.withLastDir({}, 'EVAL_CHECKPOINT_PATH', '/a/b');
      expect(B.lastDirOf(m, 'EVAL_CHECKPOINT_PATH')).toBe('/a/b');
      expect(B.lastDirOf(m, 'OTHER')).toBe('');
      expect(B.dirToRemember('/a/b/last.ckpt', 'file')).toBe('/a/b');
      expect(B.dirToRemember('/a/b/', 'dir')).toBe('/a/b');
    });
  });

  describe('launcher.browse.api', () => {
    it('the client asks the browse routes', async () => {
      /** @type {string[]} */ const urls = [];
      const fake = /** @type {any} */ (async (/** @type {string} */ u) => { urls.push(u); return { ok: true, status: 200, text: async () => '{}' }; });
      const api = new LauncherApi('', fake);
      await api.browseRoots();
      await api.browse('/a', { sort: 'mtime', dir: 'desc', hidden: true });
      await api.browse('/a b', { only: 'ckpt', offset: 1000, limit: 1000 });
      await api.checkpoints(true);
      await api.checkpoints();
      expect(urls[0]).toBe('/api/x/launcher/browse_roots');
      expect(urls[1]).toBe('/api/x/launcher/browse?path=%2Fa&sort=mtime&dir=desc&hidden=1');
      expect(urls[2]).toBe('/api/x/launcher/browse?path=%2Fa%20b&only=ckpt&offset=1000&limit=1000');
      expect(urls[3]).toBe('/api/x/launcher/checkpoints?refresh=1');
      expect(urls[4]).toBe('/api/x/launcher/checkpoints');
    });
  });
}
