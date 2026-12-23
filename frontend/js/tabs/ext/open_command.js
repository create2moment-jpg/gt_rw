// @ts-check
/** Another page leads to a command of Run Control: the tab opens on it, with values already in its form. Nothing is started. */

/** @param {import('../registry.js').AppContext} ctx @param {string} command catalogue id @param {Record<string, string>} [values] */
export function openCommand(ctx, command, values) {
  const ts = ctx.tabState('launcher');
  ts.command = command;
  if (values && Object.keys(values).length) {
    ts.values = ts.values || {};
    ts.touched = ts.touched || {};
    ts.values[command] = { ...(ts.values[command] || {}), ...values };
    ts.touched[command] = true;
  }
  ctx.navigate('launcher');
}
