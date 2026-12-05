/* Web Worker: runs the joint sampling off the main thread so the page stays responsive. */
importScripts('model.js' + self.location.search, 'mc_core.js' + self.location.search);

self.onmessage = function (e) {
  var m = e.data;
  try {
    var res = self.OGD_runMC(self.OGD, m.P, m.ranges, m.n, m.seed);
    self.postMessage({ id: m.id, ok: true, res: res });
  } catch (err) {
    self.postMessage({ id: m.id, ok: false, error: String(err && err.message || err) });
  }
};
