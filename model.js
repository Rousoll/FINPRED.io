/* Estimates how far the price is likely to move, learned in training/train.py. The centre is the last known price.
   Each forecast uses the newest version trained only on outcomes known before its date. */
var Z80 = 1.2816;
function version(time){ var v = WEIGHTS.versions, k = 0; while (k + 1 < v.length && Date.parse(v[k + 1].until) <= time) k++; return v[k].w; }
function longVol(p, cut){ var r = [], i; for (i = cut - WEIGHTS.LONG + 1; i <= cut; i++) r.push(Math.log(p[i] / p[i - 1])); var m = r.reduce(function(a, b){ return a + b; }) / r.length; return {r: r, sd: Math.max(1e-3, Math.sqrt(r.reduce(function(a, b){ return a + (b - m) * (b - m); }, 0) / r.length))}; }
function halfWidths(prices, cut, time){
  var v = longVol(prices, cut), x = v.r.slice(-WEIGHTS.W).map(function(q){ return q / v.sd; }), w = version(time);
  function vol(n){ return Math.log(Math.sqrt(x.slice(-n).reduce(function(a, q){ return a + q * q; }, 0) / n + .02)); }
  var f = [1, vol(4), vol(13), vol(26), Math.log(v.sd / .035)]; return WEIGHTS.H.map(function(_, h){ return Math.exp(f.reduce(function(a, q, i){ return a + q * w[i][h]; }, 0)) * v.sd; });
}
function forecast(prices, cut, steps, time){
  var H = [0].concat(WEIGHTS.H), B = [0].concat(halfWidths(prices, cut, time)), P = prices[cut], out = [];
  for (var s = 1; s <= steps; s++) { var k = 1; while (H[k] < s) k++; var t = (s - H[k - 1]) / (H[k] - H[k - 1]), b = Math.sqrt(B[k - 1] * B[k - 1] + t * (B[k] * B[k] - B[k - 1] * B[k - 1])); out.push({mid: P, low: P * Math.exp(-b), high: P * Math.exp(b)}); }
  return out;
}
/* score rewards a narrow range and punishes it when the price escapes; lower is better */
function backtest(prices, times, steps, from){
  var n = 0, m = 0, naive = 0, inside = 0, sm = 0, ss = 0; function score(lo, hi, r){ return hi - lo + 10 * Math.max(0, lo - r) + 10 * Math.max(0, r - hi); }
  for (var c = Math.max(WEIGHTS.LONG, from || 0); c + steps < prices.length; c++) { var f = forecast(prices, c, steps, times[c])[steps - 1], a = prices[c + steps], P = prices[c], r = Math.log(a / P), w = Z80 * longVol(prices, c).sd * Math.sqrt(steps); m += Math.abs(f.mid - a) / a; naive += Math.abs(P - a) / a; if (a >= f.low && a <= f.high) inside++; sm += score(Math.log(f.low / P), Math.log(f.high / P), r); ss += score(-w, w, r); n++; }
  return n >= 20 ? {model: m / n * 100, naive: naive / n * 100, inside: inside / n * 100, gain: (1 - sm / ss) * 100, n: n} : null;
}
function parseCsv(text){
  var lines = text.replace(/^\uFEFF/, '').split(/\r?\n/).filter(function(l){ return l.trim(); }); if (!lines.length) return {error: 'columns'}; var sep = lines[0].indexOf(';') > -1 && lines[0].indexOf(',') < 0 ? ';' : ',';
  function cells(l){ var o = [], c = '', q = false; for (var i = 0; i < l.length; i++) { if (l[i] === '"') q = !q; else if (l[i] === sep && !q) { o.push(c.trim()); c = ''; } else c += l[i]; } o.push(c.trim()); return o; }
  var h = cells(lines[0]).map(function(x){ return x.toLowerCase(); });
  function find(names){ for (var i = 0; i < names.length; i++) { var k = h.indexOf(names[i]); if (k > -1) return k; } return -1; }
  var di = find(['date','time','timestamp','التاريخ']), pi = find(['adj close','adj_close','close','close/last','price','last','الإغلاق','السعر']); if (di < 0 || pi < 0) return {error: 'columns'};
  var rows = []; lines.slice(1).forEach(function(l){ var c = cells(l), t = Date.parse(c[di]), v = parseFloat(String(c[pi]).replace(/[^0-9.\-]/g, '')); if (!isNaN(t) && v > 0) rows.push([t, v]); }); rows.sort(function(a, b){ return a[0] - b[0]; });
  /* keep the last price of each week, as the model reads weekly changes */
  var week = {}; rows.forEach(function(r){ week[Math.floor((r[0] / 864e5 + 4) / 7)] = r; }); var w = Object.keys(week).map(Number).sort(function(a, b){ return a - b; }).map(function(k){ return week[k]; });
  if (w.length < 90) return {error: 'short', n: w.length}; return {p: w.map(function(r){ return r[1]; }), t: w.map(function(r){ return r[0]; })};
}
if (typeof module !== 'undefined') module.exports = {forecast: forecast, backtest: backtest, parseCsv: parseCsv};
