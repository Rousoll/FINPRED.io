/* A small GRU, trained in training/train.py. It reads 26 weekly changes and returns, for 4, 12 and 26 weeks,
   an expected change and how uncertain it is. Prices after the cut-off are never read. */
var Z80 = 1.2816;
function gru(x, m){
  var h = new Array(m['g.bias_ih_l0'].length / 3).fill(0), n = h.length;
  function part(k, f, s){ var o = []; for (var i = 0; i < n; i++) { var r = k * n + i, a = m['g.bias_ih_l0'][r]; for (var j = 0; j < 3; j++) a += m['g.weight_ih_l0'][r][j] * f[j]; var b = m['g.bias_hh_l0'][r]; for (j = 0; j < n; j++) b += m['g.weight_hh_l0'][r][j] * s[j]; o.push([a, b]); } return o; }
  function sg(v){ return 1 / (1 + Math.exp(-v)); }
  x.forEach(function(v){ var f = [v, Math.abs(v) - .8, Math.min(9, v * v) / 3 - .33], R = part(0, f, h).map(function(q){ return sg(q[0] + q[1]); }), U = part(1, f, h).map(function(q){ return sg(q[0] + q[1]); }), C = part(2, f, h).map(function(q, i){ return Math.tanh(q[0] + R[i] * q[1]); }); h = h.map(function(p, i){ return (1 - U[i]) * C[i] + U[i] * p; }); });
  return m['o.weight'].map(function(w, i){ return w.reduce(function(a, v, j){ return a + v * h[j]; }, m['o.bias'][i]); });
}
function longVol(p, cut){ var r = [], i; for (i = cut - WEIGHTS.LONG + 1; i <= cut; i++) r.push(Math.log(p[i] / p[i - 1])); var m = r.reduce(function(a, b){ return a + b; }) / r.length; return {r: r, sd: Math.max(1e-3, Math.sqrt(r.reduce(function(a, b){ return a + (b - m) * (b - m); }, 0) / r.length))}; }
function forecast(prices, cut, steps){
  var v = longVol(prices, cut), o = gru(v.r.slice(-WEIGHTS.W).map(function(q){ return q / v.sd; }), WEIGHTS), H = [0].concat(WEIGHTS.H), mu = [0].concat(o.slice(0, 3)), va = [0].concat(o.slice(3).map(function(q){ return Math.exp(2 * q); })), out = [];
  for (var s = 1; s <= steps; s++) { var k = 1; while (H[k] < s) k++; var t = (s - H[k - 1]) / (H[k] - H[k - 1]), m = (mu[k - 1] + t * (mu[k] - mu[k - 1])) * v.sd, sd = Math.sqrt(va[k - 1] + t * (va[k] - va[k - 1])) * v.sd, P = prices[cut]; out.push({mid: P * Math.exp(m), low: P * Math.exp(m - Z80 * sd), high: P * Math.exp(m + Z80 * sd)}); }
  return out;
}
/* score rewards a narrow range and punishes it when the price escapes; lower is better */
function backtest(prices, steps, from){
  var n = 0, m = 0, naive = 0, inside = 0, sm = 0, ss = 0; function score(lo, hi, r){ return hi - lo + 10 * Math.max(0, lo - r) + 10 * Math.max(0, r - hi); }
  for (var c = Math.max(WEIGHTS.LONG, from || 0); c + steps < prices.length; c++) { var f = forecast(prices, c, steps)[steps - 1], a = prices[c + steps], P = prices[c], r = Math.log(a / P), w = Z80 * longVol(prices, c).sd * Math.sqrt(steps); m += Math.abs(f.mid - a) / a; naive += Math.abs(P - a) / a; if (a >= f.low && a <= f.high) inside++; sm += score(Math.log(f.low / P), Math.log(f.high / P), r); ss += score(-w, w, r); n++; }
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
if (typeof module !== 'undefined') module.exports = {forecast: forecast, backtest: backtest, parseCsv: parseCsv, gru: gru};
