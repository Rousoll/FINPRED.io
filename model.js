/* Autoregression on log price changes. Every fit uses only prices up to the cut-off. */
var LAGS = 8, RIDGE = 1e-3;
function solve(A, b){ var n = b.length, i, j, k; for (i = 0; i < n; i++) { var m = i; for (j = i + 1; j < n; j++) if (Math.abs(A[j][i]) > Math.abs(A[m][i])) m = j; var t = A[i]; A[i] = A[m]; A[m] = t; t = b[i]; b[i] = b[m]; b[m] = t; for (j = i + 1; j < n; j++) { var f = A[j][i] / A[i][i]; for (k = i; k < n; k++) A[j][k] -= f * A[i][k]; b[j] -= f * b[i]; } } for (i = n - 1; i >= 0; i--) { for (j = i + 1; j < n; j++) b[i] -= A[i][j] * b[j]; b[i] /= A[i][i]; } return b; }
function forecast(prices, cut, steps){
  var r = [], i, j, k; for (i = 1; i <= cut; i++) r.push(Math.log(prices[i] / prices[i - 1]));
  var n = LAGS + 1, A = [], b = []; for (i = 0; i < n; i++) { A.push(new Array(n).fill(0)); b.push(0); }
  function row(s, at){ var x = [1]; for (var q = 1; q <= LAGS; q++) x.push(s[at - q]); return x; }
  for (i = LAGS; i < r.length; i++) { var x = row(r, i); for (j = 0; j < n; j++) { b[j] += x[j] * r[i]; for (k = 0; k < n; k++) A[j][k] += x[j] * x[k]; } }
  for (j = 1; j < n; j++) A[j][j] += RIDGE;
  var w = solve(A, b), sse = 0; for (i = LAGS; i < r.length; i++) { var y = row(r, i), e = r[i]; for (j = 0; j < n; j++) e -= w[j] * y[j]; sse += e * e; }
  var sd = Math.sqrt(sse / Math.max(1, r.length - LAGS - n)), s = r.slice(), sum = 0, out = [];
  for (i = 1; i <= steps; i++) { var z = row(s, s.length), v = 0; for (j = 0; j < n; j++) v += w[j] * z[j]; s.push(v); sum += v; var h = 1.2816 * sd * Math.sqrt(i); out.push({mid: prices[cut] * Math.exp(sum), low: prices[cut] * Math.exp(sum - h), high: prices[cut] * Math.exp(sum + h)}); }
  return out;
}
function backtest(prices, steps){
  var from = Math.max(60, Math.floor(prices.length * .3)), last = prices.length - 1 - steps, gap = Math.max(1, Math.floor((last - from) / 100)), m = 0, naive = 0, inside = 0, n = 0;
  for (var c = from; c <= last; c += gap) { var f = forecast(prices, c, steps)[steps - 1], a = prices[c + steps]; m += Math.abs(f.mid - a) / a; naive += Math.abs(prices[c] - a) / a; if (a >= f.low && a <= f.high) inside++; n++; }
  return n ? {model: m / n * 100, naive: naive / n * 100, inside: inside / n * 100, n: n} : null;
}
function parseCsv(text){
  var lines = text.replace(/^\uFEFF/, '').split(/\r?\n/).filter(function(l){ return l.trim(); }), sep = lines[0].indexOf(';') > -1 && lines[0].indexOf(',') < 0 ? ';' : ',';
  function cells(l){ var o = [], c = '', q = false; for (var i = 0; i < l.length; i++) { if (l[i] === '"') q = !q; else if (l[i] === sep && !q) { o.push(c.trim()); c = ''; } else c += l[i]; } o.push(c.trim()); return o; }
  var h = cells(lines[0]).map(function(x){ return x.toLowerCase(); });
  function find(names){ for (var i = 0; i < names.length; i++) { var k = h.indexOf(names[i]); if (k > -1) return k; } return -1; }
  var di = find(['date','time','timestamp','التاريخ']), pi = find(['adj close','adj_close','close','close/last','price','last','الإغلاق','السعر']); if (di < 0 || pi < 0) return {error: 'columns'};
  var rows = []; lines.slice(1).forEach(function(l){ var c = cells(l), t = Date.parse(c[di]), v = parseFloat(String(c[pi]).replace(/[^0-9.\-]/g, '')); if (!isNaN(t) && v > 0) rows.push([t, v]); });
  rows.sort(function(a, b){ return a[0] - b[0]; }); if (rows.length < 100) return {error: 'short', n: rows.length};
  return {p: rows.map(function(r){ return r[1]; }), t: rows.map(function(r){ return r[0]; })};
}
if (typeof module !== 'undefined') module.exports = {forecast: forecast, backtest: backtest, parseCsv: parseCsv};
