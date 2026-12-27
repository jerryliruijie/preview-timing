"use strict";
// node lab/phase20/factorcheck/joint.js [length]
// Exact adaptive new-only success with all H/V/stay previews at time zero.
// The two axes share the true, nonseparable prior throughout the optimization.
const N = Number(process.argv[2] || 10);
if (!Number.isInteger(N) || N < 1 || N > 10) throw Error("length must be 1..10");
const SIDE = 1 << N;
const FULL = SIDE - 1;
const count = new Int32Array(SIDE);
for (let i = 1; i < SIDE; i++) count[i] = count[i >> 1] + (i & 1);

// Each departure contributes 60/(3,4,5), including a stay. Arrays below
// store exact integers. For <=10 moves the legal Cartesian support has
// <=432 paths (checked), so every one-preview value is <=432*20^10 < 2^53.
// Convert each result to BigInt before accumulating across previews.
const weight = new Float64Array(SIDE * SIDE);
for (let i = 0; i < SIDE; i++) {
    for (let j = 0; j < SIDE; j++) {
        let value = 1;
        for (let bit = 1; bit < SIDE; bit <<= 1) {
            value *= (i & j & bit) ? 20 : ((i | j) & bit) ? 15 : 12;
        }
        weight[i * SIDE + j] = value;
    }
}

// A candidate word stores signs and an edge flag before each axis move,
// plus the final edge flag. No weights enter the read graph.
function graph(start, m) {
    const words = [];
    function generate(x, k, signs, flags) {
        if (x === 0 || x === 4) flags |= 1 << k;
        if (k === m) {
            words.push({signs, flags});
            return;
        }
        if (x > 0) generate(x - 1, k + 1, signs, flags);
        if (x < 4) generate(x + 1, k + 1, signs | (1 << k), flags);
    }
    generate(start, 0, 0, 0);
    const nodes = [], memo = new Map();
    function visit(ids, seen) {
        const key = seen + "/" + ids.join(",");
        if (memo.has(key)) return memo.get(key);
        const choices = [];
        if (seen !== 3 && ids.length > 1) {
            for (let i = 0; i < m; i++) {
                const neg = [], pos = [];
                for (const id of ids) {
                    if (words[id].signs & (1 << i)) pos.push(id);
                    else neg.push(id);
                }
                if (neg.length && pos.length) {
                    choices.push(visit(neg, seen | 1), visit(pos, seen | 2));
                }
            }
        }
        const index = nodes.length;
        nodes.push({ids, choices});
        memo.set(key, index);
        return index;
    }
    visit(words.map((_, i) => i), 0);
    return {words, nodes};
}
const schedules = Array.from({length: 3}, (_, start) => {
    const graphs = Array.from({length: N+1}, (_, m) => graph(start, m));
    return Array.from(count, (_, ticks) => {
        const {words, nodes} = graphs[count[ticks]];
        const border = words.map(({flags}) => {
            let result = 0;
            for (let i = 0, k = 0; i < N; i++) {
                if (flags & (1 << k)) result |= 1 << i;
                if (ticks & (1 << i)) k++;
            }
            return result;
        });
        return {nodes, border};
    });
});

// Both axes remain available. Every read can depend on all earlier reports.
let dp = new Float64Array(0);
function optimum(A, B) {
    const rows = A.nodes, cols = B.nodes, h = rows.length, w = cols.length;
    if (A.border.length * B.border.length > 432) throw Error("support size");
    if (dp.length < h * w) dp = new Float64Array(h * w);
    for (let i = 0; i < h; i++) {
        const r = rows[i], left = r.choices, offset = i * w;
        for (let j = 0; j < w; j++) {
            const c = cols[j], right = c.choices;
            let best = 0;
            for (let k = 0; k < left.length; k += 2) {
                best = Math.max(best, dp[left[k] * w + j] + dp[left[k+1] * w + j]);
            }
            for (let k = 0; k < right.length; k += 2) {
                best = Math.max(best, dp[offset + right[k]] + dp[offset + right[k+1]]);
            }
            if (left.length === 0 && right.length === 0) {
                for (let p = 0; p < r.ids.length; p++) {
                    const base = A.border[r.ids[p]] * SIDE;
                    for (let q = 0; q < c.ids.length; q++) {
                        best = Math.max(best, weight[base + B.border[c.ids[q]]]);
                    }
                }
            }
            dp[offset + j] = best;
        }
    }
    return dp[h * w - 1];
}

let total = 0n, pathCount = 0;
const scale = 60n ** BigInt(N);
for (let x = 0; x <= 2; x++) {
    for (let y = x; y <= 2; y++) {
        let score = 0n, norm = 0n, paths = 0;
        for (let h = 0; h < SIDE; h++) {
            for (let v = FULL ^ h; ; v = (v - 1) & (FULL ^ h)) {
                const A = schedules[x][h], B = schedules[y][v];
                score += BigInt(optimum(A, B));
                let sum = 0;
                for (const i of A.border) for (const j of B.border) sum += weight[i * SIDE + j];
                norm += BigInt(sum);
                paths += A.border.length * B.border.length;
                if (!v) break;
            }
        }
        if (norm !== scale) throw Error("normalization");
        const multiplicity = (x === 2 ? 1 : 2) * (y === 2 ? 1 : 2) * (x === y ? 1 : 2);
        pathCount += paths * multiplicity;
        total += score * BigInt(multiplicity);
        console.log(x, y, score.toString(), Number(score)/Number(scale));
    }
}
const denom = 25n * scale;
if (N === 10 && pathCount !== 67818453) throw Error("path count");
function gcd(a,b) { return b ? gcd(b, a%b) : a; }
const d = gcd(total, denom);
console.log((total/d).toString() + "/" + (denom/d).toString(), Number(total)/Number(denom));
