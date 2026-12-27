"use strict";
// Compute both causal six-full-read policies directly by sign enumeration.
// node lab/phase20/factorcheck/six.js
function selected(move, grants) {
    const keep = [];
    let mask = 0;
    for (let t = 0; t < 40; t++) {
        if (t % 4 === 0) keep.push(t / 4);
        if (grants.includes(t)) {
            const firstMove = keep.findIndex(k => move & (1 << k));
            const [read] = keep.splice(firstMove < 0 ? 0 : firstMove, 1);
            mask |= (1 << read);
        }
        if (keep.length > 1) {
            const firstStay = keep.findIndex(k => !(move & (1 << k)));
            keep.splice(firstStay < 0 ? 0 : firstStay, 1);
        }
    }
    return mask;
}
const early = [], late = [];
for (let move = 0; move < 1024; move++) {
    early.push(selected(move, [3,11,19,23,31,39]));
    late.push(selected(move, [4,12,19,24,32,39]));
}
const preview = new Array(10);
const before = new Map(), after = new Map();
let first, second, sum, paths = 0n;
function visit(x, y, i, signs, mass) {
    if (i === 10) {
        const a = first & signs, b = second & signs;
        before.set(a, Math.max(before.get(a) || 0, mass));
        after.set(b, Math.max(after.get(b) || 0, mass));
        sum += mass;
        if (!Number.isSafeInteger(sum)) throw Error("history weight");
        paths++;
        return;
    }
    const degree = 5 - (x===0 || x===4) - (y===0 || y===4);
    const next = mass * (60 / degree);
    switch (preview[i]) {
    case 0: visit(x,y,i+1,signs,next); break;
    case 1:
        if (x > 0) visit(x-1,y,i+1,signs,next);
        if (x < 4) visit(x+1,y,i+1,signs | (1<<i),next);
        break;
    case 2:
        if (y > 0) visit(x,y-1,i+1,signs,next);
        if (y < 4) visit(x,y+1,i+1,signs | (1<<i),next);
        break;
    }
}
let immediate = 0n, deferred = 0n;
for (let x = 0; x < 5; x++) for (let y = 0; y < 5; y++) {
    let norm = 0n;
    for (let label = 0; label < 3**10; label++) {
        let move = 0;
        for (let i = 0, q = label; i < 10; i++, q = Math.floor(q / 3)) {
            preview[i] = q % 3;
            if (preview[i]) move |= 1 << i;
        }
        first = early[move];
        second = late[move];
        before.clear(); after.clear();
        sum = 0;
        visit(x,y,0,0,1);
        norm += BigInt(sum);
        for (const z of before.values()) immediate += BigInt(z);
        for (const z of after.values()) deferred += BigInt(z);
    }
    if (norm !== 60n**10n) throw Error("normalization");
}
const scale = 25n * 60n**10n;
console.log("paths", paths.toString());
console.log("immediate", immediate.toString(), scale.toString(), Number(immediate)/Number(scale));
console.log("deferred", deferred.toString(), scale.toString(), Number(deferred)/Number(scale));
