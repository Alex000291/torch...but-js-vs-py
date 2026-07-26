/**
 * GoogLeNet (Inception v1) Benchmark (JsTorch CompiledGraph)
 * Same architecture as bench_eager.js
 * 9 Inception blocks + stem + GAP + Linear(1024, 1000)
 */
import { writeFileSync } from 'fs';
import { native } from '../../jstorch.js';
const T = native.Tensor;

const _sync = T.randn([1]);
function sync() { _sync.toArray(); }

function bench(fn, iters = 30) {
    for (let i = 0; i < 5; i++) fn();
    sync();
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) fn();
    sync();
    return (performance.now() - t0) / iters * 1000;
}

const results = [];
function add(label, us) {
    results.push({ label, us: +us.toFixed(1) });
    console.error(`  ${label}: ${us.toFixed(1)} us`);
}

console.error('=== GoogLeNet (JsTorch CompiledGraph) ===\n');

const g = new native.CompiledGraph();
const xi = g.input(), ti = g.target();
const params = [];

function conv(x, cin, cout, k, sH, sW, pH, pW) {
    const w = g.param(); params.push(T.randn([cout, cin, k, k]));
    const b = g.param(); params.push(T.randn([cout]));
    return g.conv2d(x, w, b, sH, sW, pH, pW, 1, 1, 1);
}
function linear(x, cin, cout) {
    const w = g.param(); params.push(T.randn([cout, cin]));
    const b = g.param(); params.push(T.randn([cout]));
    return g.add(g.matmul(x, g.transpose(w)), b);
}

function inception(x, in_ch, o1, r3, o3, r5, o5, op) {
    // Branch 1: 1x1 conv (no relu, matches eager)
    const b1 = conv(x, in_ch, o1, 1, 1, 1, 0, 0);
    // Branch 2: 1x1 reduce -> relu -> 3x3
    const b2_r = g.relu(conv(x, in_ch, r3, 1, 1, 1, 0, 0));
    const b2 = conv(b2_r, r3, o3, 3, 1, 1, 1, 1);
    // Branch 3: 1x1 reduce -> relu -> 5x5
    const b3_r = g.relu(conv(x, in_ch, r5, 1, 1, 1, 0, 0));
    const b3 = conv(b3_r, r5, o5, 5, 1, 1, 2, 2);
    // Branch 4: maxpool(3, 1, 1) -> 1x1
    const b4_p = g.max_pool2d(x, 3, 3, 1, 1, 1, 1);
    const b4 = conv(b4_p, in_ch, op, 1, 1, 1, 0, 0);
    return g.cat([b1, b2, b3, b4], 1);
}

// Stem
let x = conv(xi, 3, 64, 7, 2, 2, 3, 3);
x = g.relu(x);
x = g.max_pool2d(x, 3, 3, 2, 2, 1, 1);
x = conv(x, 64, 192, 3, 1, 1, 1, 1);
x = g.relu(x);
x = g.max_pool2d(x, 3, 3, 2, 2, 1, 1);

// Inception 3a: 192 -> 256
x = inception(x, 192, 64, 96, 128, 16, 32, 32);
// Inception 3b: 256 -> 480
x = inception(x, 256, 128, 128, 192, 32, 96, 64);
x = g.max_pool2d(x, 3, 3, 2, 2, 1, 1);

// Inception 4a: 480 -> 512
x = inception(x, 480, 192, 96, 208, 16, 48, 64);
// Inception 4b: 512 -> 512
x = inception(x, 512, 160, 112, 224, 24, 64, 64);
// Inception 4c: 512 -> 512
x = inception(x, 512, 128, 128, 256, 24, 64, 64);
// Inception 4d: 512 -> 528
x = inception(x, 512, 112, 144, 288, 32, 64, 64);
// Inception 4e: 528 -> 832
x = inception(x, 528, 256, 160, 320, 32, 128, 128);
x = g.max_pool2d(x, 3, 3, 2, 2, 1, 1);

// Inception 5a: 832 -> 832
x = inception(x, 832, 256, 160, 320, 32, 128, 128);
// Inception 5b: 832 -> 1024
x = inception(x, 832, 384, 192, 384, 48, 128, 128);

// GAP: mean(3, true).mean(2, true) → reshape [B, 1024]
x = g.mean(x, 3, true);
x = g.mean(x, 2, true);
x = g.reshape(x, [-1, 1024]);
const out = linear(x, 1024, 1000);

g.setOutput(g.sum(g.mean(g.pow_scalar(g.sub(out, ti), 2), 1, false), -1, false));

const mkz = p => T.fromBuffer(new Float32Array(p.shape.reduce((a,b)=>a*b,1)), [...p.shape]);
const ms = params.map(mkz), vs = params.map(mkz);

console.error('--- Training ---');
for (const B of [1, 4, 8, 16]) {
    const inp = T.randn([B, 3, 224, 224]);
    const tgt = T.randn([B, 1000]);
    let step = 0;
    const iters = B >= 16 ? 3 : (B >= 8 ? 5 : 10);
    add(`train B=${B}`, bench(() => {
        step++;
        g.run(inp, tgt, params, ms, vs, 0.001, 0.9, 0.999, 1e-8,
              1-Math.pow(0.9,step), 1-Math.pow(0.999,step), 0);
    }, iters));
}

writeFileSync('results_js_compile.json', JSON.stringify({ model: 'GoogLeNet', framework: 'JsTorch-CG', results }, null, 2));
console.error('\nWrote results_js_compile.json');
