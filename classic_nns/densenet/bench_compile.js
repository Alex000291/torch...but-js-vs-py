/**
 * DenseNet-121 (simplified) Benchmark (JsTorch CompiledGraph)
 * Same architecture as bench_eager.js
 * block_config = [6, 12, 8], growth = 16, num_init = 64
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

console.error('=== DenseNet-121 (JsTorch CompiledGraph) ===\n');

const g = new native.CompiledGraph();
const xi = g.input(), ti = g.target();
const params = [];
const buffers = [];
const zeros = shape => T.fromBuffer(new Float32Array(shape.reduce((a,b)=>a*b,1)), [...shape]);
const ones = C => T.fromBuffer(new Float32Array(C).fill(1), [C]);

function conv(x, cin, cout, k, sH, sW, pH, pW) {
    const w = g.param(); params.push(T.randn([cout, cin, k, k]));
    const b = g.param(); params.push(T.randn([cout]));
    return g.conv2d(x, w, b, sH, sW, pH, pW, 1, 1, 1);
}
function bn(x, C) {
    const gamma = g.param(); params.push(ones(C));
    const beta = g.param(); params.push(zeros([C]));
    const rmean = g.buffer(); buffers.push(zeros([C]));
    const rvar = g.buffer(); buffers.push(ones(C));
    return g.batch_norm2d(x, gamma, beta, rmean, rvar, 1e-5);
}
function linear(x, cin, cout) {
    const w = g.param(); params.push(T.randn([cout, cin]));
    const b = g.param(); params.push(T.randn([cout]));
    return g.add(g.matmul(x, g.transpose(w)), b);
}

function dense_layer(x, in_ch, growth) {
    let out = bn(x, in_ch);
    out = g.relu(out);
    out = conv(out, in_ch, 4*growth, 1, 1, 1, 0, 0);
    out = bn(out, 4*growth);
    out = g.relu(out);
    out = conv(out, 4*growth, growth, 3, 1, 1, 1, 1);
    return out;
}

function dense_block(x, num_layers, in_ch, growth) {
    const features = [x];
    let ch = in_ch;
    for (let i = 0; i < num_layers; i++) {
        const catted = g.cat(features, 1);
        const new_feat = dense_layer(catted, ch, growth);
        features.push(new_feat);
        ch += growth;
    }
    return g.cat(features, 1);
}

function transition(x, in_ch, out_ch) {
    let out = bn(x, in_ch);
    out = g.relu(out);
    out = conv(out, in_ch, out_ch, 1, 1, 1, 0, 0);
    return g.avg_pool2d(out, 2, 2, 2, 2, 0, 0);
}

const growth = 16;
const block_config = [6, 12, 8];
const num_init = 64;

// Stem: conv0(3→64, k=7, s=2, p=3), bn0, relu, pool0(3, 2, 1)
let x = conv(xi, 3, num_init, 7, 2, 2, 3, 3);
x = bn(x, num_init);
x = g.relu(x);
x = g.max_pool2d(x, 3, 3, 2, 2, 1, 1);

let num_features = num_init;
for (let i = 0; i < block_config.length; i++) {
    x = dense_block(x, block_config[i], num_features, growth);
    num_features += block_config[i] * growth;
    if (i !== block_config.length - 1) {
        const out_ch = Math.floor(num_features / 2);
        x = transition(x, num_features, out_ch);
        num_features = out_ch;
    }
}

// GAP: mean(3, true).mean(2, true) → reshape [B, num_features]
x = g.mean(x, 3, true);
x = g.mean(x, 2, true);
x = g.reshape(x, [-1, num_features]);
const out = linear(x, num_features, 1000);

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
              1-Math.pow(0.9,step), 1-Math.pow(0.999,step), 0, buffers);
    }, iters));
}

writeFileSync('results_js_compile.json', JSON.stringify({ model: 'DenseNet-121', framework: 'JsTorch-CG', results }, null, 2));
console.error('\nWrote results_js_compile.json');
