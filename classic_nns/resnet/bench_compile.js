/**
 * ResNet-18 Benchmark (JsTorch CompiledGraph)
 * Same architecture as bench_eager.js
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

console.error('=== ResNet-18 (JsTorch CompiledGraph) ===\n');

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

function basic_block(x, in_ch, out_ch, stride) {
    const has_ds = (stride !== 1 || in_ch !== out_ch);
    let identity = x;
    if (has_ds) {
        const ds_conv = conv(x, in_ch, out_ch, 1, stride, stride, 0, 0);
        identity = bn(ds_conv, out_ch);
    }
    let out = conv(x, in_ch, out_ch, 3, stride, stride, 1, 1);
    out = bn(out, out_ch);
    out = g.relu(out);
    out = conv(out, out_ch, out_ch, 3, 1, 1, 1, 1);
    out = bn(out, out_ch);
    out = g.add(out, identity);
    return g.relu(out);
}

// Stem: conv1(3→64, k=7, s=2, p=3), bn1(64), relu, pool1(3, 2, 1)
let x = conv(xi, 3, 64, 7, 2, 2, 3, 3);
x = bn(x, 64);
x = g.relu(x);
x = g.max_pool2d(x, 3, 3, 2, 2, 1, 1);

// Layer 1: 2 x BasicBlock(64, 64, stride=1)
x = basic_block(x, 64, 64, 1);
x = basic_block(x, 64, 64, 1);

// Layer 2: 2 x BasicBlock(64, 128, stride=2)
x = basic_block(x, 64, 128, 2);
x = basic_block(x, 128, 128, 1);

// Layer 3: 2 x BasicBlock(128, 256, stride=2)
x = basic_block(x, 128, 256, 2);
x = basic_block(x, 256, 256, 1);

// Layer 4: 2 x BasicBlock(256, 512, stride=2)
x = basic_block(x, 256, 512, 2);
x = basic_block(x, 512, 512, 1);

// GAP: mean(3, true).mean(2, true) → reshape [B, 512]
x = g.mean(x, 3, true);
x = g.mean(x, 2, true);
x = g.reshape(x, [-1, 512]);
const out = linear(x, 512, 1000);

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

writeFileSync('results_js_compile.json', JSON.stringify({ model: 'ResNet-18', framework: 'JsTorch-CG', results }, null, 2));
console.error('\nWrote results_js_compile.json');
