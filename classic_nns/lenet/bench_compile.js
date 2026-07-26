/**
 * LeNet-5 Benchmark (JsTorch CompiledGraph)
 * Same architecture as bench_eager.js
 * Architecture: Conv(1,6,5,p=2) -> Pool(2) -> Conv(6,16,5) -> Pool(2) -> FC(400,120) -> FC(120,84) -> FC(84,10)
 * Input: [B, 1, 28, 28] (MNIST-sized)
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
    return (performance.now() - t0) / iters * 1000; // us
}

const results = [];
function add(label, us) {
    results.push({ label, us: +us.toFixed(1) });
    console.error(`  ${label}: ${us.toFixed(1)} us`);
}

console.error('=== LeNet-5 (JsTorch CompiledGraph) ===\n');

// Build graph
const g = new native.CompiledGraph();
const xi = g.input(), ti = g.target();

// Param slots (order must match `params` array below)
const pw_c1 = g.param(), pb_c1 = g.param(); // conv1: [6,1,5,5], [6]
const pw_c2 = g.param(), pb_c2 = g.param(); // conv2: [16,6,5,5], [16]
const pw_f1 = g.param(), pb_f1 = g.param(); // fc1:   [120,400], [120]
const pw_f2 = g.param(), pb_f2 = g.param(); // fc2:   [84,120], [84]
const pw_f3 = g.param(), pb_f3 = g.param(); // fc3:   [10,84], [10]

// Forward: conv1 -> relu -> pool -> conv2 -> relu -> pool -> reshape -> fc1 -> relu -> fc2 -> relu -> fc3
let h = g.conv2d(xi, pw_c1, pb_c1, 1, 1, 2, 2, 1, 1, 1);   // Conv2d(1,6,5,p=2), stride=1
h = g.relu(h);
h = g.max_pool2d(h, 2, 2, 2, 2, 0, 0);                     // pool(2,2)
h = g.conv2d(h, pw_c2, pb_c2, 1, 1, 0, 0, 1, 1, 1);        // Conv2d(6,16,5), no padding
h = g.relu(h);
h = g.max_pool2d(h, 2, 2, 2, 2, 0, 0);                     // pool(2,2)
h = g.reshape(h, [-1, 400]);                               // flatten
h = g.relu(g.add(g.matmul(h, g.transpose(pw_f1)), pb_f1)); // fc1
h = g.relu(g.add(g.matmul(h, g.transpose(pw_f2)), pb_f2)); // fc2
const out = g.add(g.matmul(h, g.transpose(pw_f3)), pb_f3); // fc3

// Loss: sum(mean((out - target)^2, dim=1))
g.setOutput(g.sum(g.mean(g.pow_scalar(g.sub(out, ti), 2), 1, false), -1, false));

// Init param tensors
const params = [
    T.randn([6, 1, 5, 5]),   T.randn([6]),
    T.randn([16, 6, 5, 5]),  T.randn([16]),
    T.randn([120, 400]),     T.randn([120]),
    T.randn([84, 120]),      T.randn([84]),
    T.randn([10, 84]),       T.randn([10]),
];
const mkz = p => T.fromBuffer(new Float32Array(p.shape.reduce((a,b)=>a*b,1)), [...p.shape]);
const ms = params.map(mkz), vs = params.map(mkz);

console.error('--- Training ---');
for (const B of [1, 8, 32, 64, 128]) {
    const inp = T.randn([B, 1, 28, 28]);
    const tgt = T.randn([B, 10]);
    let step = 0;
    const iters = B >= 128 ? 5 : 15;
    add(`train B=${B}`, bench(() => {
        step++;
        g.run(inp, tgt, params, ms, vs, 0.001, 0.9, 0.999, 1e-8,
              1 - Math.pow(0.9, step), 1 - Math.pow(0.999, step), 0);
    }, iters));
}

writeFileSync('results_js_compile.json', JSON.stringify({ model: 'LeNet-5', framework: 'JsTorch-CG', results }, null, 2));
console.error('\nWrote results_js_compile.json');
