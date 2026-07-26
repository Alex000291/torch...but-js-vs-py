/**
 * NIN Benchmark (JsTorch CompiledGraph)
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

console.error('=== NIN (JsTorch CompiledGraph) ===\n');

// Build graph
const g = new native.CompiledGraph();
const xi = g.input(), ti = g.target();

// Conv2d params (weight + bias per layer)
// conv2d(input, weight, bias, sH, sW, pH, pW, dH, dW, groups)

// Block 1
const pw_conv1 = g.param(), pb_conv1 = g.param();
let x = g.relu(g.conv2d(xi, pw_conv1, pb_conv1, 4, 4, 1, 1, 1, 1, 1));
const pw_mlp1_1 = g.param(), pb_mlp1_1 = g.param();
x = g.relu(g.conv2d(x, pw_mlp1_1, pb_mlp1_1, 1, 1, 0, 0, 1, 1, 1));
const pw_mlp1_2 = g.param(), pb_mlp1_2 = g.param();
x = g.relu(g.conv2d(x, pw_mlp1_2, pb_mlp1_2, 1, 1, 0, 0, 1, 1, 1));
x = g.max_pool2d(x, 3, 3, 2, 2, 0, 0);

// Block 2
const pw_conv2 = g.param(), pb_conv2 = g.param();
x = g.relu(g.conv2d(x, pw_conv2, pb_conv2, 1, 1, 2, 2, 1, 1, 1));
const pw_mlp2_1 = g.param(), pb_mlp2_1 = g.param();
x = g.relu(g.conv2d(x, pw_mlp2_1, pb_mlp2_1, 1, 1, 0, 0, 1, 1, 1));
const pw_mlp2_2 = g.param(), pb_mlp2_2 = g.param();
x = g.relu(g.conv2d(x, pw_mlp2_2, pb_mlp2_2, 1, 1, 0, 0, 1, 1, 1));
x = g.max_pool2d(x, 3, 3, 2, 2, 0, 0);

// Block 3
const pw_conv3 = g.param(), pb_conv3 = g.param();
x = g.relu(g.conv2d(x, pw_conv3, pb_conv3, 1, 1, 1, 1, 1, 1, 1));
const pw_mlp3_1 = g.param(), pb_mlp3_1 = g.param();
x = g.relu(g.conv2d(x, pw_mlp3_1, pb_mlp3_1, 1, 1, 0, 0, 1, 1, 1));
const pw_mlp3_2 = g.param(), pb_mlp3_2 = g.param();
x = g.relu(g.conv2d(x, pw_mlp3_2, pb_mlp3_2, 1, 1, 0, 0, 1, 1, 1));
x = g.max_pool2d(x, 3, 3, 2, 2, 0, 0);

// Global average pooling: mean(dim=3, keepdim=true), then mean(dim=2, keepdim=true)
x = g.mean(x, 3, true);
x = g.mean(x, 2, true);
// Flatten [B, 1000, 1, 1] → [B, 1000]
x = g.reshape(x, [-1, 1000]);

// Loss: sum(mean((out - target)^2, dim=1))
g.setOutput(g.sum(g.mean(g.pow_scalar(g.sub(x, ti), 2), 1, false), -1, false));

// Init params (order matches g.param() calls above)
const params = [
    T.randn([96, 3, 11, 11]), T.randn([96]),     // conv1
    T.randn([96, 96, 1, 1]),  T.randn([96]),     // mlp1_1
    T.randn([96, 96, 1, 1]),  T.randn([96]),     // mlp1_2
    T.randn([256, 96, 5, 5]), T.randn([256]),    // conv2
    T.randn([256, 256, 1, 1]),T.randn([256]),    // mlp2_1
    T.randn([256, 256, 1, 1]),T.randn([256]),    // mlp2_2
    T.randn([384, 256, 3, 3]),T.randn([384]),    // conv3
    T.randn([384, 384, 1, 1]),T.randn([384]),    // mlp3_1
    T.randn([1000, 384, 1, 1]),T.randn([1000]),  // mlp3_2
];
const mkz = p => T.fromBuffer(new Float32Array(p.shape.reduce((a,b)=>a*b,1)), [...p.shape]);
const ms = params.map(mkz), vs = params.map(mkz);

console.error('--- Training ---');
for (const B of [1, 4, 8, 16, 32]) {
    const inp = T.randn([B, 3, 224, 224]);
    const tgt = T.randn([B, 1000]);
    let step = 0;
    const iters = B >= 32 ? 5 : 10;
    add(`train B=${B}`, bench(() => {
        step++;
        g.run(inp, tgt, params, ms, vs, 0.001, 0.9, 0.999, 1e-8,
              1 - Math.pow(0.9, step), 1 - Math.pow(0.999, step), 0);
    }, iters));
}

writeFileSync('results_js_compile.json', JSON.stringify({ model: 'NIN', framework: 'JsTorch-CG', results }, null, 2));
console.error('\nWrote results_js_compile.json');
