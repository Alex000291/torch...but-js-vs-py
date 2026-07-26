/**
 * VGG-11 Benchmark (JsTorch CompiledGraph)
 * Same architecture as bench_eager.js
 * 8 conv layers (64->128->256->256->512->512->512->512) with MaxPool + 3 FC layers
 * Input: [B, 3, 224, 224], Output: 1000 classes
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

console.error('=== VGG-11 (JsTorch CompiledGraph) ===\n');

// Build graph
const g = new native.CompiledGraph();
const xi = g.input(), ti = g.target();

// Param slots (conv weights [cout, cin, 3, 3], biases [cout])
const pw_c1 = g.param(), pb_c1 = g.param(); // Conv2d(3,64,3,p=1)
const pw_c2 = g.param(), pb_c2 = g.param(); // Conv2d(64,128,3,p=1)
const pw_c3 = g.param(), pb_c3 = g.param(); // Conv2d(128,256,3,p=1)
const pw_c4 = g.param(), pb_c4 = g.param(); // Conv2d(256,256,3,p=1)
const pw_c5 = g.param(), pb_c5 = g.param(); // Conv2d(256,512,3,p=1)
const pw_c6 = g.param(), pb_c6 = g.param(); // Conv2d(512,512,3,p=1)
const pw_c7 = g.param(), pb_c7 = g.param(); // Conv2d(512,512,3,p=1)
const pw_c8 = g.param(), pb_c8 = g.param(); // Conv2d(512,512,3,p=1)
const pw_f1 = g.param(), pb_f1 = g.param(); // Linear(512*7*7, 4096)
const pw_f2 = g.param(), pb_f2 = g.param(); // Linear(4096, 4096)
const pw_f3 = g.param(), pb_f3 = g.param(); // Linear(4096, 1000)

// Forward: Block 1
let h = g.conv2d(xi, pw_c1, pb_c1, 1, 1, 1, 1, 1, 1, 1);
h = g.relu(h);
h = g.max_pool2d(h, 2, 2, 2, 2, 0, 0);
// Block 2
h = g.conv2d(h, pw_c2, pb_c2, 1, 1, 1, 1, 1, 1, 1);
h = g.relu(h);
h = g.max_pool2d(h, 2, 2, 2, 2, 0, 0);
// Block 3
h = g.conv2d(h, pw_c3, pb_c3, 1, 1, 1, 1, 1, 1, 1);
h = g.relu(h);
h = g.conv2d(h, pw_c4, pb_c4, 1, 1, 1, 1, 1, 1, 1);
h = g.relu(h);
h = g.max_pool2d(h, 2, 2, 2, 2, 0, 0);
// Block 4
h = g.conv2d(h, pw_c5, pb_c5, 1, 1, 1, 1, 1, 1, 1);
h = g.relu(h);
h = g.conv2d(h, pw_c6, pb_c6, 1, 1, 1, 1, 1, 1, 1);
h = g.relu(h);
h = g.max_pool2d(h, 2, 2, 2, 2, 0, 0);
// Block 5
h = g.conv2d(h, pw_c7, pb_c7, 1, 1, 1, 1, 1, 1, 1);
h = g.relu(h);
h = g.conv2d(h, pw_c8, pb_c8, 1, 1, 1, 1, 1, 1, 1);
h = g.relu(h);
h = g.max_pool2d(h, 2, 2, 2, 2, 0, 0);
// Classifier
h = g.reshape(h, [-1, 512 * 7 * 7]);
h = g.relu(g.add(g.matmul(h, g.transpose(pw_f1)), pb_f1));
h = g.relu(g.add(g.matmul(h, g.transpose(pw_f2)), pb_f2));
const out = g.add(g.matmul(h, g.transpose(pw_f3)), pb_f3);

// Loss: sum(mean((out - target)^2, dim=1))
g.setOutput(g.sum(g.mean(g.pow_scalar(g.sub(out, ti), 2), 1, false), -1, false));

// Init param tensors
const params = [
    T.randn([64, 3, 3, 3]),    T.randn([64]),
    T.randn([128, 64, 3, 3]),  T.randn([128]),
    T.randn([256, 128, 3, 3]), T.randn([256]),
    T.randn([256, 256, 3, 3]), T.randn([256]),
    T.randn([512, 256, 3, 3]), T.randn([512]),
    T.randn([512, 512, 3, 3]), T.randn([512]),
    T.randn([512, 512, 3, 3]), T.randn([512]),
    T.randn([512, 512, 3, 3]), T.randn([512]),
    T.randn([4096, 512 * 7 * 7]), T.randn([4096]),
    T.randn([4096, 4096]),     T.randn([4096]),
    T.randn([1000, 4096]),     T.randn([1000]),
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

writeFileSync('results_js_compile.json', JSON.stringify({ model: 'VGG-11', framework: 'JsTorch-CG', results }, null, 2));
console.error('\nWrote results_js_compile.json');
