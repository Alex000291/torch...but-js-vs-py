/**
 * Seq2Seq Benchmark (JsTorch CompiledGraph)
 * Architecture: Encoder-Decoder with GRU
 *   Encoder: GRU(input_size, hidden_size) via rnn_cudnn (mode=3)
 *   Decoder: GRU(input_size, hidden_size) with h0=encoder h_n + Linear(hidden_size, vocab_size)
 * Input: [B, enc_seq, input_size], Target: [B, dec_seq, vocab_size]
 * Decoder input passed as buffer.
 * Config: input_size=64, hidden_size=128, enc_seq=20, dec_seq=20, vocab_size=100
 */
import { writeFileSync } from 'fs';
import { Tensor } from '../../jstorch.js';
import { native } from '../../jstorch.js';

const T = native.Tensor;

const _sync = Tensor.randn([1]);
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

const input_size = 64, hidden_size = 128, enc_seq = 20, dec_seq = 20, vocab_size = 100;

console.error('=== Seq2Seq (JsTorch cuDNN CG) ===\n');
console.error('--- Training ---');

for (const B of [1, 8, 32]) {
    const g = new native.CompiledGraph();
    const xi = g.input();       // encoder input [B, enc_seq, input_size]
    const ti = g.target();      // target output [B, dec_seq, vocab_size]

    // Decoder input as buffer (non-trainable, supplied each run)
    const dec_in = g.buffer();  // [B, dec_seq, input_size]

    // Encoder GRU params (mode=3 → GRU: 3*hidden gates)
    const enc_wih = g.param(), enc_whh = g.param(), enc_bih = g.param(), enc_bhh = g.param();
    const [enc_y, enc_hy] = g.rnn_cudnn(xi, null, null,
        [enc_wih], [enc_whh], [enc_bih], [enc_bhh], 3, hidden_size, 1, 0);

    // Decoder GRU params (initial hidden = encoder's h_n)
    const dec_wih = g.param(), dec_whh = g.param(), dec_bih = g.param(), dec_bhh = g.param();
    const [dec_y, dec_hy] = g.rnn_cudnn(dec_in, enc_hy, null,
        [dec_wih], [dec_whh], [dec_bih], [dec_bhh], 3, hidden_size, 1, 0);

    // FC applied to decoder output: [B, dec_seq, hidden] → [B*dec_seq, hidden] → [B*dec_seq, vocab]
    const fc_w = g.param(), fc_b = g.param();
    const dec_flat = g.reshape(dec_y, [-1, hidden_size]);
    const logits_flat = g.add(g.matmul(dec_flat, g.transpose(fc_w)), fc_b);
    const logits = g.reshape(logits_flat, [-1, dec_seq, vocab_size]);

    // Loss: sum(mean((logits - target)^2, dim=2))
    g.setOutput(g.sum(g.mean(g.pow_scalar(g.sub(logits, ti), 2), 2, false), -1, false));

    const params = [
        // Encoder GRU
        Tensor.randn([3 * hidden_size, input_size]),
        Tensor.randn([3 * hidden_size, hidden_size]),
        Tensor.zeros([3 * hidden_size]),
        Tensor.zeros([3 * hidden_size]),
        // Decoder GRU
        Tensor.randn([3 * hidden_size, input_size]),
        Tensor.randn([3 * hidden_size, hidden_size]),
        Tensor.zeros([3 * hidden_size]),
        Tensor.zeros([3 * hidden_size]),
        // FC
        Tensor.randn([vocab_size, hidden_size]),
        Tensor.randn([vocab_size]),
    ];
    const mkz = p => T.fromBuffer(new Float32Array(p.shape.reduce((a,b)=>a*b,1)), [...p.shape]);
    const ms = params.map(mkz), vs = params.map(mkz);

    const src = Tensor.randn([B, enc_seq, input_size]);
    const tgt_in = Tensor.randn([B, dec_seq, input_size]);
    const target = Tensor.randn([B, dec_seq, vocab_size]);
    let step = 0;
    const iters = B >= 32 ? 5 : 10;
    add(`train B=${B}`, bench(() => {
        step++;
        g.run(src, target, params, ms, vs, 0.001, 0.9, 0.999, 1e-8,
              1 - Math.pow(0.9, step), 1 - Math.pow(0.999, step), 0, [tgt_in]);
    }, iters));
}

writeFileSync('results_js_compile.json', JSON.stringify({ model: 'Seq2Seq (cuDNN CG)', framework: 'JsTorch', results }, null, 2));
console.error('\nWrote results_js_compile.json');
