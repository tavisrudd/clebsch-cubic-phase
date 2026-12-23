'use strict';
// Worked examples for "The Clebsch Cubic-Phase Codes and Their Magic".
// Every value is computed here in exact integer arithmetic. The weight
// enumerators are those of supplement/factory/certificate.json.
function createPlateControls($, element) {
  // thm:factory and its proof. A_w counts the vectors of weight w.
  const NATIVE_GOOD = [1, 0, 0, 0, 0, 0, 378, 516, 6468, 25284, 74382, 154644, 247842, 218064, 95964];
  const SYNTHESIS = [1, 0, 0, 0, 0, 0, 216, 258, 2772, 9030, 21252, 33138, 35406, 15576];
  const MODULES = {
    four: { accepted: [1, 0, 36, 120, 186], good: [1, 0, 0, 24, 24] },
    seven: { accepted: [1, 0, 0, 210, 840, 3402, 6636, 5718], good: [1, 0, 0, 0, 210, 378, 1008, 804] },
  };
  const STEPS = 10000n; // delta = k / STEPS

  // Sum of A_w (1-delta)^(n-w) (delta/6)^w, as an integer over (6 STEPS)^n.
  function weighted(list, k) {
    const n = list.length - 1, ok = 6n * (STEPS - k);
    return list.reduce((sum, count, w) => sum + BigInt(count) * ok ** BigInt(n - w) * k ** BigInt(w), 0n);
  }
  // Thirteen independent terms from one module: block error and expected raw inputs.
  function separate(name, k) {
    const m = MODULES[name], n = m.accepted.length - 1;
    const accepted = weighted(m.accepted, k), bad = accepted - weighted(m.good, k);
    const top = 6n * accepted, t = top - 7n * bad; // t/top = 1 - 7q/6
    const sum = SYNTHESIS.reduce((s, count, w) => s + BigInt(count) * t ** BigInt(w) * top ** BigInt(13 - w), 0n);
    const full = 7n ** 6n * top ** 13n;
    return { error: [full - sum, full], raw: [13n * BigInt(n) * (6n * STEPS) ** BigInt(n), accepted] };
  }
  function factory(k) {
    const d = 6n * STEPS;
    const accepted = (d ** 14n + 6n * (d - 7n * k) ** 14n) / 7n; // P (6 STEPS)^14
    const good = weighted(NATIVE_GOOD, k);
    return {
      delta: [k, STEPS],
      accept: [accepted, d ** 14n],
      error: [accepted - good, accepted],
      raw: [14n * d ** 14n, accepted],
      lower: [91n * k * k, 6n * STEPS * STEPS],
      upper: [91n * k * k * STEPS ** 12n, 6n * (STEPS - k) ** 14n],
      four: separate('four', k),
      seven: separate('seven', k),
    };
  }

  // Decimal strings from exact fractions, rounded half up.
  const value = ([a, b]) => Number(a * 10n ** 15n / b) / 1e15;
  const less = ([a, b], [c, d]) => a * d < c * b;
  function fixed([a, b], places) {
    const scaled = (2n * a * 10n ** BigInt(places) + b) / (2n * b);
    const s = scaled.toString().padStart(places + 1, '0');
    return places ? s.slice(0, -places) + '.' + s.slice(-places) : s;
  }
  function significant(q, digits) {
    const [a, b] = q;
    if (!a) return '0';
    let places = 0;
    while (a * 10n ** BigInt(places) / b < 10n ** BigInt(digits - 1)) places++;
    return fixed(q, places);
  }

  // The pages set a base of the site, so a link names the route of the Reader.
  const READ = 'paper/clebsch-cubic-phase/read/';
  const scenes = {
    factory:
      '<p>Move the input error. Both sides prepare the same six-qudit state; the native block sets the target infidelity.</p>' +
      '<div class="figure-controls"><label for="ccp-delta">input error <i>δ</i></label>' +
      '<input id="ccp-delta" type="range" min="1" max="100" step="1" value="100">' +
      '<output id="ccp-delta-out" for="ccp-delta"></output></div>' +
      '<div class="figure-controls" role="group" aria-label="Raw supply of the separate architecture">' +
      '<button type="button" data-menu="sign">Sign-only supply</button>' +
      '<button type="button" data-menu="weighted">Weighted supply</button></div>' +
      '<p>Assumed: independent uniform Z noise on the raw inputs, and ideal Clifford operations.</p>' +
      '<p id="ccp-menu"></p>' +
      '<svg class="ccp-bars" viewBox="0 0 320 132" role="img" aria-labelledby="ccp-bars-title">' +
      '<title id="ccp-bars-title">Raw magic inputs per output block</title>' +
      '<text x="4" y="14">native factory, expected</text><rect id="ccp-b0" class="ccp-native" x="4" y="20" height="11"/>' +
      '<text id="ccp-v0" x="4" y="31"></text>' +
      '<text id="ccp-l1" x="4" y="56">separate, proven lower bound</text><rect id="ccp-b1" class="ccp-bound" x="4" y="62" height="11"/>' +
      '<text id="ccp-v1" x="4" y="73"></text>' +
      '<text id="ccp-l2" x="4" y="98">separate, one construction</text><rect id="ccp-b2" class="ccp-built" x="4" y="104" height="11"/>' +
      '<text id="ccp-v2" x="4" y="115"></text></svg>' +
      '<table><thead><tr><th>Preparation</th><th>Block infidelity</th><th>Expected raw inputs</th></tr></thead><tbody>' +
      '<tr><th>Native, fourteen inputs</th><td id="ccp-q0"></td><td id="ccp-r0"></td></tr>' +
      '<tr><th id="ccp-name"></th><td id="ccp-q1"></td><td id="ccp-r1"></td></tr></tbody></table>' +
      '<p id="ccp-result" class="figure-result" role="status"></p>' +
      '<p id="ccp-why"></p>' +
      '<p id="ccp-order"></p>' +
      '<details><summary>What is assumed and what is left open</summary>' +
      '<p>Inputs are independent, with each of the six nonzero Z errors equally likely. Stabilizer preparation, ' +
      'Clifford operations, measurements, feed-forward and storage are ideal, and only raw magic inputs are counted. ' +
      'The separate side distills each term on its own with the three modules of Table 1, then uses linear-form ' +
      'cubic synthesis. Ancilla-assisted general synthesis, pooled distillers and joint synthillation are outside ' +
      'this comparison. The two constructions shown are feasible, not claimed optimal.</p></details>' +
      '<p><a class="ccp-proof" data-passage href="' + READ + '#proof-thm:factory">Read the proof of the comparison →</a></p>',
    trade:
      '<p>Take <i>p</i> = 5: ten signed points, five on each sheet. Choose a logical vector <i>u</i> whose five ' +
      'entries sum to 0 mod 5. Change the first four; the fifth follows. Here <i>u</i><sub><i>i</i></sub> is ' +
      '<i>u</i>(<i>a</i><sub><i>i</i></sub>), and the shift between the sheets is <i>t</i> = <i>a</i><sub>0</sub>, so <i>u</i>(<i>t</i>) = <i>u</i><sub>0</sub>.</p>' +
      '<div id="ccp-u" class="figure-controls" role="group" aria-label="Entries of u">' +
      [0, 1, 2, 3].map(i => '<button type="button" data-entry="' + i + '"></button>').join('') +
      '<span id="ccp-u4"></span></div>' +
      '<div class="figure-controls" role="group" aria-label="Examples of u">' +
      '<button type="button" data-u="1,4,0,0">(1,−1,0,0,0)</button>' +
      '<button type="button" data-u="0,1,4,0">(0,1,−1,0,0)</button>' +
      '<button type="button" data-u="1,1,1,1">(1,1,1,1,1)</button></div>' +
      '<p id="ccp-points"></p>' +
      '<table><thead><tr><th>Degree <i>d</i></th><th>Sum, positive sheet</th><th>Sum, negative sheet</th>' +
      '<th>Difference</th></tr></thead><tbody>' +
      [0, 1, 2, 3].map(d => '<tr><th>' + d + '</th><td></td><td></td><td></td></tr>').join('') +
      '</tbody></table>' +
      '<p id="ccp-result" class="figure-result" role="status"></p>' +
      '<p>All sums are mod 5. This checks the signed moments and the phase at one prime. The proposition holds for ' +
      'every prime <i>p</i> ≥ 5, and the distance and the uniqueness of the cubic weight are proved there, ' +
      'not shown here.</p>' +
      '<p><a class="ccp-proof" data-passage href="' + READ + '#proof-prop:translation">Read the proof →</a></p>',
  };

  const captions = {
    factory: 'Values computed exactly and shown rounded, for 0.0001 ≤ \\(\\delta\\) ≤ 0.01 in steps of 0.0001.',
    trade: 'The translation trade at \\(p=5\\): degrees 0, 1 and 2 cancel between the sheets; degree 3 is the logical phase.',
  };

  let current;

  function factoryScene(el, box) {
    const state = { k: 100, menu: 'sign' };
    function draw() {
      const v = factory(BigInt(state.k)), sign = state.menu === 'sign';
      const delta = significant(v.delta, 3), other = sign ? v.seven : v.four;
      const bound = sign ? 54 : 36, leaves = sign ? 6 : 4;
      el('ccp-delta').value = state.k;
      el('ccp-delta-out').textContent = 'δ = ' + fixed(v.delta, 4);
      el('ccp-delta').setAttribute('aria-valuetext', 'input error ' + fixed(v.delta, 4));
      for (const b of box.querySelectorAll('[data-menu]')) b.setAttribute('aria-pressed', b.dataset.menu === state.menu);
      el('ccp-menu').textContent = sign
        ? 'Sign-only menu: only cubic weights ±1 cost one raw input each, as for the native block. At least six raw inputs go into each separately purified term.'
        : 'Weighted relaxation: every nonzero cubic weight costs one raw input. This favours the separate side. At least four raw inputs go into each separately purified term.';
      el('ccp-name').textContent = sign ? 'Seven-site module, thirteen terms' : 'Weighted four-site module, thirteen terms';
      const costs = [value(v.raw), bound, value(other.raw)], top = 150;
      costs.forEach((c, i) => {
        const width = 260 * Math.min(c, top) / top;
        el('ccp-b' + i).setAttribute('width', width.toFixed(2));
        el('ccp-v' + i).setAttribute('x', (width + 8).toFixed(2));
      });
      el('ccp-v0').textContent = fixed(v.raw, 4);
      el('ccp-v1').textContent = 'at least ' + bound;
      el('ccp-v2').textContent = fixed(other.raw, 4);
      el('ccp-q0').textContent = significant(v.error, 6);
      el('ccp-r0').textContent = fixed(v.raw, 4);
      el('ccp-q1').textContent = significant(other.error, 6);
      el('ccp-r1').textContent = fixed(other.raw, 4);
      el('ccp-result').textContent = 'δ = ' + delta + ': the native factory uses ' + fixed(v.raw, 4) +
        ' raw inputs on average (the theorem: less than 16.116). Every separate construction in this menu with ' +
        'block infidelity at most ' + significant(v.error, 6) + ' costs at least ' + bound + '.';
      el('ccp-why').textContent = 'Why every term must be purified: one raw term left unpurified keeps block ' +
        'infidelity at least δ = ' + delta + ', above the target q = ' + significant(v.error, 6) +
        '. At least 9 terms are needed, and 9 × ' + leaves + ' = ' + bound + '.';
      el('ccp-order').textContent = 'The target is squeezed between 91δ²/6 = ' + significant(v.lower, 6) +
        ' and 91δ²/(6(1−δ)¹⁴) = ' + significant(v.upper, 6) + '. To leading order q ≈ 91δ²/6. ' +
        'The order of the costs does not turn anywhere in 0 < δ ≤ 0.01. The paper claims nothing above 0.01.';
    }
    el('ccp-delta').oninput = () => { state.k = Number(el('ccp-delta').value); draw(); };
    for (const b of box.querySelectorAll('[data-menu]')) b.onclick = () => { state.menu = b.dataset.menu; draw(); };
    return { state, draw };
  }

  function tradeScene(el, box) {
    const state = { u: [1, 4, 0, 0] };
    function draw() {
      const u = [...state.u];
      u.push((20 - u.reduce((a, b) => a + b, 0)) % 5);
      const signed = i => (u[i] === 4 ? '−1' : String(u[i]));
      for (const b of box.querySelectorAll('[data-entry]')) {
        const i = Number(b.dataset.entry);
        b.innerHTML = '<i>u</i><sub>' + i + '</sub> = ' + u[i];
        b.setAttribute('aria-label', 'u' + i + ' is ' + u[i] + ', raise by one mod 5');
      }
      el('ccp-u4').innerHTML = '<i>u</i><sub>4</sub> = ' + u[4];
      for (const b of box.querySelectorAll('[data-u]')) b.setAttribute('aria-pressed', b.dataset.u === state.u.join(','));
      // The positive sheet pairs u with a_i, the negative sheet with a_i + t, t = a_0.
      const plus = u, minus = u.map(x => (x + u[0]) % 5);
      el('ccp-points').textContent = 'Values of u on the positive sheet: ' + plus.join(', ') +
        '. On the negative sheet, each shifted by u₀ = ' + u[0] + ': ' + minus.join(', ') + '.';
      const sum = (list, d) => list.reduce((s, x) => s + x ** d, 0) % 5;
      const rows = box.querySelectorAll('tbody tr');
      for (let d = 0; d < 4; d++) {
        const a = sum(plus, d), b = sum(minus, d), cells = rows[d].querySelectorAll('td');
        cells[0].textContent = a;
        cells[1].textContent = b;
        cells[2].textContent = (a - b + 5) % 5;
      }
      const q = u.reduce((s, x) => s + x * x, 0) % 5, phase = ((-3 * u[0] * q) % 5 + 5) % 5;
      el('ccp-result').textContent = 'u = (' + u.map((x, i) => signed(i)).join(', ') + '), q(u) = ' + q +
        ', so F(u) = −3·u₀·q(u) = ' + phase + ' mod 5. ' +
        (phase ? 'Only the cubic sum tells the sheets apart.' : 'Here the cubic sums agree as well.');
    }
    for (const b of box.querySelectorAll('[data-entry]')) b.onclick = () => {
      const i = Number(b.dataset.entry);
      state.u[i] = (state.u[i] + 1) % 5;
      draw();
    };
    for (const b of box.querySelectorAll('[data-u]')) b.onclick = () => { state.u = b.dataset.u.split(',').map(Number); draw(); };
    return { state, draw };
  }

  function show(scene) {
    if (!scenes[scene]) { current = null; return; }
    const box = element('div', '', 'figure-body ccp');
    box.innerHTML = scenes[scene];
    $('model').replaceChildren(box);
    $('figtitle').textContent = 'Interactive figure';
    $('kind').textContent = '';
    $('caption').textContent = captions[scene];
    const el = id => box.querySelector('#' + id);
    const made = (scene === 'factory' ? factoryScene : tradeScene)(el, box);
    current = {
      save: () => ({ scene, ...structuredClone(made.state) }),
      restore: ({ scene: _, ...saved }) => { Object.assign(made.state, saved); made.draw(); },
    };
    made.draw();
  }

  return {
    show,
    save: () => current?.save(),
    restore(scene, saved) { if (saved && saved.scene === scene) current?.restore(saved); },
  };
}
