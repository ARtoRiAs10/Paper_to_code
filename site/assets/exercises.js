
(function(){
  const $ = id => document.getElementById(id);

  // 1) CoT + Self-Consistency
  window.cotSample = function(){
    const out = $('cot-out'); if(!out) return;
    const votes = {}; let html = '';
    for (let seed = 0; seed < 5; seed++){
      const ans = (seed % 4 === 3) ? '8' : '7';
      votes[ans] = (votes[ans] || 0) + 1;
      html += '<div class="lab-line"><span class="tag">seed ' + seed + '</span>3 + 4 = ' + ans + ' <span class="muted">→ Answer: ' + ans + '</span></div>';
    }
    const winner = Object.entries(votes).sort((a,b)=> b[1]-a[1] || a[0].localeCompare(b[0]))[0];
    html += '<div class="lab-result">Majority vote: <b>' + winner[0] + '</b> · counts: ' + JSON.stringify(votes) + '</div>';
    out.innerHTML = html;
  };

  // 2) ReAct
  const reactSteps = [
    {thought:'First compute 3 + 4.', action:'calculator[3 + 4]', obs:'7'},
    {thought:'Now multiply the result by 5.', action:'calculator[7 * 5]', obs:'35'},
    {thought:'All steps done.', action:null, obs:null, final:'35'}
  ];
  let reactI = 0;
  window.reactStep = function(){
    const out = $('react-out'); if(!out) return;
    if (reactI >= reactSteps.length){
      out.innerHTML += '<div class="lab-result">Complete — Final Answer: 35</div>'; return;
    }
    const s = reactSteps[reactI++];
    let html = '<div class="lab-line"><span class="tag">step ' + reactI + '</span><b>Thought:</b> ' + s.thought + '</div>';
    if (s.action) {
      html += '<div class="lab-line"><b>Action:</b> <code>' + s.action + '</code></div>';
      html += '<div class="lab-line"><b>Observation:</b> ' + s.obs + '</div>';
    } else {
      html += '<div class="lab-result">Final Answer: <b>' + s.final + '</b></div>';
    }
    out.innerHTML += html;
  };
  window.reactReset = function(){
    reactI = 0;
    const out = $('react-out');
    if (out) out.innerHTML = '<div class="muted">Click Run step — question: What is 3 + 4 multiplied by 5?</div>';
  };

  // 3) Tree-of-Thoughts beam search on a 5x5 grid
  window.runTot = function(width){
    const out = $('tot-out'); const grid = $('tot-grid');
    if (!out || !grid) return;
    const start = [0,0], goal = [2,2], size = 5;
    const manhattan = s => Math.abs(s[0]-goal[0]) + Math.abs(s[1]-goal[1]);
    const neighbors = s => [[s[0]+1,s[1]],[s[0],s[1]+1],[s[0]-1,s[1]],[s[0],s[1]-1]].filter(([x,y]) => x>=0 && x<size && y>=0 && y<size);
    let beam = [[start]]; let expanded = 0; let found = null; let finalBeam = beam;
    for (let d = 0; d < 5 && !found; d++){
      let cands = []; const seen = new Set();
      for (const path of beam){
        const last = path[path.length-1];
        for (const nxt of neighbors(last)){
          expanded++;
          const key = nxt.join(',');
          if (seen.has(key)) continue;
          seen.add(key);
          const np = path.concat([nxt]);
          if (nxt[0] === goal[0] && nxt[1] === goal[1]){ found = np; break; }
          cands.push([manhattan(nxt), np]);
        }
        if (found) break;
      }
      if (found) break;
      cands.sort((a,b) => a[0]-b[0] || String(a[1]).localeCompare(String(b[1])));
      beam = cands.slice(0, width).map(t => t[1]);
      finalBeam = beam;
    }
    const path = found || (finalBeam[0] || [start]);
    const onPath = new Set(path.map(p => p.join(',')));
    const cells = [];
    for (let y = 0; y < size; y++){
      for (let x = 0; x < size; x++){
        const key = x + ',' + y;
        let cls = 'tot-cell';
        if (key === '0,0') cls += ' start';
        if (key === '2,2') cls += ' goal';
        if (onPath.has(key)) cls += ' path';
        cells.push('<div class="' + cls + '">' + key + '</div>');
      }
    }
    grid.innerHTML = cells.join('');
    out.innerHTML = '<div class="lab-result">beam width ' + width + ' · success=' + (found ? 'true' : 'false') +
      ' · nodes expanded=' + expanded + ' · path length=' + (path.length - 1) + '</div>';
  };

  // 4) Reflexion
  const reflGuesses = [
    {guess:1, fb:'too low (guess higher)', refl:'The guess 1 was too low. I should try higher.'},
    {guess:3, fb:'too low (guess higher)', refl:'The guess 3 was too low. I should try higher.'},
    {guess:4, fb:'correct', refl:'Guess 4 was correct.'}
  ];
  let reflI = 0;
  window.reflStep = function(){
    const out = $('refl-out'); if(!out) return;
    if (reflI >= reflGuesses.length){
      out.innerHTML += '<div class="lab-result">Complete — success in ' + reflI + ' trials</div>'; return;
    }
    const g = reflGuesses[reflI++];
    out.innerHTML += '<div class="lab-line"><span class="tag">trial ' + reflI + '</span>guess <b>' + g.guess + '</b> → <i>' + g.fb + '</i>' +
      (g.fb === 'correct' ? '' : '<br><span class="muted">reflection: ' + g.refl + '</span>') + '</div>';
  };
  window.reflReset = function(){
    reflI = 0;
    const out = $('refl-out');
    if (out) out.innerHTML = '<div class="muted">Secret is 4 (range 1..5). Click Run trial.</div>';
  };

  // 5) GRPO advantages
  window.calcGrpo = function(){
    const raw = (($('grpo-rewards') && $('grpo-rewards').value) || '').split(',').map(x => parseFloat(x.trim())).filter(x => !isNaN(x));
    const out = $('grpo-out'); if(!out) return;
    if (raw.length < 2){ out.innerHTML = '<div class="lab-result">Enter at least 2 rewards.</div>'; return; }
    const mean = raw.reduce((a,b) => a+b, 0) / raw.length;
    const variance = raw.reduce((a,b) => a + (b-mean)*(b-mean), 0) / (raw.length - 1);
    const std = Math.sqrt(variance) || 1e-8;
    const adv = raw.map(r => ((r - mean) / std).toFixed(3));
    out.innerHTML = '<div class="lab-result">mean=' + mean.toFixed(3) + ' · std=' + std.toFixed(3) +
      '<br>advantages: <b>[' + adv.join(', ') + ']</b></div>';
  };

  // 6) DPO loss
  window.calcDpo = function(){
    const lc = +$('dpo-lc').value, lr = +$('dpo-lr').value, rc = +$('dpo-rc').value, rr = +$('dpo-rr').value, beta = +$('dpo-beta').value;
    const margin = beta * ((lc - rc) - (lr - rr));
    const loss = -Math.log(1 / (1 + Math.exp(-margin)));
    $('dpo-out').innerHTML = '<div class="lab-result">reward margin = <b>' + margin.toFixed(4) +
      '</b> · DPO loss = <b>' + loss.toFixed(4) + '</b></div>';
  };

  // 7) RAG retriever
  const ragDocs = [
    'The capital of France is Paris.',
    'The capital of Japan is Tokyo.',
    'Water boils at 100 degrees Celsius.',
    'The speed of light is 299792458 m/s.',
    'The largest planet is Jupiter.'
  ];
  function tokenize(s){ return s.toLowerCase().match(/[a-z0-9]+/g) || []; }
  window.calcRag = function(){
    const q = tokenize($('rag-q').value);
    const out = $('rag-out'); if(!out) return;
    if (!q.length){ out.innerHTML = '<div class="lab-result">Enter a question.</div>'; return; }
    const N = ragDocs.length;
    const docs = ragDocs.map(tokenize);
    const df = {};
    docs.forEach(toks => new Set(toks).forEach(t => df[t] = (df[t] || 0) + 1));
    const idf = t => Math.log((1 + N) / (1 + (df[t] || 0))) + 1;
    function vec(toks){
      const tf = {}; toks.forEach(t => tf[t] = (tf[t] || 0) + 1);
      const v = {};
      for (const [t, c] of Object.entries(tf)) if (t in df) v[t] = c * idf(t);
      const norm = Math.sqrt(Object.values(v).reduce((a,b) => a + b*b, 0)) || 1;
      for (const t in v) v[t] /= norm;
      return v;
    }
    const qv = vec(q);
    const qset = new Set(q);
    const scores = docs.map((toks, i) => {
      const dv = vec(toks);
      let s = 0; for (const t in qv) s += qv[t] * (dv[t] || 0);
      return [i, s, [...new Set(toks)].filter(t => qset.has(t)).length];
    });
    scores.sort((a,b) => b[1]-a[1] || b[2]-a[2]);
    const top = scores.slice(0, 2);
    const best = ragDocs[top[0][0]];
    const m = best.match(/(?:is|are|was|at)\s+([^.]+)/);
    const ans = m ? m[1].trim() : best;
    out.innerHTML = '<div class="lab-result">top docs: ' + top.map(t => '#' + t[0] + ' (' + t[1].toFixed(3) + ')').join(' · ') +
      '<br>answer from top doc: <b>' + ans + '</b></div>';
  };

  document.addEventListener('DOMContentLoaded', function(){
    if ($('cot-out')) cotSample();
    reactReset(); reflReset();
    if ($('tot-grid')) runTot(2);
    if ($('grpo-out')) calcGrpo();
    if ($('dpo-out')) calcDpo();
    if ($('rag-out')) { $('rag-q').value = 'What is the capital of France?'; calcRag(); }
  });
})();
