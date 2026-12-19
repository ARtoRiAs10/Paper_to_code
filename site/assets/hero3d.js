
(function(){
  const canvas = document.getElementById('hero3d');
  if(!canvas || !window.THREE) return;
  const renderer = new THREE.WebGLRenderer({canvas, antialias:true, alpha:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1.9, 0.1, 100);
  camera.position.set(0, 2.2, 8.5);
  camera.lookAt(0, 0, 0);

  // Glowing neural network: layered 3D nodes + edges
  const layers = [4, 6, 6, 4, 3];
  const group = new THREE.Group();
  const nodes = [];
  const palette = [0x7aa2ff, 0x9b7aff, 0xff7ab6, 0x20c6a5];
  layers.forEach((n, li) => {
    const x = (li - (layers.length - 1) / 2) * 1.7;
    for (let i = 0; i < n; i++) {
      const y = (i - (n - 1) / 2) * 0.75;
      const z = Math.sin(i * 1.7 + li) * 0.55;
      const r = 0.085 + (i % 3) * 0.02;
      const geo = new THREE.SphereGeometry(r, 16, 16);
      const mat = new THREE.MeshBasicMaterial({color: palette[(li + i) % palette.length]});
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(x, y, z);
      group.add(mesh);
      nodes.push({mesh, li, i, base: 0.085 + (i % 3) * 0.02});
    }
  });
  // Edges between adjacent layers
  for (let li = 0; li < layers.length - 1; li++) {
    const from = nodes.filter(n => n.li === li);
    const to = nodes.filter(n => n.li === li + 1);
    for (let a = 0; a < from.length; a++) {
      for (let b = 0; b < to.length; b++) {
        if ((a + b + li) % 2 !== 0) continue;
        const pts = [from[a].mesh.position.clone(), to[b].mesh.position.clone()];
        const geo = new THREE.BufferGeometry().setFromPoints(pts);
        const mat = new THREE.LineBasicMaterial({color: 0x7aa2ff, transparent:true, opacity:0.18});
        group.add(new THREE.Line(geo, mat));
      }
    }
  }
  // Orbiting ring of particles
  const ring = new THREE.Group();
  for (let i = 0; i < 70; i++) {
    const ang = (i / 70) * Math.PI * 2;
    const rad = 4.6 + Math.sin(i * 0.7) * 0.3;
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.025, 8, 8),
      new THREE.MeshBasicMaterial({color: 0x9b7aff, transparent:true, opacity:0.7}));
    m.position.set(Math.cos(ang) * rad, Math.sin(i * 1.3) * 0.7, Math.sin(ang) * rad);
    ring.add(m);
  }
  group.add(ring);
  scene.add(group);

  function resize(){
    const w = canvas.clientWidth || 800;
    const h = canvas.clientHeight || 360;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  resize();

  let t = 0;
  function animate(){
    requestAnimationFrame(animate);
    t += 0.005;
    group.rotation.y = Math.sin(t) * 0.35;
    group.rotation.x = Math.sin(t * 0.7) * 0.12;
    ring.rotation.y += 0.004;
    nodes.forEach((n, idx) => {
      const s = 1 + 0.25 * Math.sin(t * 4 + idx);
      n.mesh.scale.setScalar(s);
    });
    renderer.render(scene, camera);
  }
  animate();
})();
