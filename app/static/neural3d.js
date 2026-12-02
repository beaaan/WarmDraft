import * as THREE from "/static/vendor/three.module.min.js";

/**
 * Live 3D Weight-Space Signal Visualizer for WarmDraft.
 * Renders the actual active pass: Vocab Cues (x) -> W1 -> Fired Hidden Units (h) -> W2 -> Classes (y)
 * with curved 3D splines, flowing signal pulses, and gentle camera parallax.
 */
export class NeuralSignal3D {
  constructor(canvas, labelLayer) {
    this.canvas = canvas;
    this.labelLayer = labelLayer;
    this.reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.active = false;
    this.rafId = null;
    this.pointer = { x: 0, y: 0 };
    this.clock = new THREE.Clock();
    this.pulses = [];
    this.trackedNodes = [];
    this.ready = false;

    try {
      this.renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: true,
        alpha: true,
        powerPreference: "high-performance",
      });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

      this.scene = new THREE.Scene();
      this.camera = new THREE.PerspectiveCamera(36, 4, 0.1, 100);
      this.camera.position.set(0, 0.35, 9.2);

      // Subtle studio lighting
      const ambient = new THREE.AmbientLight(0xdbeafe, 0.9);
      const key = new THREE.DirectionalLight(0xffffff, 1.3);
      key.position.set(4, 6, 8);
      const rim = new THREE.PointLight(0x3b82f6, 2.2, 18);
      rim.position.set(-4, -2, 4);
      this.scene.add(ambient, key, rim);

      this.graphGroup = new THREE.Group();
      this.scene.add(this.graphGroup);

      // Ambient sparse background weight-space dust
      this._buildDust();

      this.ready = true;
      this._bindEvents();
      this.resize();
    } catch (err) {
      console.warn("WebGL unavailable for NeuralSignal3D:", err);
      this.ready = false;
    }
  }

  _buildDust() {
    const count = 75;
    const pos = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      pos[i * 3] = (Math.random() - 0.5) * 14;
      pos[i * 3 + 1] = (Math.random() - 0.5) * 4.2;
      pos[i * 3 + 2] = -2.2 - Math.random() * 3.5;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const mat = new THREE.PointsMaterial({
      color: 0x60a5fa,
      size: 0.045,
      transparent: true,
      opacity: 0.35,
    });
    this.dust = new THREE.Points(geo, mat);
    this.scene.add(this.dust);
  }

  _bindEvents() {
    window.addEventListener("resize", () => this.resize());
    this.canvas.addEventListener("pointermove", (e) => {
      const r = this.canvas.getBoundingClientRect();
      this.pointer.x = ((e.clientX - r.left) / Math.max(1, r.width) - 0.5) * 2;
      this.pointer.y = ((e.clientY - r.top) / Math.max(1, r.height) - 0.5) * 2;
    });
    this.canvas.addEventListener("pointerleave", () => {
      this.pointer.x = 0;
      this.pointer.y = 0;
    });
  }

  resize() {
    if (!this.ready) return;
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(120, Math.floor(rect.height));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  _clearGraph() {
    while (this.graphGroup.children.length > 0) {
      const child = this.graphGroup.children.pop();
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
        else child.material.dispose();
      }
    }
    this.pulses = [];
    this.trackedNodes = [];
    if (this.labelLayer) this.labelLayer.innerHTML = "";
  }

  /**
   * Populate the 3D network directly from an `/api/inspect` response payload.
   */
  setData(inspectRes) {
    if (!this.ready || !inspectRes || inspectRes.empty) return;
    this._clearGraph();

    const tokens = (inspectRes.tokens || [])
      .filter((t) => t.muted || Math.abs(t.push) >= 0.02)
      .slice(0, 5);
    const displayTokens = tokens.length ? tokens : (inspectRes.tokens || []).slice(0, 4);
    const units = (inspectRes.units || []).slice(0, 5);
    const topClasses = (inspectRes.arms && inspectRes.arms[0] ? inspectRes.arms[0].top : []).slice(0, 4);

    const fovRad = THREE.MathUtils.degToRad(this.camera.fov);
    const visH = 2 * Math.tan(fovRad / 2) * this.camera.position.z;
    const visW = visH * this.camera.aspect;

    const spreadY = (count, frac) => {
      if (count <= 1) return [0.22];
      const maxSpan = visH * frac;
      const span = Math.min(maxSpan, (count - 1) * (visH * 0.24));
      return Array.from({ length: count }, (_, i) => 0.28 + span / 2 - (i / (count - 1)) * span);
    };

    const xTok = -visW * 0.28;
    const xUnit = 0.0;
    const xCls = visW * 0.28;

    const tokYs = spreadY(displayTokens.length, 0.56);
    const unitYs = spreadY(units.length, 0.56);
    const clsYs = spreadY(topClasses.length, 0.48);

    const nodeGeo = new THREE.SphereGeometry(1, 20, 16);
    const unitGeo = new THREE.OctahedronGeometry(1, 1);

    // 1. Vocab cue nodes (left)
    const tokNodes = displayTokens.map((t, i) => {
      const pos = new THREE.Vector3(xTok, tokYs[i], (i % 2 === 0 ? 0.35 : -0.35));
      const color = t.muted ? 0x64748b : (t.push >= 0 ? 0x10b981 : 0xf43f5e);
      const radius = t.muted ? 0.18 : Math.min(0.32, 0.18 + Math.abs(t.push) * 0.08);
      const mat = new THREE.MeshStandardMaterial({
        color,
        emissive: color,
        emissiveIntensity: t.muted ? 0.15 : 0.75,
        roughness: 0.3,
        wireframe: Boolean(t.muted),
      });
      const mesh = new THREE.Mesh(nodeGeo, mat);
      mesh.position.copy(pos);
      mesh.scale.setScalar(radius);
      this.graphGroup.add(mesh);
      this._addLabel(pos, t.muted ? `${t.term} (muted)` : t.term, "left", t.muted ? "muted" : (t.push >= 0 ? "pos" : "neg"));
      return { data: t, pos, mesh };
    });

    // 2. Fired hidden unit nodes (middle)
    const unitNodes = units.map((u, i) => {
      const pos = new THREE.Vector3(xUnit, unitYs[i], (i % 2 === 0 ? -0.45 : 0.45));
      const color = u.push >= 0 ? 0x38bdf8 : 0xf59e0b;
      const radius = Math.min(0.36, 0.2 + Math.min(1.8, u.activation) * 0.09);
      const mat = new THREE.MeshStandardMaterial({
        color,
        emissive: color,
        emissiveIntensity: 0.7,
        roughness: 0.25,
        metalness: 0.2,
      });
      const mesh = new THREE.Mesh(unitGeo, mat);
      mesh.position.copy(pos);
      mesh.scale.setScalar(radius);
      this.graphGroup.add(mesh);
      const shortName = u.name.length > 24 ? u.name.slice(0, 22) + "…" : u.name;
      if (i < 3) this._addLabel(pos, shortName, "center", "unit");
      return { data: u, pos, mesh };
    });

    // 3. Output class nodes (right)
    const clsNodes = topClasses.map((c, i) => {
      const isWin = i === 0;
      const pos = new THREE.Vector3(xCls, clsYs[i], isWin ? 0.35 : -0.25);
      const color = isWin ? 0x3b82f6 : 0x475569;
      const radius = isWin ? 0.36 : 0.18 + c.prob * 0.14;
      const mat = new THREE.MeshStandardMaterial({
        color,
        emissive: color,
        emissiveIntensity: isWin ? 0.95 : 0.28,
        roughness: 0.25,
      });
      const mesh = new THREE.Mesh(nodeGeo, mat);
      mesh.position.copy(pos);
      mesh.scale.setScalar(radius);
      this.graphGroup.add(mesh);
      this._addLabel(pos, `${c.label} ${(c.prob * 100).toFixed(0)}%`, "right", isWin ? "win" : "cls");
      return { data: c, pos, mesh, isWin };
    });

    // 4. Curved W1 edges (tokens -> units) & signal pulses
    const pulseGeo = new THREE.SphereGeometry(0.085, 10, 10);
    const addSpline = (p0, p1, colorHex, opacity, withPulse) => {
      const mid = p0.clone().lerp(p1, 0.5);
      mid.z += (p0.y - p1.y) * 0.35;
      mid.y += 0.22;
      const curve = new THREE.QuadraticBezierCurve3(p0, mid, p1);
      const pts = curve.getPoints(32);
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity,
      });
      this.graphGroup.add(new THREE.Line(geo, mat));

      if (withPulse && !this.reducedMotion) {
        for (let k = 0; k < 2; k++) {
          const pMat = new THREE.MeshBasicMaterial({ color: colorHex });
          const pMesh = new THREE.Mesh(pulseGeo, pMat);
          this.graphGroup.add(pMesh);
          this.pulses.push({
            curve,
            mesh: pMesh,
            t: (Math.random() + k * 0.5) % 1,
            speed: 0.28 + Math.random() * 0.18,
          });
        }
      }
    };

    tokNodes.forEach((tn) => {
      if (tn.data.muted) {
        if (unitNodes[0]) addSpline(tn.pos, unitNodes[0].pos, 0x475569, 0.16, false);
        return;
      }
      let connected = false;
      unitNodes.forEach((un) => {
        const match = (un.data.terms || []).find((mt) => mt.term === tn.data.term);
        if (match) {
          connected = true;
          const col = match.w >= 0 ? 0x10b981 : 0xf43f5e;
          addSpline(tn.pos, un.pos, col, 0.58, true);
        }
      });
      if (!connected && unitNodes[0]) {
        const col = tn.data.push >= 0 ? 0x10b981 : 0xf43f5e;
        addSpline(tn.pos, unitNodes[0].pos, col, 0.28, true);
      }
    });

    // 5. Curved W2 edges (units -> classes)
    unitNodes.forEach((un) => {
      clsNodes.forEach((cn, idx) => {
        const strong = idx === 0;
        const col = strong ? (un.data.push >= 0 ? 0x60a5fa : 0xf59e0b) : 0x334155;
        addSpline(un.pos, cn.pos, col, strong ? 0.55 : 0.16, strong);
      });
    });

    this.renderOnce();
  }

  _addLabel(worldPos, text, align, kind) {
    if (!this.labelLayer) return;
    const el = document.createElement("span");
    el.className = `n3d-lbl n3d-${kind} n3d-${align}`;
    el.textContent = text;
    this.labelLayer.appendChild(el);
    this.trackedNodes.push({ worldPos: worldPos.clone(), el });
  }

  _projectLabels() {
    if (!this.labelLayer || !this.trackedNodes.length) return;
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (!w || !h) return;
    const v = new THREE.Vector3();
    for (const item of this.trackedNodes) {
      v.copy(item.worldPos).applyMatrix4(this.graphGroup.matrixWorld).project(this.camera);
      const sx = (v.x * 0.5 + 0.5) * w;
      const sy = (-v.y * 0.5 + 0.5) * h;
      item.el.style.left = `${sx.toFixed(1)}px`;
      item.el.style.top = `${sy.toFixed(1)}px`;
    }
  }

  start() {
    if (!this.ready || this.active) return;
    this.active = true;
    this.resize();
    this.clock.start();
    const loop = () => {
      if (!this.active) return;
      this.rafId = requestAnimationFrame(loop);
      this._tick();
    };
    loop();
  }

  stop() {
    this.active = false;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  renderOnce() {
    if (!this.ready) return;
    this.graphGroup.updateMatrixWorld(true);
    this.renderer.render(this.scene, this.camera);
    this._projectLabels();
  }

  _tick() {
    const dt = Math.min(0.05, this.clock.getDelta());
    const t = this.clock.elapsedTime;

    if (!this.reducedMotion) {
      // Gentle slow breathing orbit + subtle pointer parallax
      const targetRotY = Math.sin(t * 0.45) * 0.14 + this.pointer.x * 0.18;
      const targetRotX = Math.cos(t * 0.35) * 0.05 + this.pointer.y * 0.1;
      this.graphGroup.rotation.y += (targetRotY - this.graphGroup.rotation.y) * 0.08;
      this.graphGroup.rotation.x += (targetRotX - this.graphGroup.rotation.x) * 0.08;

      if (this.dust) {
        this.dust.rotation.y = t * 0.025;
      }

      for (const p of this.pulses) {
        p.t = (p.t + dt * p.speed) % 1;
        p.curve.getPoint(p.t, p.mesh.position);
      }
    }

    this.graphGroup.updateMatrixWorld(true);
    this.renderer.render(this.scene, this.camera);
    this._projectLabels();
  }
}
