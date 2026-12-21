import * as THREE from "three";
import { SparkRenderer, SplatMesh } from "/spark.js";
const gl = new THREE.WebGLRenderer({
  alpha: true,
  preserveDrawingBuffer: true,
  antialias: false,
});
gl.setClearColor(0, 0);
const scene = new THREE.Scene(),
  camera = new THREE.PerspectiveCamera();
const spark = new SparkRenderer({
  renderer: gl,
  autoUpdate: false,
  enableLod: false,
  sortRadial: false,
});
scene.add(spark);
window.start = async () => {
  const mesh = new SplatMesh({ url: "/scene.spz" });
  scene.add(mesh);
  await mesh.initialized;
};
const tabletop = new THREE.Group();
tabletop.matrixAutoUpdate = false;
scene.add(tabletop);
function makeCar(rgb) {
  const car = new THREE.Group();
  const paint = new THREE.Color().setRGB(...rgb.map((v) => v / 255), THREE.SRGBColorSpace);
  function box(position, dimensions, color) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(...dimensions), new THREE.MeshBasicMaterial({color}));
    mesh.position.set(...position);
    car.add(mesh);
  }
  box([0, 0, 0.026], [0.056, 0.128, 0.032], paint);
  box([0, -0.006, 0.049], [0.050, 0.070, 0.020], paint.clone().multiplyScalar(0.82));
  box([-0.025, -0.006, 0.050], [0.004, 0.050, 0.012], 0x3e4851);
  for (const y of [-0.039, 0.039]) box([-0.028, y, 0.013], [0.012, 0.024, 0.022], 0x272627);
  return car;
}
window.drawView = async ({ matrix, k, w, h, expected, toy_frame, cars }) => {
  tabletop.visible = Boolean(cars);
  if (cars) {
    tabletop.matrix.set(...toy_frame.flat());
    cars.forEach(({xyz, rgb}, i) => {
      if (!tabletop.children[i]) tabletop.add(makeCar(rgb));
      tabletop.children[i].position.set(...xyz);
    });
    tabletop.updateMatrixWorld(true);
  }
  gl.setSize(w, h, false);
  const n = 0.01,
    f = 200;
  camera.matrixAutoUpdate = false;
  camera.matrix.set(...matrix.flat());
  camera.updateMatrixWorld(true);
  const fx = k[0][0],
    fy = k[1][1],
    cx = k[0][2] + 0.5,
    cy = k[1][2] + 0.5;
  camera.projectionMatrix.makePerspective(
    (-cx * n) / fx,
    ((w - cx) * n) / fx,
    (cy * n) / fy,
    (-(h - cy) * n) / fy,
    n,
    f,
  );
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  await spark.update({ scene, camera });
  for (let i = 0; i < 600; i++) {
    gl.render(scene, camera);
    await new Promise((ok) => setTimeout(ok, 10));
    if (i >= 2 && !spark.sorting && !spark.sortDirty) {
      gl.render(scene, camera);
      if (expected) {
        const ctx = gl.getContext();
        const pixels = new Uint8Array(4 * w * h);
        ctx.readPixels(0, 0, w, h, ctx.RGBA, ctx.UNSIGNED_BYTE, pixels);
        let mass = 0,
          mx = 0,
          my = 0;
        for (let i = 0; i < w * h; i++) {
          const alpha = pixels[4 * i + 3];
          mass += alpha;
          mx += (i % w) * alpha;
          my += (h - 1 - Math.floor(i / w)) * alpha;
        }
        if (
          !mass ||
          Math.hypot(mx / mass - expected[0], my / mass - expected[1]) > 0.25
        )
          throw Error("SPZ camera fixture failed at " + [mx / mass, my / mass]);
      }
      return gl.domElement.toDataURL("image/png");
    }
  }
  throw Error("Spark depth sorting did not settle");
};
