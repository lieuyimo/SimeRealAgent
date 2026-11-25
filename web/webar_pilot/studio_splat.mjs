import * as THREE from "three";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

export async function loadSplatBackdrop(canvas, config) {
  const { width_px: width, height_px: height } = config.camera;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
  renderer.setSize(width, height, false);
  renderer.setClearColor(0x0f172a);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, width / height, 0.02, 10);
  const spark = new SparkRenderer({ renderer });
  const splats = new SplatMesh({ url: config.splat_url, raycastable: false });
  splats.matrixAutoUpdate = false;
  splats.matrix.set(...config.world_from_splat_m.flat());
  splats.matrixWorldNeedsUpdate = true;
  scene.add(spark, splats);

  function setCamera(spec) {
    camera.position.set(...spec.pos_m);
    const target = new THREE.Vector3(...spec.lookat_m);
    const forward = target.clone().sub(camera.position).normalize();
    camera.up.set(0, Math.abs(forward.z) < 0.98 ? 0 : 1, Math.abs(forward.z) < 0.98 ? 1 : 0);
    camera.fov = spec.fovy_deg;
    camera.updateProjectionMatrix();
    camera.lookAt(target);
    camera.updateMatrixWorld();
  }

  try {
    await splats.initialized;
    if (!splats.numSplats) throw new Error("The Gaussian splat is empty.");
    setCamera(config.camera);
    renderer.render(scene, camera);
  } catch (error) {
    splats.dispose();
    spark.dispose();
    renderer.dispose();
    throw error;
  }

  return {
    setCamera,
    setVisible(visible) {
      canvas.hidden = !visible;
      renderer.setAnimationLoop(visible ? () => renderer.render(scene, camera) : null);
    },
  };
}
