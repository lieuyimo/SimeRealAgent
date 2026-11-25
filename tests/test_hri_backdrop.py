import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from webar_bbo.hri_backdrop import load_backdrop
from webar_bbo.hri_rehearsal import HriRehearsal, rehearsal_scene


class TestHriBackdrop(unittest.TestCase):
    def test_registered_camera_and_provenance_are_used(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            camera = rehearsal_scene(0).camera.to_dict()
            camera["fovy_deg"] = 40
            (root / "scene.json").write_text(json.dumps({
                "photo": "fixed.png", "splat": "bench.ply", "alignment": "alignment.json",
                "camera": camera, "bench_origin_world_m": [0, 0, 0.83],
            }))
            (root / "fixed.png").write_bytes(b"fixed-image fixture")
            (root / "bench.ply").write_bytes(b"splat fixture")
            alignment = {
                "bench_from_splat_m": [[0, -0.1, 0, 0], [0.1, 0, 0, 0], [0, 0, 0.1, 0.05], [0, 0, 0, 1]],
                "passes_holdout_tolerance": True,
            }
            (root / "alignment.json").write_text(json.dumps(alignment))
            backdrop = load_backdrop(root)
            self.assertAlmostEqual(backdrop.world_from_splat_m[2][3], 0.88)

            request = {"participant": "R000", "period": 1, "request_id": "first_start", "action": "start"}
            store = HriRehearsal(root, backdrop=backdrop)
            state = store.advance(request)
            self.assertEqual(state["scene"]["camera"]["fovy_deg"], 40)
            self.assertEqual(state["backdrop"]["splat_url"], "/hri-backdrop/splat.ply")
            row = json.loads(store.log_path.read_text())
            self.assertEqual(row["backdrop_id"], backdrop.asset_id)
            self.assertEqual(row["presentation"], "photo")
            with self.assertRaisesRegex(ValueError, "another backdrop"):
                HriRehearsal(root).advance({**request, "action": "status"})

            alignment["bench_from_splat_m"][2][2] = -0.1
            (root / "alignment.json").write_text(json.dumps(alignment))
            with self.assertRaisesRegex(ValueError, "proper rotation"):
                load_backdrop(root)
