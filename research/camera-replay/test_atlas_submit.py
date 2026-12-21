"""Exercise the live client's URL resolution and resume receipts without network access."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import atlas_trial as trial
import httpx


class AtlasSubmissionTest(unittest.TestCase):
    def test_two_jobs_share_assets_and_resume_after_lost_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "inputs").mkdir()
            frames = []
            for i in range(16):
                row = {"index": i, "camera": {"index": i}}
                for field, ext in (("image", "png"), ("depth", "exr")):
                    path = out / "inputs" / f"{i}.{ext}"
                    path.write_bytes(path.name.encode())
                    row[field] = trial.digest(path)
                frames.append(row)
            trial.write_json(
                out / "inputs.json", {"frames": frames, "walk": trial.WALK}
            )

            uploaded = []
            submitted = []

            def serve(request):
                self.assertEqual(request.headers["WLT-Api-Key"], "fixture")
                path = request.url.path.removeprefix("/api/v2/")
                if path == "assets":
                    asset = json.loads(request.content)["asset"]
                    uploaded.append(asset["displayName"])
                    return httpx.Response(200, json={"id": asset["displayName"]})
                if path == "tasks:posedImages2Splats":
                    body = json.loads(request.content)
                    submitted.append((request.headers["Idempotency-Key"], body))
                    if len(submitted) == 1:
                        raise httpx.ReadTimeout("lost submission response")
                    return httpx.Response(
                        200, json={"id": "refined" if body["refine"] else "draft"}
                    )
                self.assertIn(path, ("operations/draft", "operations/refined"))
                asset = {"assetId": "output", "url": "https://example.invalid/model"}
                result = {"draftSplat": asset, "refinedSplats": {"10": asset}}
                return httpx.Response(200, json={"done": True, "response": result})

            transport = httpx.MockTransport(serve)
            client = httpx.Client
            download = httpx.Response(
                200,
                request=httpx.Request("GET", "https://example.invalid/model"),
                content=b"fixture",
            )
            with (
                patch.dict(trial.os.environ, {"WLT_API_KEY": "fixture"}),
                patch.object(
                    trial.httpx,
                    "Client",
                    lambda **kwargs: client(transport=transport, **kwargs),
                ),
                patch.object(trial.httpx, "get", return_value=download) as fetch,
            ):
                with self.assertRaises(httpx.ReadTimeout):
                    trial.submit(out)
                trial.submit(out)
                trial.submit(out)
            self.assertEqual(len(set(uploaded)), 32)
            self.assertEqual(len(uploaded), 32)
            self.assertEqual(len(submitted), 3)
            self.assertEqual(submitted[0], submitted[1])
            self.assertNotEqual(submitted[1][0], submitted[2][0])
            bodies = [body for _, body in submitted]
            self.assertEqual([b["refine"] for b in bodies], [False, False, True])
            self.assertEqual(bodies[0]["posedFrames"], bodies[2]["posedFrames"])
            for i, frame in enumerate(bodies[0]["posedFrames"]):
                self.assertEqual(frame["imageAsset"], {"assetId": f"{i}.png"})
                self.assertEqual(
                    frame["depth"], {"depthAsset": {"assetId": f"{i}.exr"}}
                )
            self.assertEqual(fetch.call_count, 2)
            for call in fetch.call_args_list:
                self.assertNotIn("headers", call.kwargs)


if __name__ == "__main__":
    unittest.main()
