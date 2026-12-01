import os
import cv2
import requests
import numpy as np
import numpy as np
from src.models import Venue, CompositeResult
from src.discovery.qualification import qualify
from src.imagery.acquisition import pick_best
from src.imagery.validation import image_quality_ok
from src.compositing.segmentation import segment_planter_opencv
from src.compositing.scale import estimate_scale_px_per_m
from src.compositing.compositor import composite
from src.quality.image_quality import gate as img_gate
from src.quality.composite_quality import gate as comp_gate


class Pipeline:
    def __init__(self, venue_provider, image_provider, planter_img, output_dir="outputs"):
        self.venue_provider = venue_provider
        self.image_provider = image_provider
        self.planter_img = planter_img
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def run(self, lat, lon, radius_m=1000, max_venues=3):
        venues = self.venue_provider.discover(lat, lon, radius_m)[:max_venues]
        results = []
        planter_mask = segment_planter_opencv(self.planter_img)
        for v in venues:
            qa = qualify(v)
            if not qa.accepted:
                continue
            cands = self.image_provider.candidates(v)
            best = pick_best(cands)
            if best is None:
                best = None
            # mock image load: generate a placeholder scene
            scene = np.full((720, 1080, 3), 180, dtype=np.uint8)
            # sky
            scene[:200, :] = (210, 220, 230)
            # facade
            cv2.rectangle(scene, (200, 150), (880, 700), (150, 140, 130), -1)
            # door
            cv2.rectangle(scene, (460, 320), (620, 700), (90, 70, 50), -1)
            # windows
            cv2.rectangle(scene, (260, 220), (400, 360), (100, 150, 180), -1)
            cv2.rectangle(scene, (680, 220), (820, 360), (100, 150, 180), -1)
            # pavement
            cv2.rectangle(scene, (0, 700), (1080, 720), (160, 160, 160), -1)
            noise = np.random.randint(0, 8, scene.shape, dtype=np.uint8)
            scene = cv2.add(scene, noise)
            ok, reasons = img_gate(scene)
            if not ok:
                continue
            scale = estimate_scale_px_per_m(scene.shape[0])
            planter_px = int(scale * 0.6)  # planter ~0.6m wide
            out = composite(scene, self.planter_img, planter_mask, scale_px=planter_px)
            cok, creasons = comp_gate(scene, out)
            before_path = os.path.join(self.output_dir, f"{v.id}_before.png")
            after_path = os.path.join(self.output_dir, f"{v.id}_after.png")
            cv2.imwrite(before_path, scene)
            cv2.imwrite(after_path, out)
            results.append(CompositeResult(v.id, before_path, after_path,
                                          "accepted" if cok else "rejected", creasons))
        return results
