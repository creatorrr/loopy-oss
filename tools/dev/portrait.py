"""Draw Loopy from the front, in the colours that she has, for the card of her own voice: python tools/dev/portrait.py assets/portrait.jpg

It takes a machine with graphics, so it was done once on a Mac. The little figure in the picture (``perception/figure.py``) has orange ears to
be seen at that size. These are black, like the real ones.
"""

import sys

import cv2
import mujoco
import numpy as np

from loopy.perception.figure import Figure

SIDE, HIGH = 1200, 610
UP = 0., -2., 0., 0., -10., 10., .002, 0., 0.  # as she looks at somebody


def main():
    one = Figure(True)
    ears = one.model.geom_matid == one.model.material("ear").id
    one.model.geom_matid[ears] = one.model.material("dark").id
    one.draw(UP)  # puts every part in its place
    one.camera.lookat[:], one.camera.distance, one.camera.elevation = (0., 0., .19), 1.12, -8.
    one.model.vis.global_.offwidth = one.model.vis.global_.offheight = SIDE
    with mujoco.Renderer(one.model, SIDE, SIDE) as big:
        big.update_scene(one.data, one.camera)
        picture = cv2.cvtColor(big.render(), cv2.COLOR_RGB2BGR)
        big.enable_segmentation_rendering()
        big.update_scene(one.data, one.camera)
        picture[big.render()[:, :, 0] < 0] = 214, 224, 230
    one.close()
    seen = np.argwhere((picture != (214, 224, 230)).any(2))
    (top, _), (bottom, _) = seen.min(0), seen.max(0)
    half = round(.36 * (bottom - top))
    picture = picture[max(0, top - 24):bottom + 24, SIDE // 2 - half:SIDE // 2 + half]
    picture = cv2.resize(picture, (round(HIGH * picture.shape[1] / picture.shape[0]), HIGH), interpolation=cv2.INTER_AREA)
    cv2.imwrite(sys.argv[1], picture, [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
