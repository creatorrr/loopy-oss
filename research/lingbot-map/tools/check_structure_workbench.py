"""Isolated UI checks with synthetic selections on saved images; no geometry verdict."""
import json
import os
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
from structure_geometry import fit_patch

os.umask(0o077)
ROOT = Path(__file__).resolve().parent
OUT = ROOT/"checks/structure-workbench-20261101"


def idle(page):
    page.wait_for_function("state !== null && pending === 0 && photo !== null")
    assert not page.evaluate("errorText"), page.evaluate("errorText")


def preview(page, role, u, v):
    prefix = "Replace " if page.evaluate("r=>!!pickFor(r)", role) else "Set "
    page.get_by_role("button", name=prefix+role, exact=True).click()
    idle(page)
    xy = page.evaluate("([u,v])=>{const g=geometry(),r=canvas.getBoundingClientRect();return [r.left+g.x+u*g.s,r.top+g.y+v*g.s]}", [u,v])
    page.mouse.click(*xy)
    idle(page)
    assert page.evaluate("candidate !== null")


def choose(page, role, u, v):
    preview(page, role, u, v)
    page.get_by_role("button", name="Use "+role, exact=True).click()
    idle(page)


floor = fit_patch([[0,0,2],[3,0,2],[3,4,2],[0,4,2]], [0,0,1])
assert np.allclose(floor["normal_raw"], [0,0,1])
assert np.isclose(floor["area_raw_squared"],12)
assert np.allclose(np.array(floor["vertices_raw"])[:,2],2)
wall = fit_patch([[0,0,0],[0,4,0],[.1,4,3],[.1,0,3]],[0,0,1],vertical=True)
other = fit_patch([[0,0,0],[4,.1,0],[4,.1,3],[0,0,3]],[0,0,1],vertical=True,perpendicular_to=wall["normal_raw"])
assert abs(np.dot(wall["normal_raw"],[0,0,1])) < 1e-10
assert abs(np.dot(wall["normal_raw"], other["normal_raw"])) < 1e-10
for points in [[[0,0,0],[1,1,1],[2,2,2]], [[0,0,0],[0,0,0],[0,0,0]]]:
    try: fit_patch(points,[0,0,1])
    except ValueError: pass
    else: raise AssertionError("Degenerate surface accepted")

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome",headless=True)
    page = browser.new_page(viewport={"width":1440,"height":960})
    page.set_default_timeout(20000)
    errors, scene_bytes = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("websocket",lambda ws: ws.on("framereceived",lambda data:scene_bytes.append(len(data))) if ':8782' in ws.url else None)
    page.goto("http://localhost:8772")
    idle(page)
    assert page.evaluate("state.inputs.distance_cm === 0 && state.scale === null")
    before = page.evaluate("structuredClone(state.source)")
    preview(page,"F1",100,240)
    page.get_by_role("button",name="Cancel",exact=True).click();idle(page)
    assert not page.evaluate("pickFor('F1')")
    for i, xy in enumerate([(100,240),(230,200),(400,260),(400,210)],1):
        choose(page,f"F{i}",*xy)
    assert page.evaluate("state.surfaces.floor.fit !== null && state.scale === null")
    original = page.evaluate("structuredClone(state.inputs.floor_points)")
    choose(page,"F2",245,205)
    replacement = page.evaluate("structuredClone(state.inputs.floor_points)")
    assert original[0]==replacement[0] and original[2:]==replacement[2:]
    page.get_by_role("button",name="↶ Undo",exact=True).click();idle(page)
    assert page.evaluate("state.inputs.floor_points")==original
    page.reload();idle(page)
    page.get_by_role("button",name="↷ Redo",exact=True).click();idle(page)
    assert page.evaluate("state.inputs.floor_points")==replacement
    for step,prefix in [("wall1","L"),("wall2","R")]:
        page.locator(f'[data-step="{step}"]').click();idle(page)
        for i,xy in enumerate([(100,80),(300,80),(300,160),(100,160)],1):
            choose(page,prefix+str(i),*xy)
        assert page.evaluate("name=>state.surfaces[name].fit !== null",step)
    page.locator('[data-step="review"]').click();idle(page)
    page.locator('#square').check();idle(page)
    assert page.evaluate("state.surfaces.wall2.fit.constraint")=="upright_and_perpendicular_to_wall_1"
    page.get_by_role("button",name="Export fitted surfaces",exact=True).click();idle(page)
    folder = OUT/"test-state"/page.evaluate("state.export.directory")
    export = json.loads((folder/"surfaces.json").read_text())
    assert export["units"]=="reconstruction_units" and len(export["surfaces"])==3
    assert export["source"]==before
    page.locator('[data-step="scale"]').click();idle(page)
    page.get_by_label("Measured length (cm)",exact=True).fill("200")
    page.get_by_label("Measured length (cm)",exact=True).press("Tab");idle(page)
    choose(page,"A",100,100);choose(page,"B",350,100)
    assert page.evaluate("state.scale > 0 && state.solution !== null")
    page.locator('[data-step="review"]').click();idle(page)
    page.get_by_role("button",name="Export fitted surfaces",exact=True).click();idle(page)
    folder = OUT/"test-state"/page.evaluate("state.export.directory")
    export = json.loads((folder/"surfaces.json").read_text())
    assert export["units"]=="metres" and export["frame"]=="floor_aligned"
    assert np.allclose(export["surfaces"]["floor"]["normal"],[0,0,1])
    revision=page.evaluate("state.revision")
    page.locator('#raw-layer').uncheck();idle(page)
    assert page.evaluate("state.layers.raw === false && state.revision") == revision
    page.locator('#raw-layer').check();idle(page)
    page.locator('#fitted-layer').uncheck();idle(page)
    page.locator('#fitted-layer').check();idle(page)
    assert page.evaluate("state.source")==before
    assert sum(scene_bytes)>100000, "3D geometry did not arrive"
    scene=page.frame_locator('#map')
    assert scene.locator('.mantine-Paper-root:visible').count()==0
    page.screenshot(path=str(OUT/'review-desktop.png'))
    page.set_viewport_size({'width':1280,'height':800})
    page.locator('[data-step="floor"]').click();idle(page)
    assert page.locator('#photo').bounding_box()['height']>=150
    assert page.locator('#use-point').is_visible()
    page.screenshot(path=str(OUT/'floor-laptop.png'))
    assert not errors, errors
    report={'status':'passed','source':'synthetic selections on private saved images; no shape-accuracy claim',
            'checks':['plane area and normals','collinearity rejection','upright and perpendicular constraints',
                      'preview and cancel','fit without metric scale','independent replacement','undo/redo after reload',
                      'three surface overlays','relative and metric exports','coordinate transform','layer visibility',
                      'source provenance preserved','3D websocket','1280x800 layout'], 'browser_errors':errors}
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    browser.close()
