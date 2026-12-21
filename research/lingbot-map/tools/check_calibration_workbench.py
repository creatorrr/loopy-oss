"""Browser regression for floor picking, stable controls, undo/redo and reload.

Uses public office images and synthetic calibration selections only.
"""
import json
from pathlib import Path
import time

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "workbench-test-output-v3"


def idle(page):
    page.wait_for_function("state !== null && pending === 0 && photo !== null")
    assert not page.evaluate("errorText"), page.evaluate("errorText")


def preview(page, role, u, v):
    page.get_by_role("button", name=("Replace " if page.evaluate("r=>!!pickFor(r)",role) else "Set ")+role, exact=True).click()
    idle(page)
    screen = page.evaluate("([u,v])=>{const g=geometry(),r=canvas.getBoundingClientRect();return [r.left+g.x+u*g.s,r.top+g.y+v*g.s]}",[u,v])
    page.mouse.click(*screen)
    idle(page)
    assert page.evaluate("candidate !== null")


def choose(page,role,u,v):
    preview(page,role,u,v)
    page.get_by_role("button",name="Use "+role,exact=True).click()
    idle(page)


with sync_playwright() as p:
    browser=p.chromium.launch(channel="chrome",headless=True)
    context=browser.new_context(viewport={"width":1600,"height":1000})
    page=context.new_page()
    errors=[]
    scene_bytes=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.on("websocket", lambda ws: ws.on("framereceived", lambda data: scene_bytes.append(len(data))) if ':8781' in ws.url else None)
    page.goto("http://localhost:8769")
    idle(page)
    page.get_by_label("Measured length (cm)",exact=True).fill("150")
    page.get_by_label("Measured length (cm)",exact=True).press("Tab")
    idle(page)
    choose(page,"A",100,100);choose(page,"B",350,100)
    before_scale=page.evaluate("structuredClone(state.inputs.scale_points)")
    page.get_by_role("button",name="Continue to floor →",exact=True).click()
    idle(page)
    toolbar=page.locator(".instruction").bounding_box()
    use_box=page.locator("#use-point").bounding_box()
    preview(page,"F1",120,240)
    assert not page.evaluate("pickFor('F1')")
    page.get_by_role("button",name="Cancel",exact=True).click()
    idle(page)
    assert not page.evaluate("pickFor('F1')")
    choose(page,"F1",120,240);choose(page,"F2",270,190);choose(page,"F3",360,260)
    original=page.evaluate("structuredClone(state.inputs.floor_points)")
    assert page.evaluate("state.solution !== null")
    choose(page,"F2",260,210)
    replacement=page.evaluate("structuredClone(state.inputs.floor_points)")
    assert original[0]==replacement[0] and original[2]==replacement[2]
    assert original[1]!=replacement[1]
    page.get_by_role("button",name="↶ Undo",exact=True).click();idle(page)
    assert page.evaluate("state.inputs.floor_points")==original
    page.reload();idle(page)
    assert page.get_by_role("button",name="↷ Redo",exact=True).is_enabled()
    page.get_by_role("button",name="↷ Redo",exact=True).click();idle(page)
    assert page.evaluate("state.inputs.floor_points")==replacement
    assert page.evaluate("state.inputs.scale_points")==before_scale
    # Zoom/pan cannot place points. Cancel leaves the prior point untouched.
    page.get_by_role("button",name="Replace F3",exact=True).click();idle(page)
    page.get_by_role("button",name="+",exact=True).click()
    box=page.locator("#photo").bounding_box()
    x,y=box['x']+box['width']/2,box['y']+box['height']/2
    page.mouse.move(x,y);page.mouse.down();page.mouse.move(x+70,y+40,steps=8);page.mouse.up()
    idle(page)
    assert page.evaluate("candidate === null")
    page.keyboard.press("Escape");idle(page)
    assert page.evaluate("state.inputs.floor_points")==replacement
    page.get_by_role("button",name="Fit photo",exact=True).click()
    page.get_by_role("button",name="Save progress",exact=True).click();idle(page)
    assert page.evaluate("state.inputs.floor_points")==replacement
    new_toolbar=page.locator(".instruction").bounding_box()
    new_use=page.locator("#use-point").bounding_box()
    assert abs(toolbar['y']-new_toolbar['y'])<1 and abs(toolbar['height']-new_toolbar['height'])<1
    assert abs(use_box['y']-new_use['y'])<1
    # Complete export is separate from partial progress.
    page.get_by_role("button",name="Review alignment →",exact=True).click();idle(page)
    page.get_by_role("button",name="Export calibrated map",exact=True).click();idle(page)
    assert page.evaluate("state.export !== null")
    assert (OUT/page.evaluate("state.export.directory")/"room.npz").exists()
    # The preview's generic settings panel must not cover the scene.
    scene=page.frame_locator('#map')
    page.wait_for_timeout(1000)
    assert sum(scene_bytes)>100000, "3D preview did not receive the scene geometry"
    assert scene.locator('.mantine-Paper-root:visible').count()==0
    page.screenshot(path=str(OUT/'workbench-desktop.png'))
    # Typical laptop viewport: fixed controls and photo remain accessible.
    page.set_viewport_size({'width':1280,'height':800})
    page.locator('[data-step="floor"]').click();idle(page)
    assert page.locator('#photo').bounding_box()['height']>=150
    assert page.locator('#use-point').is_visible()
    page.screenshot(path=str(OUT/'workbench-laptop.png'))
    assert not errors, errors
    report={'status':'passed','source':'public office images, synthetic calibration inputs','browser_errors':errors,
            'checks':['photo preview then confirm','cancel preserves saved point','independent floor replacement','undo','redo after reload',
                      'A/B preserved while editing floor','zoom/pan does not select','Escape cancels','fixed status and confirmation positions',
                      'save progress','versioned export','unobstructed 3D preview','1280x800 laptop layout']}
    (ROOT/'workbench-browser-check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    browser.close()
