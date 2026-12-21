"""Exercise the local comparison UI without touching surface annotations."""
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'checks/surface-cloud-20261101'
OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
errors=[]
with sync_playwright() as p:
    browser=p.chromium.launch(channel='chrome',headless=True)
    page=browser.new_page(viewport={'width':1400,'height':940},device_scale_factor=1)
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:8772/',wait_until='domcontentloaded')
    page.get_by_role('heading',name='Room surface comparison',exact=True).wait_for(timeout=30000)
    page.wait_for_timeout(2500)
    def shot(name):
        page.wait_for_timeout(1200)
        data=page.screenshot(path=str(OUT/name))
        pixels=np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))[:,:1050]
        assert (pixels.min(axis=2)<220).mean()>.025,'Blank scene'
    def select(name):
        page.locator('input.mantine-Select-input:visible').first.click()
        page.get_by_role('option',name=name,exact=True).click()
    select('Original scan');shot('final-original.png')
    select('Corrected points');shot('final-corrected.png')
    select('Corrected + filled surfaces');shot('final-filled.png')
    boxes=page.locator('input[type=checkbox]:visible')
    boxes.nth(3).check();shot('final-highlight.png');boxes.nth(3).uncheck()
    boxes.nth(0).uncheck();shot('floor-disabled.png');boxes.nth(0).check()
    boxes.nth(4).uncheck();shot('neutral-fills.png');boxes.nth(4).check()
    numbers=page.locator('input.mantine-NumberInput-input:visible')
    numbers.nth(0).fill('0');numbers.nth(0).press('Enter')
    page.wait_for_function("document.body.innerText.includes('Surface pull: 0%')")
    numbers.nth(0).fill('0.9');numbers.nth(0).press('Enter')
    page.wait_for_function("document.body.innerText.includes('Surface pull: 90%')")
    numbers.nth(1).fill('20');numbers.nth(1).press('Enter');page.wait_for_timeout(1800)
    numbers.nth(1).fill('25');numbers.nth(1).press('Enter')
    page.wait_for_function("document.body.innerText.includes('588,100 eligible')")
    page.get_by_text('Inspect from a recorded camera',exact=True).click()
    page.get_by_role('button',name='Use this camera viewpoint',exact=True).click();shot('source-camera-filled.png')
    select('Original scan');shot('source-camera-original.png')
    select('Corrected + filled surfaces')
    page.get_by_role('button',name='Room overview',exact=True).click()
    page.get_by_text('Inspect from a recorded camera',exact=True).click()
    page.get_by_role('button',name='Save corrected copy',exact=True).click()
    page.wait_for_function("document.body.innerText.includes('Saved: export-')",timeout=30000)
    shot('final-ready.png')
    report={'passed':not errors,'errors':errors,'checks':['visible on first load','same-camera original/corrected/filled','highlight','per-surface toggle','neutral and sampled fills','zero and default strength','distance gating and restore','source camera','export button'], 'body':page.locator('body').inner_text()}
    (OUT/'browser-final.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
    browser.close()
