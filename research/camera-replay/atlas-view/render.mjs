// Local Spark renderer. The browser can only fetch the selected SPZ and pinned JS.
import { createServer } from "node:http";
import { readFile, writeFile, mkdir, rename, rm } from "node:fs/promises";
import { gzipSync } from "node:zlib";
import { createInterface } from "node:readline";
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";
const here = dirname(fileURLToPath(import.meta.url));
const [rootArg, arm] = process.argv.slice(2);
if (!rootArg || !["draft", "refined", "fixture", "live"].includes(arm))
  throw Error(
    "render.mjs PRIVATE_TRIAL_DIR draft|refined|fixture or render.mjs ROOM.spz live",
  );
const root = resolve(rootArg),
  target = join(root, arm);
const splat = arm === "live" ? root : join(root, arm + ".spz");
async function sha256(path) {
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest("hex");
}
// A single SPZ v2 splat at (0.2, 0.1, -1) exercises the actual binary loader.
function markerSpz() {
  const header = Buffer.alloc(16);
  header.writeUInt32LE(0x5053474e);
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(1, 8);
  header[13] = 12;
  const xyz = Buffer.alloc(9);
  [0.2, 0.1, -1].forEach((v, i) =>
    xyz.writeIntLE(Math.round(v * 4096), 3 * i, 3),
  );
  return gzipSync(
    Buffer.concat([
      header,
      xyz,
      Buffer.from([255, 255, 0, 0, 106, 106, 106, 128, 128, 128]),
    ]),
  );
}
const files = new Map([
  ["/spark.js", "node_modules/@sparkjsdev/spark/dist/spark.module.js"],
  ["/three.js", "node_modules/three/build/three.module.js"],
  ["/three.core.js", "node_modules/three/build/three.core.js"],
  ["/pass.js", "node_modules/three/examples/jsm/postprocessing/Pass.js"],
  ["/client.js", "scene.js"],
]);
const server = createServer(async (req, res) => {
  const url = req.url;
  if (url === "/") {
    res.setHeader("content-type", "text/html");
    return res.end(
      '<script type="importmap">{"imports":{"three":"/three.js","three/addons/postprocessing/Pass.js":"/pass.js"}}</script><script type="module" src="/client.js"></script>',
    );
  }
  if (url === "/scene.spz" && arm === "fixture") {
    res.setHeader("content-type", "application/octet-stream");
    return res.end(markerSpz());
  }
  if (files.has(url) || (url === "/scene.spz" && arm !== "fixture")) {
    res.setHeader(
      "content-type",
      files.has(url) ? "text/javascript" : "application/octet-stream",
    );
    const stream = createReadStream(
      files.has(url) ? join(here, files.get(url)) : splat,
    );
    stream.on("error", () => {
      res.statusCode = 404;
      res.end();
    });
    stream.pipe(res);
    return;
  }
  res.writeHead(404);
  res.end();
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
let browser;
try {
  browser = await chromium.launch({
    executablePath:
      process.env.CHROME_PATH ||
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    args: ["--enable-unsafe-swiftshader"],
  });
  const page = await browser.newPage();
  page.on("pageerror", (e) => console.error(e.message));
  await page.goto("http://127.0.0.1:" + server.address().port + "/");
  await page.waitForFunction(() => typeof window.start === "function", null, {
    timeout: 15000,
  });
  await page.evaluate(() => window.start());
  if (arm === "live") {
    process.stdout.write("READY\n");
    for await (const line of createInterface({ input: process.stdin })) {
      const url = await page.evaluate(
        (view) => window.drawView(view),
        JSON.parse(line),
      );
      const data = Buffer.from(url.split(",")[1], "base64");
      const header = Buffer.alloc(4);
      header.writeUInt32BE(data.length);
      process.stdout.write(header);
      await new Promise((ok, fail) =>
        process.stdout.write(data, (err) => (err ? fail(err) : ok())),
      );
    }
  } else {
    await renderBatch(page);
  }
} finally {
  await browser?.close();
  server.close();
}

async function renderBatch(page) {
  const jobs =
    arm === "fixture"
      ? {
          marker: {
            matrix: [
              [1, 0, 0, 0],
              [0, 1, 0, 0],
              [0, 0, 1, 0],
              [0, 0, 0, 1],
            ],
            k: [
              [100, 0, 54],
              [0, 94, 43],
              [0, 0, 1],
            ],
            w: 120,
            h: 90,
          },
        }
      : JSON.parse(await readFile(join(root, "jobs.json")));
  if (arm === "fixture") {
    jobs.marker.expected = [74, 33.6];
    jobs.rolled = {
      ...jobs.marker,
      matrix: [
        [0, -1, 0, 0.1],
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
      ],
      expected: [64, 52.4],
    };
  }
  await mkdir(target, { recursive: true });
  const receipt = join(target, "render.json");
  await rm(receipt, { force: true });
  const provenance =
    arm === "fixture"
      ? null
      : {
          jobs: await sha256(join(root, "jobs.json")),
          spz: await sha256(join(root, arm + ".spz")),
        };
  for (const [key, job] of Object.entries(jobs)) {
    const url = await page.evaluate((view) => window.drawView(view), job);
    const path = join(target, key + ".png");
    await writeFile(path + ".part", Buffer.from(url.split(",")[1], "base64"));
    await rename(path + ".part", path);
  }
  if (provenance) {
    await writeFile(receipt + ".part", JSON.stringify(provenance));
    await rename(receipt + ".part", receipt);
  }
  console.log(arm, Object.keys(jobs).length, "RGBA images");
}
