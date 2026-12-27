import fs from "node:fs";
import readline from "node:readline";
import {profile} from "./profile.mjs";
const flags = profile(JSON.parse(fs.readFileSync(new URL("./model/features.json", import.meta.url))));
const lines = readline.createInterface({input: fs.createReadStream(process.argv[2]), crlfDelay: Infinity});
const out = Buffer.alloc(65536);
let size = 0;
for await (const row of lines) {
  const bits = flags(row).reduce((x, bit, i) => x | (bit << i), 0);
  out.writeUInt16LE(bits, size);
  size += 2;
  if (size === out.length) {
    fs.writeSync(1, out);
    size = 0;
  }
}
if (size) fs.writeSync(1, out, 0, size);
