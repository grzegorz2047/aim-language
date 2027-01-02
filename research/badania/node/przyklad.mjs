import { readFile } from "node:fs/promises";
import { load, runRecord, runText } from "./aim.mjs";
const here = name => new URL(name, import.meta.url), fields = JSON.parse(await readFile(here("pola.json"), "utf8"));
const mycie = await load(here("mycie.onnx")), odjazd = await load(here("odjazd.onnx")), count = await load(here("count.onnx"));
console.log(await runRecord(mycie, fields.mycie, { temperatura: -74, poryw: 180 }));
console.log(await runRecord(mycie, fields.mycie, { temperatura: 151, poryw: 450 }));
console.log("Do odjazdu:", await runRecord(odjazd, fields.odjazd, { now: 1434, departure: 1448, arrival: 1476, question: 1 }), "min");
console.log("BANANA:", await runText(count, "BANANA"));
