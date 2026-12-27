// Profil AIM 9. Bez zależności DOM. Flagi w kolejności klasyfikatora Lab 06.
const groups = ["question_mark", "interrogative", "task", "command", "promise", "necessary",
                "decision", "choice", "done", "negation", "time", "numeric_time",
                "infinitive", "request", "info", "cancelled"];
const numeric = /(?<![a-ząćęłńóśżź0-9_])(?:(?:[01]?[0-9]|2[0-3]):[0-5][0-9]|(?:0?[1-9]|[12][0-9]|3[01])[./](?:0?[1-9]|1[0-2])(?:[./][0-9]{2,4})?)(?![a-ząćęłńóśżź0-9_])/;
export function profile(dictionary) {
  const keys = new Map();
  for (let i = 1; i < groups.length; i++) {
    for (const word of dictionary[groups[i]] || []) {
      keys.set(word, (keys.get(word) || 0) | (1 << i));
    }
  }
  return function flags(sentence) {
    const s = sentence.normalize("NFC").replace(/[A-ZĄĆĘŁŃÓŚŻŹ]/g, c => c.toLowerCase());
    const words = s.match(/[a-ząćęłńóśżź]+/g) || [];
    let mask = s.includes("?") ? 1 : 0;
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      mask |= (keys.get(w) || 0) & (i === 0 ? 65535 : ~2);
      if (w.length >= 4 && w.endsWith("ć")) mask |= 4096;
    }
    if (numeric.test(s)) mask |= 2048;
    return Array.from({length: 16}, (_, i) => (mask >> i) & 1);
  };
}
