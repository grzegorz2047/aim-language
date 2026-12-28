"""Classic script embedded in the assistant page, including in zipapp installations."""
import json

from aim_dialog21 import _VOCAB


JS = r"""
function dialogTurn(plan, lexicon, state, text, today) {
    const vocab = __DIALOG_VOCAB__;
    // Include Python's extra whitespace characters when splitting commands and phrases.
    const spaces = s => s.replace(/[\x1c-\x1f\x85]/gu, " ");
    const words = s => spaces(s).normalize("NFKC").toLowerCase().replace(/[?!,:;()„”"…]+|\.(?![0-9])/gu, " ")
        .split(/\s+/u).filter(Boolean);
    const own = (o,k) => Object.prototype.hasOwnProperty.call(o,k);
    const iso = /^\d{4}-\d{2}-\d{2}$/;
    function valid(day) {
        if (typeof day !== "string" || !iso.test(day) || day.startsWith("0000")) return false;
        const time = Date.parse(day + "T00:00:00Z");
        return Number.isFinite(time) && new Date(time).toISOString().slice(0,10) === day;
    }
    const goals = plan.goals, schema = plan.fields;
    const inputs = [...new Set(Object.values(goals).flatMap(spec => spec.needs))].sort();
    const previous = state.fields || {};
    const fields = Object.fromEntries(inputs.filter(k => schema[k].includes(previous[k])).map(k => [k,previous[k]]));
    const explicit = new Set(), volatile = lexicon.volatile || [];
    let dayExplicit = state.day_explicit ?? own(state,"day");
    let active = dayExplicit ? state.day : today, pending = [...(state.pending_days || [])], goal = state.goal ?? null;
    if (!valid(today) || !valid(active)) throw new Error("Wymagana data RRRR-MM-DD.");

    function answer(decision, reason, missing_field=null, options=[], candidate=null) {
        const state = {goal,fields,day:active,day_explicit:dayExplicit};
        if (pending.length) state.pending_days = pending;
        const inherited = Object.keys(fields).filter(k => !explicit.has(k)).sort();
        return {state,decision,reason,missing_field,options:[...options],inherited,candidate};
    }
    function stop(reason) {
        active = today;
        dayExplicit = false;
        goal = null;
        for (const k of Object.keys(fields)) delete fields[k];
        pending = [];
        return answer(reason === "RESET" ? "RESET" : "ASK", reason);
    }
    function ready() {
        if (pending.length) return answer("CLARIFY","AMBIGUOUS_DAY","day",pending);
        if (goal === null || !own(goals,goal))
            return answer("CLARIFY","MISSING_GOAL","goal",Object.keys(goals));
        for (const key of goals[goal].needs)
            if (!own(fields,key)) return answer("CLARIFY","MISSING_FIELD",key,schema[key]);
        return answer("READY","READY");
    }
    if (typeof text !== "string" || [...text].length > 1024) return stop("INVALID_INPUT");
    text = spaces(text).trim();
    if (text.startsWith("/")) {
        const command = text.split(/\s+/u), [op,key,value] = command;
        if (text === "/nowy") return stop("RESET");
        if (command.length === 2 && op === "/cel" && own(goals,key)) goal = key;
        else if (command.length === 2 && op === "/dzien") {
            if (!valid(key)) return answer("ASK","INVALID_DAY","day");
            active = key;
            dayExplicit = true;
            pending = [];
        } else if (command.length === 2 && op === "/usun" && inputs.includes(key)) {
            delete fields[key];
        } else if (command.length === 3 && op === "/pole" && inputs.includes(key) && schema[key].includes(value)) {
            if (volatile.includes(key) && own(fields,key) && fields[key] !== value) return stop("PERSON_CHANGE");
            Object.defineProperty(fields,key,{value,enumerable:true,configurable:true,writable:true});
            explicit.add(key);
        } else return answer("ASK","INVALID_COMMAND");
        return ready();
    }
    if (/(?![0-9])\p{Nd}/u.test(text)) return stop("INVALID_INPUT");
    if (/(?:^|[^0-9])[0-9]{1,2}(?:\s+\.\s*|\.\s+)[0-9]/u.test(text)) return stop("INVALID_DAY");
    let tokens = words(text);
    if (!tokens.length || tokens.length > 96) return stop("INVALID_INPUT");
    if (tokens.some(w => w !== "bez" && vocab.negative.includes(w))) return stop("NEGATION");
    if (tokens.some(w => vocab.person.includes(w)) || tokens.join(" ").includes("dla innej osoby"))
        return stop("PERSON_CHANGE");
    const matchesAt = (xs,pattern,i) => pattern.every((word,j) => xs[i+j] === word);
    for (const guard of lexicon.guards || []) {
        const pattern = words(guard);
        if (pattern.length && tokens.some((_,i) => matchesAt(tokens,pattern,i))) return stop("GUARD");
    }

    // Keep every matching value, so a newly added alias cannot silently win a collision.
    const phrases = new Map(), sizes = new Set();
    function add(phrase,key,value,tentative=false) {
        const parts = words(phrase), name = parts.join(" ");
        if (!parts.length) return;
        sizes.add(parts.length);
        if (!phrases.has(name)) phrases.set(name,new Map());
        const matches = phrases.get(name), id = JSON.stringify([key,value]);
        if (!matches.has(id) || !tentative) matches.set(id,{key,value,tentative});
    }
    for (const [id,spec] of Object.entries(goals)) {
        add(spec.label,"goal",id);
        for (const phrase of lexicon.goals?.[id] || []) add(phrase,"goal",id);
    }
    for (const phrase of lexicon.unknown_goals || []) add(phrase,"goal",null);
    for (const key of inputs) for (const value of schema[key]) {
        add(value,key,value);
        for (const type of ["forms","candidates"])
            for (const phrase of lexicon[type]?.[key]?.[value] || [])
                add(phrase,key,value,type === "candidates");
    }
    const unmatched = tokens.includes("bez") ? "NEGATION" : "UNKNOWN";
    function dates(rest) {
        function fullDay(count, value) {
            if (vocab.year_suffix.includes(rest[count])) {
                count++;
                if (vocab.year_suffix.includes(rest[count])) return [count,[]];
            }
            return [count,[value]];
        }
        const [first,second,third] = rest;
        if (own(vocab.relative,first)) {
            const delta = vocab.relative[first];
            const bases = delta && active !== today ? [today,active] : [today];
            return [1,bases.map(base => {
                const d = new Date(base + "T00:00:00Z");
                d.setUTCDate(d.getUTCDate() + delta);
                return d.toISOString().slice(0,10);
            })];
        }
        if (iso.test(first)) return fullDay(1,first);
        const numeric = /^(\d{1,2})\.(\d{1,2})\.(\d{4})$/.exec(first);
        if (numeric)
            return fullDay(1,numeric[3] + "-" + numeric[2].padStart(2,"0") + "-" + numeric[1].padStart(2,"0"));
        if (/^\d{1,2}$/.test(first) && vocab.months.includes(second)) {
            const month = String(vocab.months.indexOf(second)+1).padStart(2,"0");
            const suffix = "-" + month + "-" + first.padStart(2,"0");
            if (/^\d{4}$/.test(third)) return fullDay(3,third + suffix);
            if (vocab.year_suffix.includes(third) || (/^\d+$/.test(third) && !vocab.months.includes(rest[3])) ||
                    (suffix === "-02-29" && today.slice(5) !== "02-29"))
                return [2,null];
            const parsed = today.slice(0,4) + suffix;
            if (parsed < today) {
                const next = String(Number(today.slice(0,4))+1).padStart(4,"0") + parsed.slice(4);
                return [2,[parsed,next]];
            }
            return [2,[parsed]];
        }
        return [0,[]];
    }
    const prefixes = [[[],null],...Object.entries(vocab.prefixes).map(([p,k]) => [p.split(" "),k]),
                      ...inputs.map(k => [[k.toLowerCase()],k])];
    const lengths = [...sizes].sort((a,b) => b-a);
    const changes = new Map(), suggestions = new Map(), conflicts = new Set(), days = new Set();
    if (tokens.length > 1 && tokens[0] === "a") tokens = tokens.slice(1);
    scan: while (tokens.length) {
        if ((changes.size || days.size) && vocab.joins.includes(tokens[0])) {
            tokens = tokens.slice(1);
            if (!tokens.length) return stop(unmatched);
        }
        for (const [prefix,required] of prefixes) {
            if (tokens.length <= prefix.length || !matchesAt(tokens,prefix,0) || prefix.includes("bez")) continue;
            const rest = tokens.slice(prefix.length);
            const dateAllowed = ["","w dniu","na"].includes(prefix.join(" "));
            const [used,alternatives] = dateAllowed ? dates(rest) : [0,[]];
            if (used) {
                if (!alternatives) return stop("YEAR_REQUIRED");
                if (!alternatives.length || !alternatives.every(valid)) return stop("INVALID_DAY");
                for (const d of alternatives) days.add(d);
                tokens = rest.slice(used);
                continue scan;
            }
            const n = lengths.find(size => size <= rest.length && phrases.has(rest.slice(0,size).join(" ")));
            if (!n) continue;
            const form = rest.slice(0,n).join(" "), matches = phrases.get(form);
            if (required && [...matches.values()].some(m => m.key !== required)) continue;
            if (rest.slice(0,n).includes("bez") && (rest[n-1] === "bez" ||
                    [...matches.values()].some(m => m.key === "goal" || m.tentative)))
                return stop("NEGATION");
            for (const {key,value,tentative} of matches.values()) {
                if (!changes.has(key)) changes.set(key,new Set());
                changes.get(key).add(value);
                if (tentative) suggestions.set(key,{field:key,value,form});
                if (matches.size > 1) conflicts.add(key);
            }
            tokens = rest.slice(n);
            continue scan;
        }
        return stop(unmatched);
    }
    for (const key of volatile) {
        const values = changes.get(key);
        if (values && own(fields,key) && (values.size !== 1 || !values.has(fields[key])))
            return stop("PERSON_CHANGE");
    }
    if (days.size === 1) {
        active = [...days][0];
        dayExplicit = true;
        pending = [];
    } else if (days.size > 1) pending = [...days];
    for (const [key,values] of changes) {
        if (values.size > 1) conflicts.add(key);
        const [value] = values;
        if (key === "goal") goal = conflicts.has(key) ? null : value;
        else if (conflicts.has(key) || suggestions.has(key)) delete fields[key];
        else {
            Object.defineProperty(fields,key,{value,enumerable:true,configurable:true,writable:true});
            explicit.add(key);
        }
    }
    if (conflicts.has("goal")) return answer("CLARIFY","MULTIPLE_GOALS","goal",Object.keys(goals));
    if (conflicts.size) {
        const key = [...conflicts].sort()[0];
        return answer("CLARIFY","AMBIGUOUS_FIELD",key,schema[key]);
    }
    if (suggestions.size) {
        const key = [...suggestions.keys()].sort()[0];
        return answer("CLARIFY","CONFIRM_FORM",key,schema[key],suggestions.get(key));
    }
    return ready();
}
""".replace("__DIALOG_VOCAB__", json.dumps(_VOCAB, ensure_ascii=False))
