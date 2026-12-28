// Otwórz gotowy plik bez serwera. Przykład ma działać także bez internetu.
const {chromium, firefox} = require('../../site/node_modules/playwright');
const {pathToFileURL} = require('node:url');
const fs = require('node:fs');
const assert = require('node:assert/strict');

async function check(browser, options = {}) {
    const b = await browser.launch(options);
    try {
        const p = await b.newPage({viewport: {width: 1180, height: 980}});
        const errors = [], requests = [];
        p.setDefaultTimeout(5000);
        p.on('pageerror', e => errors.push(e.message));
        p.on('request', r => {if (!r.url().startsWith('file:')) requests.push(r.url())});
        await p.context().setOffline(true);
        await p.goto(pathToFileURL(process.argv[2] || 'dist/kurs20.html').href);
        const get = id => p.locator('#' + id).textContent();
        const click = id => p.locator('#' + id).click();
        const group = scope => p.locator('[data-scope="' + scope + '"]').click();
        const plan = n => p.locator('#plans button').nth(n).click();
        const goal = n => p.locator('#goals button').nth(n).click();
        const ask = async text => {
            await p.fill('#question', text);
            assert.ok(await p.isHidden('#reply'), 'Brak starego wyniku po edycji');
            await p.press('#question', 'Enter');
        };
        const value = async expected => assert.equal(await get('result'), expected);

        await value('Która grupa?');
        assert.equal(await p.locator('#quick button').count(),2);
        await p.locator('#quick button').nth(1).click();
        await value('Sala 7');
        assert.match(await get('sources'), /Sprawdzono 1 stycznia 2025/);
        assert.equal(await p.locator('.card').count(), 2);
        assert.equal(await p.locator('.old .claim').textContent(), 'PB');
        await p.locator('.card summary').first().click();
        const quote = JSON.parse(await p.locator('.card pre').first().innerText());
        assert.equal(quote.value, 'Sala 7');
        assert.equal(quote.scope, 'B');
        assert.match(quote.replaces, /^PB@[0-9a-f]{64}$/);
        await plan(0);
        await value('Sala 12');
        assert.equal(await p.locator('.card').count(), 1);
        await plan(1);
        await group(1);
        await value('Sala 12');

        for (const scope of [1,2]) {
            await group(scope);
            await ask('Kiedy są zajęcia?');
            await value('11 stycznia 2027');
            await ask('Ile kosztuje kurs?');
            await value('49,50 zł');
            await ask('Gdzie jest pracownia?');
            await value(scope===1 ? 'Sala 12' : 'Sala 7');
        }
        for (const q of ['Nie pytam o miejsce.', 'Ile osób jest w grupie?',
                         'Kiedy zapisy na luty?', 'Gdzie jest sekretariat?']) {
            await ask(q);
            await value('Brak potwierdzenia');
            assert.ok(await p.isHidden('#goals') && await p.isHidden('#consent'));
            assert.equal(await p.locator('.card').count(), 0);
        }

        for (const scope of [0,2]) {
            await group(scope);
            for (const q of ['Nie pytam o miejsce', 'Ile osób jest w grupie!',
                             'Kiedy zapisy na luty', 'GDZIE jest, sekretariat...']) {
                await ask(q);
                await value('Brak potwierdzenia');
                assert.ok(await p.isHidden('#quick') && await p.isHidden('#goals'));
                assert.ok(await p.isHidden('#consent'));
            }
        }
        for (const q of ['Gdzie jest pracownia dla grupy A?', 'Gdzie jest pracownia jutro?',
                         'Gdzie pracownia w poniedziałek?', 'Gdzie pracownia pojutrze?',
                         'Gdzie zajęcia za tydzień?', 'Gdzie zajęcia dla A?', 'Gdzie spotyka się B?',
                         'Gdzie zajęcia dla a?', 'Next Monday?', 'Sala w srode?', 'W piatek?', 'Gdzie zajęcia za dwa dni?', 'Gdzie następne spotkanie?',
                         'Gdzie zajęcia 11.01?', 'Ile to kosztuje w maju?', 'Nie pytam o salę.']) {
            await ask(q);
            await value('Oddziel pytanie od warunków');
            assert.ok(await p.isHidden('#goals') && await p.isHidden('#consent'));
            assert.equal(await p.locator('.card').count(), 0);
            assert.equal(await get('count'), '0');
        }

        // Przypisanie jest dobrowolne i nie utrwala numeru sali.
        await p.click('.try');
        const text = await p.inputValue('#question');
        await value('O co pytasz?');
        for (const [i, expected] of ['Sala 7','11 stycznia 2027','49,50 zł'].entries()) {
            await goal(i);
            await value(expected);
            assert.equal(await get('count'), '0');
            await ask(text);
            await value('O co pytasz?');
        }
        await goal(0);
        await click('decline');
        await value('Sala 7');
        assert.ok(await p.isHidden('#consent'));
        assert.equal(await get('count'),'0');
        await ask(text);
        await goal(0);
        await click('remember');
        assert.equal(await get('count'), '1');
        await ask('   ' + text.toUpperCase().replaceAll(' ', '  '));
        await value('Sala 7');
        await plan(0);
        await value('Sala 12');
        await group(1);
        await value('O co pytasz?');
        await group(2);
        await plan(1);
        await value('Sala 7');
        await click('undo');
        await value('O co pytasz?');
        assert.equal(await get('count'), '0');
        await ask('<img src=x onerror=alert()>');
        await goal(2);
        await click('remember');
        assert.equal(await p.locator('img').count(), 0);
        assert.equal(await get('count'), '1');
        await ask('Ile za zajęcia?');
        await goal(2);
        await click('remember');
        assert.equal(await get('count'), '2');
        await p.locator('.saved .remove').last().click();
        await value('O co pytasz?');
        assert.equal(await get('count'), '1');
        await ask('Ile za zajęcia?');
        await value('49,50 zł');
        await p.reload();
        assert.equal(await get('count'), '0');
        await value('Która grupa?');

        await group(2);
        await p.locator('.card summary').first().click();
        for (const width of [1280,960,821,768,390,320]) {
            await p.setViewportSize({width,height:820});
            assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth <= window.innerWidth),
                      'Sprawdź szerokość ' + width);
        }
        await ask('Ż'.repeat(180));
        await goal(0);
        await click('remember');
        assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth <= window.innerWidth));
        await click('reset');
        assert.equal(await get('count'), '0');

        // Niezależne przeliczenie wyboru, w tym brak potwierdzeń i odwrócone id.
        const n = await p.evaluate(() => {
            let count = 0;
            for (const slots of [[1,2,3,4,5,6],[6,5,4,3,2,1],[1,0,3,0,5,0]]) {
                for (let group=0;group<=2;group++) for (let goal=0;goal<=4;goal++) {
                    const actual = run([group,goal,...slots]);
                    const id = group && goal && goal < 4 ? slots[(group-1)*3+goal-1] : 0;
                    const expected = !group ? [2,1] : !goal ? [2,2] : id ? [1,id] : [0,0];
                    if (actual.join() !== expected.join()) throw Error('Błąd decyzji WebAssembly');
                    count++;
                }
            }
            return count;
        });
        assert.equal(n,45);
        assert.deepEqual(errors,[]);
        assert.deepEqual(requests,[]);
        console.log(browser.name() + ' · 45 decyzji Wasm, cytaty, zmiana grupy, zgoda, cofnięcie i tryb offline OK');
    } finally {
        await b.close();
    }
}

(async()=>{
    await check(chromium, fs.existsSync(chromium.executablePath()) ? {} :
        {executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
    if (fs.existsSync(firefox.executablePath())) await check(firefox);
})().catch(err=>{console.error(err); process.exitCode=1});
