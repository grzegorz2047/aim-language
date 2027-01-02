# Program AIM w Node.js, bez Pythona (próba)

Trzy modele zbudowane przez `aim build` uruchamia zwykły JavaScript.

```sh
npm install onnxruntime-web
node przyklad.mjs
```

Powinno się pojawić:

```text
-7,4 °C · Nie myj, woda może zamarznąć.
15,1 °C · Poczekaj, silny wiatr naniesie kurz.
Do odjazdu: 14 min
BANANA: 3
```

- `aim.mjs` pakuje nazwane pola według `aim.layout` i odczytuje `output`, `length` oraz `status`. Obsługuje pojedyncze liczby, bez tablic i zagnieżdżeń.
- `runRecord` zwraca tekst i zgłasza błąd przy pustym wyniku. `runBytes` oddaje surowe bajty i status, np. dla programu zwracającego kody.
- `pola.json` to kopia `aim.layout` z modeli. Nie jest związana ze skrótem modelu, więc po zmianie programu trzeba ją odnowić.
- **Sprawdzone:** Node 24.18, onnxruntime-web 1.31.1, Windows. 9121 rekordów `mycie` i 24 000 rekordów `odjazd` dało te same bajty, długości i statusy co ONNX Runtime w Pythonie.
- **Granica:** to ten sam silnik ONNX Runtime skompilowany do WebAssembly. Nie dowodzi zgodności z innymi silnikami ONNX. Instalacji przez npm od zera nie sprawdzałem, użyłem biblioteki z `site/node_modules`.
