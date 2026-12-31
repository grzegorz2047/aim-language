# Generowanie tekstu w AIM 7.0

Zacznij od [potwierdzenia dla drukarni](../examples/generation/notice.aim).
Przekaż sześć cyfr identyfikatora, potwierdzony czas pracy i jednobajtowe ziarno.
Model wybierze sformułowania, a reguła wstawi dokładne wartości. **Uruchamiaj
ten przykład po potwierdzeniu zlecenia.** Program sam nie sprawdza,
czy przyjęto zlecenie, poprawnie odczytano numer albo uzgodniono termin.

**Zgodność z wcześniejszymi plikami ONNX.** W wersji 1.24.4 ONNX Runtime na CPU odtworzyliśmy błędny wybór frazy przy losowaniu z ziarnem, ujemnych ocenach i wykluczeniu części opcji przez limit bajtów. AIM 24.0.1 zmienia maskę wykluczonych opcji w eksporcie ONNX generatorów z ziarnem i tabelą o szerokości co najmniej cztery. Jeżeli używasz takiego pliku, wyeksportuj go ponownie z tymi samymi wagami, również przed porównaniem przez `aim writer audit`. Audyt sprawdza cały graf. Istniejące wagi SafeTensors pozostają zgodne.

## Pierwszy komunikat

Po [instalacji](cli.md) wykonaj polecenia z katalogu AIM. Gotowe pliki można
od razu uruchomić. W Windows w środowisku projektu zamiast `python`
możesz wpisać `.\.venv\Scripts\python.exe`.

```sh
python aim.py run examples/generation/notice.onnx --bytes 48 48 51 49 50 52 240 0 9
python aim.py run examples/generation/notice.safetensors --bytes 48 48 51 49 50 52 240 0 9
python aim.py writer trace examples/generation/notice.aim --row 48 48 51 49 50 52 240 0 9
```

Obie wersje tworzą ten sam tekst, 75 bajtów UTF-8.

> Przyjęliśmy zlecenie 003124. Druk potrwa 240 min. Zachowaj potwierdzenie.

Bajty 48, 48, 51, 49, 50, 52 oznaczają cyfry ASCII `003124`. Kolejne
dwa przechowują liczbę minut jako `u16`, najpierw młodszy bajt. Dla 300 minut
wpisz 44 i 1. Ostatnie 9 to ziarno. Zmień je na inną liczbę od 0 do 255,
aby wypróbować kolejną wersję. Niektóre ziarna dają ten sam tekst.
[Śledzenie](generowanie-lab.md) pokazuje każdą decyzję wraz z ograniczeniami.

## 6.2. Wytrenuj model wyboru słów

Przykład zawiera już [otwarte wagi](../examples/generation/writer.safetensors).
Aby wytrenować własne, skopiuj plik `notice.aim` pod nową nazwą
`moj.aim` w tym samym katalogu. Zmień w kopii `using "writer.safetensors"`
na `using "moje.safetensors"`. Polecenie treningu czyta regułę, więc plik
wag nie musi jeszcze istnieć. Wybierz niewykorzystaną nazwę wyniku.

```sh
python aim.py writer train examples/generation/moj.aim --train examples/generation/data/train.jsonl --validate examples/generation/data/valid.jsonl --seed 7 --epochs 160 -o examples/generation/moje.safetensors
python aim.py writer evaluate examples/generation/moj.aim --train examples/generation/data/train.jsonl --validate examples/generation/data/valid.jsonl
python aim.py build examples/generation/moj.aim
```

Kompilacja tworzy `moj.onnx` i `moj.safetensors`. W obu są już wszystkie wagi.
Samo `moje.safetensors` zawiera parametry sieci przeznaczone do kompilacji.

W [danych](../examples/generation/data/train.jsonl) każdy wiersz JSONL
opisuje jeden komunikat. Wpisz po jednej frazie z każdego `choose` w kolejności
programu. Zachowaj spacje, wielkość liter, polskie znaki i interpunkcję.

```json
{"family":"potwierdzenie-krótkie","minutes":30,"words":["Potwierdzamy zlecenie ",". Czas pracy "," Zachowaj numer."]}
```

- Rozdziel rodziny treści między trening i ocenę. Również całe sekwencje
  `words` muszą być rozłączne. Nieznana fraza lub brak wyboru przerywa trening.
  Zbiory przyjmują 1…10 000 wierszy każdy, z limitem dwóch milionów pozycji
  w macierzy ocen (liczba wiadomości × liczba wyborów × wielkość słownika).
- Jednym symbolem jest cała fraza. Słownik tworzą unikalne warianty
  z `choose` i dodatkowy symbol startowy. Sieć dodaje 12-elementowe wektory
  poprzedniego symbolu (`writer.embedding`), numeru kroku i kontekstu.
  Pierwsze pole `u16` określa kontekst według przedziałów 0, 1…60, 61…240,
  241…65535. Bez niego stosowany jest kontekst 0. Pozostałe wartości trafiają
  do tekstu przez `copy`. Identyfikator nie wpływa na wybór stylu.
- Przy treningu gradientowym używamy poprzedniego symbolu z danych,
  aktywacji ReLU, projekcji liniowej, softmax po dostępnych opcjach
  i entropii krzyżowej. Uczą się również wektory słownika. Po treningu
  współczynniki mnożymy przez 48, bias przez 48², zaokrąglamy i ograniczamy
  do −127…127. Obliczenia gotowego generatora są całkowite.
- [Wyniki porównania z bigramem i szablonem](generowanie-pomiar.md) dotyczą
  małego zbioru syntetycznego. Sieć jest opcją eksperymentalną.
  Zmiana kolejności lub tekstu fraz wymaga wytrenowania zgodnych wag.

## 6.3. Napisz własną regułę

Ten kompletny przykład zapisz jako `krotki.aim`. Opcja `using uniform`
wstawia zerowe wagi dla pierwszej próby bez zbioru treningowego.

```text
generate krotki(job: digits[6], minutes: u16, nonce: u8)
using uniform max_bytes 40 seed nonce
immutable grammar {
    choose("Numer zlecenia ", "Zlecenie ")
    copy(job)
    choose(". Planowany czas ", ". Czas pracy ")
    copy(minutes)
    literal(" min.")
    end
}
else template {
    literal("Nr ")
    copy(job)
    literal(", ")
    copy(minutes)
    literal(" min.")
    end
}
```

```sh
python aim.py build krotki.aim
python aim.py run krotki.onnx --bytes 48 48 51 49 50 52 240 0 9
python aim.py writer trace krotki.aim --row 48 48 51 49 50 52 240 0 9
```

Deklaracja wskazuje od 1 do 16 pól, razem do 64 bajtów.

| Typ | Wejście i zapis w odpowiedzi |
|---|---|
| `digits[n]` | 1…32 cyfry ASCII przechodzą bez zmian. Każdy inny bajt powoduje odmowę całego rekordu. |
| `u16` | Dwa bajty little endian, zapis dziesiętny bez dodatkowych zer. Zero daje znak `0`. |
| `u8` | Wyłącznie ziarno losowania. Wskaż nazwę po `seed`. W trybie `greedy` pomiń pole i zastąp `seed nonce` przez `greedy`. |

`literal` wypisuje dokładny tekst. `choose` zawiera 1…8 różnych fraz.
Każdy tekst ma 1…256 bajtów UTF-8 i nie zawiera znaków sterujących.
Reguła wymaga 1…16 wyborów. Obowiązkowy `end` kończy blok
po najwyżej 32 instrukcjach. Każde pole poza ziarnem trzeba skopiować
dokładnie raz w każdym bloku. Opcjonalny `else template` zawiera wyłącznie
`literal`, `copy` i zakończenie. Wagi nie zmienią tych przejść.
Za to, że każda kombinacja dopuszczonych słów jest prawdziwa i dobrze
brzmi, odpowiada autor reguły.

## 6.4. Ogranicz długość i sposób wyboru

`max_bytes` dopuszcza 1…256 **bajtów**, włącznie z liczbami, spacjami
i jednostkami. Przed każdą decyzją program sprawdza, czy zużyte bajty,
kandydat i najkrótsza pozostała treść mieszczą się w limicie. Dla numeru
`003124` i czasu 240 możliwe długości z przykładu to 36, 40, 42 i 46.
Przy limicie 40 początek „Numer zlecenia ” odpada przed losowaniem.
Przy 35 bajtach zadziała krótszy szablon. Przy 10 bajtach odczytaj status 2.

- `greedy` wybiera największą całkowitą ocenę wśród dopuszczonych fraz.
  Pierwsza wygrywa remis.
- `seed pole` losuje jeden wariant na instrukcję, niezależnie od liczby
  liter. Waga dopuszczonego wariantu wynosi
  `max(128, 4096 + wynik − najlepszy_wynik)`. Pozostałe mają wagę 0.
  W każdym kroku stan zaczynający od ziarna zmienia się według
  `(25173 × stan + 13849) mod 65536`. Wybieramy pierwszy przedział
  sum skumulowanych obejmujący `floor(stan × suma / 65536)`.
  To powtarzalny wybór językowy.

## 6.5. Użyj programu poza projektem

Do wykonania pojedynczego pliku [ONNX](../examples/generation/notice.onnx)
wystarczą NumPy i ONNX Runtime. Graf ma standardowy operator `Loop`
z liczbą kroków równą liczbie wyborów, opset 17 i IR 8. Poniższy skrypt
działa po skopiowaniu samego modelu do bieżącego katalogu.

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("notice.onnx", providers=["CPUExecutionProvider"])
rows = np.array([[48, 48, 51, 49, 50, 52, 240, 0, 9]], np.uint8)
output, length, status, path = session.run(None, {"input": rows})
if status[0] == 0:
    print(output[0, :length[0]].tobytes().decode("utf-8"))
```

Dla [SafeTensors](../examples/generation/notice.safetensors) skorzystaj z ogólnego
wykonawcy AIM. Po `from aim_lang.generation.program import prepare_generation` wywołaj
`run = prepare_generation(Path("notice.safetensors").read_bytes())`, importując
wcześniej `Path` z `pathlib`. Funkcja `run(rows)` zwraca te same cztery tablice.

| Port | Typ i znaczenie |
|---|---|
| `input` | `uint8[B,W]`, rekordy zgodnie z kolejnością deklaracji |
| `output` | `uint8[B,N]`, UTF-8 wraz z dopełnieniem zerami |
| `length` | `int64[B]`, liczba bajtów treści |
| `status` | `int64[B]`, 0 sukces, 1 błędne cyfry, 2 brak budżetu, 3 uszkodzone wagi bez dostępnego szablonu |
| `path` | `int64[B]`, 0 odmowa, 1 wybór przez regułę i sieć, 2 szablon awaryjny |

W przykładzie W = 9 i N = 128. Każdy wiersz jest niezależny. Przy odmowie
treść i długość są wyzerowane. Błąd cyfr ma pierwszeństwo i blokuje szablon.
Szablon działa, gdy reguła nie mieści się w limicie lub współczynniki
w poprawnie ukształtowanym modelu znalazły się poza zakresem. Błędne
wymiary lub typy wag zatrzymują ładowanie albo wykonanie.
Metadane `aim.kind=generate`, `aim.format=7`, `aim.width` i `aim.output`
opisują ABI. `aim.grammar` to znormalizowana reguła bez ścieżki do pliku
wag, z neutralnym znacznikiem `using uniform`. Do oceny używane są rzeczywiste
tensory `writer.*` zawarte w każdym modelu.

[Audyt, śledzenie i lokalne szkice](generowanie-lab.md) ·
[Porównanie z C i ocena 100 par](generowanie-pomiar.md)

```sh
python -m unittest discover -s tests -p "test_generation*.py" -v
```
