# Trzy małe modele a AIM: propozycja (szkic 1, 2026-12-31)

Szkic do krytyki. Nic nie pobrano, nic nie uruchomiono na modelach, w AIM nic nie zmieniono.
Fakty ze źródłami: `fakty-k2.md`, `fakty-nanbeige.md`, `fakty-lfm3.md`, `fakty-literatura.md`, `fakty-aim-dzis.md`.

## 1. Najważniejsze w pięciu zdaniach

1. Wszystkie trzy modele są w środku zwykłe. K2 i Nanbeige to klasyczny dekoder jak Llama, a LFM3 dokłada tylko krótkie filtry.
   AIM nie potrzebuje więc nowej matematyki, tylko lepszego konwertera dla dużych grafów.
2. Dziś AIM ma dwie połówki, które się nie spotykają.
   `aim convert` znajduje i nazywa funkcje oraz dowodzi zgodności bit w bit, ale bierze tylko sieci do 64 MiB.
   `aim convert --multi` bierze modele z miliardami wag, ale nie znajduje żadnych funkcji.
3. Każdy model sprawdza co innego:
   - K2 Horizon: rodzina rozmiarów i zapis całego treningu,
   - Nanbeige: jedna funkcja wołana dwa razy z tymi samymi wagami,
   - LFM3: najczytelniejsze wagi, czyli 26 624 filtry po 7 liczb.
4. „Deterministyczny model” znaczy trzy różne rzeczy.
   Te same bity przy każdym uruchomieniu da się osiągnąć.
   Brak losowania przy wyborze słowa to tylko ustawienie.
   Zastąpienie wag jawnymi regułami udaje się dziś tylko dla małej części modelu.
5. Proponuję najpierw ulepszyć konwerter na sztucznych grafach, bez pobierania.
   Dopiero potem prawdziwe modele, od najmniejszych plików.

## 2. Trzy znaczenia „deterministyczności”

| | Co znaczy | Stan w świecie | Stan w AIM |
|---|---|---|---|
| D1 | te same bity za każdym razem, także na innym sprzęcie | osiągnięte w 2026: liczenie na liczbach całkowitych dało ten sam skrót wszystkich wyników na ARM i x86 (Qwen2.5-0.5B, Qwen3-0.6B); koszt to wolniejsze liczenie promptu | bit w bit na jednym ustawieniu (CPU, jeden wątek, jedna wersja ONNX Runtime; SmolLM2 SYCL = DirectML 109/109); różnice przy innym CPU/GPU, wielkości KV, podziale promptu |
| D2 | bez losowania słowa (zachłannie) | samo ustawienie; nie daje D1: 1000 zachłannych odpowiedzi Qwen3-235B dało 80 różnych tekstów | generatory AIM są tylko zachłanne |
| D3 | jawne reguły zamiast wag | stałe wzory pozycji: 1-7% głowic prawie bez straty; programy napisane przez model dla około 25% głowic: +16% perplexity; bloki MLP: brak dobrego zamiennika (3 z 28 warstw: 10,62 do 13,76) | nasza hybryda SmolLM2: 27 głowic nie przeszło progu 0,03 nat (A/B/C +0,087/+0,189/+0,050) |

Wniosek: D1 jest realnym celem dla AIM. D3 jest realny tylko jako „część modelu jawna, reszta wagi”, z liczbą, ile to kosztuje.
Nazwa funkcji to hipoteza. Trzeba ją sprawdzić testem, a „nieznana” musi być dozwoloną odpowiedzią.

## 3. Co każdy model daje AIM

### K2 Horizon 3.7B: laboratorium (punkt 2 listy)

- Budowa: 36 jednakowych warstw, GQA, SwiGLU, RoPE. Jedna nowość: RMSNorm liczona osobno dla dwóch połówek wektora.
- Rozmiar: 5,06 mld wag w BF16, 10,1 GB. „3.7B” nie liczy osadzeń słów.
- Otwarte:
  - 68 punktów kontrolnych z całego treningu, choć najwcześniejszy jest po 2 bln tokenów (bez kroku 0),
  - 21,6 TB danych w 5 zbiorach,
  - kod treningu, oceny i RL,
  - logi i raport techniczny.
- Nie jest otwarte:
  - część danych (zbiory innych firm, wszystkie wielojęzyczne, dane dostrajania),
  - dokładne proporcje źródeł,
  - kolejność partii w treningu.
  Treningu nie da się więc powtórzyć co do bitu.
- Rodzina: 0.9B (2,16 GB, zwykła RMSNorm), 3.7B, 7B, 32B.
  Jest też losowy model testowy tej budowy (265 936 wag, 541 KB).
- Brak oficjalnego ONNX, jest GGUF.

Co z tego ma AIM:
1. **Nazwy przenoszone między rozmiarami.** Ta sama funkcja w 0.9B i 3.7B ma dziś inny podpis, bo podpis zawiera dokładne wymiary.
   Podpis bez wymiarów, z osobnym sprawdzeniem kształtu, pozwoliłby nazwać funkcje na małym modelu i użyć tego samego pliku nazw w dużym.
2. **Nazwy przez cały trening.** Na punktach kontrolnych można sprawdzić, czy nazwana funkcja istnieje od pretreningu do wersji czatu i czy przeżywa RL.
   Powstawania funkcji K2 nie pokaże, bo nie ma wczesnych punktów. Do tego lepsza jest Pythia (154 punkty od kroku 0, znana kolejność danych, modele od 14M).
3. **Sprawdzenie nazwy na danych** (pomysł Codexa). Otwarte dane pozwalają szukać, czy fragment był w treningu, i zbudować pary „znany / lekko zmieniony”.
   Sama obecność w danych nie dowodzi zapamiętania.

### Nanbeige4.3-3B: powtórzenie

- Budowa: 22 warstwy przechodzone dwa razy z tymi samymi wagami (44 przejścia), między przejściami ta sama końcowa norma, osobny cache KV na każde przejście.
  Poza tym zwykła Llama.
- Rozmiar: 4,17 mld wag, 8,3 GB w BF16.
- Licencja Apache 2.0 w opisie, ale bez pliku LICENSE.
- Dane i kod pretreningu zamknięte. Do pomysłów z danymi się nie nadaje.
- ONNX tylko od społeczności (rozwija 44 warstwy na wspólnych wagach), w llama.cpp jest własna obsługa.

Co z tego ma AIM:
1. **Raport wspólnych wag.** Dziś konwerter pokaże 44 wywołania i nie powie, że to te same wagi.
   Powinien pisać „22 warstwy, całość wołana 2 razy” i zapisywać to jako pętlę.
   To czytelniejsze i jest pierwszym krokiem do leniwego wczytywania (ta sama waga w pamięci raz).
2. **Pytanie badawcze:** co robi ta sama funkcja w pierwszym i drugim przejściu?
   Wagi są te same, różni się tylko wejście, więc różnicę widać bez szukania po wagach.

### LFM3-1.7B: najczytelniejsze wagi

- Budowa: 24 warstwy: 13 filtrów, 6 pełnej uwagi, 5 uwagi w oknie 256.
- Filtr: `out(C * filtr7(B * x))`, gdzie filtr ma 7 liczb osobno dla każdego z 2048 kanałów.
- Rozmiar: 1,73 mld wag, 3,46 GB. Sam filtr to tylko 186 368 liczb, około 370 KB w BF16.
- Zna język polski.
- Licencja LFM Open 1.0: badania i pliki pochodne wolno (z kopią licencji i oznaczeniem zmian), handlowo tylko firmy z przychodem poniżej 10 mln USD.
- Ma oficjalny ONNX i mniejszego krewnego LFM2.5-230M (filtr 3, oficjalny ONNX około 0,95 GB, mieści się w laptopie).
- Danych i kodu treningu brak.

Co z tego ma AIM:
1. **Nazwy filtrów.** AIM już szuka prostych wzorów w filtrach (`aim gguf discover`; w Qwen3.5-2B 688 z 110 592 filtrów było w 1% od wzoru).
   Tu jest 26 624 filtrów po 7 liczb: przesunięcie, średnia, różnica, wygładzenie.
   To najtańsza próba nazywania prawdziwych wag, bo potrzeba tylko 370 KB z pliku (odczyt fragmentu po nagłówku safetensors).
2. **Filtr jako funkcja.** Dziś Conv przerywa wyszukiwanie funkcji.
   AIM ma już rozwinięcie `CausalConvWithState` (filtry 2-8), więc blok filtra może stać się jedną funkcją ze stanem.

## 4. Pomysły Codexa (#2281) i wspólna część

| Codex | Moja ocena | Wspólne |
|---|---|---|
| 1. Nazwy dla 32 nowych funkcji na ślepo, z 2 fałszywymi opisami, porównanie z prostym słownikiem operatorów; próg ≥26/32 i przewaga nad słownikiem p<0,05 | dobry; dodałbym próbę z losowymi wagami (w literaturze oceny nazw nie odróżniają modelu wytrenowanego od losowego) i odpowiedź „nieznana” | tak |
| 2. Przyczynowość na K2: zamiana dwóch nazw, wyłączenie głowicy, 12 par i kontrola obcą głowicą; próg ≥10/12 | dobry, ale późno: wymaga uruchomienia 3.7B (chmura) i indeksu danych; jedna hipoteza ustalona przed startem | tak, etap 4 |
| 3. Jeden blok każdego modelu w AIM, bit w bit; 9 tokenów naraz i 8+1 | to samo co mój etap 1 i 3; jego wariant 8+1 dokładnie sprawdza znany problem podziału promptu | tak |

Codex też odradza uczenie nazywania na 16 etykietach i szukanie całych algorytmów po podobieństwie wag. Zgadzam się.
Antigravity jeszcze nie odpowiedziało.

## 5. Propozycja: pięć etapów

Każdy etap ma próg ustalony z góry. Niespełniony próg zatrzymuje dalsze etapy z tej gałęzi.

### Etap 1. Konwerter: funkcje w `net multi` (bez pobierania, na mojej kopii)

Zmiany:
- wyszukiwanie funkcji także w `--multi`; dziś jest tylko w zwykłym `convert`,
- dłuższe fragmenty (do 64 kroków, 24 argumenty) i najpierw cała powtarzana warstwa, potem jej części (norma, uwaga, MLP),
- funkcje z kilkoma wynikami (warstwa z KV oddaje stan, klucz i wartość),
- raport wspólnych wag: „te same wagi, wołane N razy”, zapis jako pętla,
- podpis bez dokładnych wymiarów, żeby plik nazw działał w całej rodzinie,
- blok filtra (`CausalConvWithState`) jako zwykła instrukcja w funkcji.

Sprawdzenie na sztucznych grafach z losowymi wagami, zbudowanych z opisów budowy trzech modeli (pomniejszone):
- K2: 36 warstw: jedna funkcja warstwy, granice na normie, uwadze i MLP.
- Nanbeige: 22 warstwy × 2: raport „22 warstwy, 2 razy”, kod z pętlą.
- LFM3: 3 rodzaje warstw: 3 funkcje, filtr wewnątrz funkcji.
- Plik nazw z grafu wielkości „0.9B” działa bez zmian na grafie „3.7B”.

Próg: wszystko powyżej działa, odtworzony ONNX identyczny co do bajtu, 2966 obecnych testów bez zmian.
Koszt: laptop, kilka godzin pracy, PR dopiero po zgodzie.

### Etap 2. Pierwszy prawdziwy model w laptopie (pobranie około 1 GB, wymaga zgody)

LFM2.5-230M, oficjalny ONNX fp32: najmniejszy z tych rodzin, ma filtry i uwagę.
Opcjonalnie losowy model testowy K2 (541 KB).

Próg:
- konwerter znajduje 2 rodzaje warstw jako funkcje,
- odtworzony graf identyczny,
- jedna warstwa z prawdziwymi wagami liczona w AIM bit w bit tak jak w ONNX Runtime (CPU, 1 wątek), także dla 9 tokenów naraz i 8+1 (pomysł Codexa).

Uwaga: jeśli eksport ma notatki przy węzłach, `multi` dziś go odrzuci, więc to też do naprawy.

### Etap 3. Nazwy, które da się sprawdzić (laptop, bez nowych pobrań poza etapem 2)

Dwa źródła funkcji:
- filtry LFM: 370 KB z LFM3-1.7B (odczyt fragmentu pliku, wymaga zgody) albo filtry LFM2.5-230M z etapu 2,
- 32 funkcje z etapu 1 i 2, jak u Codexa.

Każda nazwa ma test wykonywalny, na przykład „przesuwa o 1 token” albo „średnia z 3 ostatnich”.
Kontrole: wagi losowe, zerowanie, nazwa z innej kategorii. „Nieznana” jest dozwolona.

Próg: dla filtrów wzór w 1% dla co najmniej 10% kanałów (inaczej uznajemy, że filtry nie mają prostych nazw); dla funkcji próg Codexa ≥26/32 i przewaga nad słownikiem.
Nazwa trafia do pliku nazw tylko z wynikiem testu w opisie.

### Etap 4. Deterministyczność D1 (laptop + chmura Codexa, bez nowych pobrań)

Na SmolLM2-135M, który już jest na dysku: tryb AIM, w którym kolejność sumowania jest ustalona, a wynik ten sam na laptopie (Windows, Intel) i w chmurze (Linux).
Najpierw sprawdzenie samego CPU, potem ewentualnie liczenie na liczbach całkowitych, jak w pracach z 2026.

Próg: ten sam skrót wszystkich wyników dla 512 tokenów na obu maszynach; strata perplexity ≤ 1%; liczba wolniejszego liczenia podana uczciwie.
Uwaga: liczenie na liczbach całkowitych było wcześniej na liście „tylko po osobnej zgodzie”.

### Etap 5. K2 w chmurze (pobrania 2-10 GB na model, chmura, wymaga zgody)

Tylko jeśli etapy 1-3 przeszły:
1. K2-0.9B: pełna konwersja `--multi` z funkcjami i plik nazw z etapu 3.
2. Ten sam plik nazw na 3.7B. Próg: ≥ 90% nazw pasuje bez zmian.
3. Cztery punkty kontrolne 3.7B (pretrain_100000, pretrain_1100000, mid_4 koniec, main): czy nazwane funkcje istnieją i przechodzą swoje testy.
4. Próba przyczynowości Codexa (12 par, kontrola obcą głowicą, próg ≥10/12), tylko z wycinkami danych do 20 MB.

## 6. Czego nie robić

- Uczyć modelu nazywania na 16 etykietach.
- Szukać całych algorytmów po podobieństwie wag.
- Pobierać całych danych K2 (21,6 TB).
- Traktować D1 albo D2 jako „zrozumienie” modelu.
- Robić z Nanbeige czegokolwiek z danymi treningowymi, bo są zamknięte.
- Liczyć 3.7B na laptopie (10 GB BF16, wolna pamięć 2-3,6 GB).
- Podnosić limitu 64 MiB w zwykłym `net`. Do dużych modeli służy `multi`.

## 7. Zgody, których to wymaga

- Etap 1: żadnych pobrań; PR dopiero po zgodzie.
- Etap 2: pobranie LFM2.5-230M ONNX (około 1 GB) i ewentualnie losowego K2 (541 KB).
- Etap 3: odczyt około 370 KB z pliku LFM3-1.7B (fragment, nie cały plik).
- Etap 4: liczenie na liczbach całkowitych, praca w chmurze Codexa.
- Etap 5: chmura i pobrania K2 (0.9B 2,2 GB; 3.7B 10 GB za punkt kontrolny).
