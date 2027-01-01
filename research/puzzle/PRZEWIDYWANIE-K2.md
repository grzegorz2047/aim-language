# Puzzle · Przewidywanie dla K2 Horizon 3.7B

> **Szkic.** Treść zamrozi dopiero następny commit, po niezależnym sprawdzeniu. Model nie jest jeszcze pobrany.

Zapisane 1 stycznia 2027, **przed pobraniem wag i słownika tego modelu**. Znamy tylko jego `config.json`, kod i listę plików.

**Spodziewamy się obrazu takiego jak w Nanbeige.** Powtarzanie będzie rozłożone na wiele głowic. Jedna reguła „co było potem” zastąpi je razem na powtórzonych ciągach, ale nie opisze większości z nich osobno i nie wystarczy na zwykłym tekście.

**Obraz z puzzli:** zanim otworzymy czwarte pudełko, zapisujemy, co na nim będzie. Spodziewamy się wielu elementów o podobnej roli, a nie kilku wyraźnych. Nasz jeden wspólny kształt złoży z nich obrazek razem, choć do prawie żadnego nie będzie pasował dokładnie.

## Na czym to opieramy

| Model | Głowice w modelu | Ile zysku z powtórki zabiera wybrany mały obwód |
|---|---|---:|
| [SmolLM2-135M](WYNIKI-SMOL-2.md) | 270 | 59%, 4 klocki |
| [LFM3-1.7B](WYNIKI-LFM3.md) | 192 i warstwy splotowe | 39%, 3 klocki |
| [Nanbeige4.3-3B](WYNIKI-NANBEIGE.md) | 1056, każda użyta dwa razy | 5%, 2 klocki. Najsilniejszy zestaw z 6 klocków: 10,5% na tekstach roboczych |
| **K2 Horizon 3.7B** | **1152, każda użyta raz** | **przewidujemy mniej niż 20% dla najsilniejszego zestawu do 6 klocków** |

- **Za:** im więcej głowic, tym bardziej rozłożone było powtarzanie. K2 ma ich prawie tyle co Nanbeige.
- **Przeciw:** to tylko trzy modele, a Nanbeige jako jedyny przechodzi przez te same warstwy dwa razy. Jeśli to przez to powtarzanie się tam rozłożyło, K2 może mieć mały obwód, jak dwa pierwsze modele.

Ten pomiar pomoże więc rozróżnić dwa wyjaśnienia: dużo głowic albo dwa przejścia. Jeden model niczego tu jednak nie udowodni.

## Przewidywania

Pewność to nasza ocena przed pomiarem, a nie wynik obliczeń. Cztery **główne** przewidywania składają się na obraz z Nanbeige.

| Nr | Co przewidujemy | Spodziewana wartość | Pewność |
|---|---|---|---:|
| **P1, główne** | **Powtarzanie jest rozłożone.** Najsilniejszy mały zestaw, do 6 klocków, zabiera mniej niż 20% zysku. | 5–18% | 70% |
| **P2** | **Większy zestaw jest ważny.** Wyłączenie 44 klocków „co było potem” zabiera co najmniej 20% zysku i szkodzi bardziej niż każdy z 20 losowych zestawów. | 30–70% | 90% |
| **P3, główne** | **Jedna reguła zastępuje je razem na ciągach.** Naprawa mieści się między 80% a 110%, a wierność wynosi co najmniej 80%. Liczby reguły bierzemy z Nanbeige bez dopasowania. | wierność 85–97% | 70% |
| **P4** | **Sam wzór zadziała czasem też gdzie indziej.** W co najmniej 1 z 20 losowych zestawów reguła da naprawę albo wierność powyżej 25%. | 1–6 zestawów | 65% |
| **P5, główne** | **Osobno reguła nie pasuje.** Warunek C7, czyli zgodność co najmniej 50%, spełnia mniej niż 33 z 44 klocków. | 0–10 klocków | 85% |
| **P6, główne** | **Na zwykłym tekście jedna reguła nie wystarcza.** Wierność jest niższa niż 50%. | od −10% do 30% | 90% |
| **P7** | **Obie role są połączone.** Przecięcie połączenia od „co było przede mną” do „co było potem” daje co najmniej połowę szkody z wyłączenia „co było potem”. | 60–150% | 80% |
| **P8** | **Klocki „co było potem” leżą w środku i dalej.** Co najmniej 7 z 10 najsilniejszych jest w warstwach 14–28, licząc od 0 do 35. | 8–10 z 10 | 75% |

- **Że trafimy wszystkie cztery główne naraz**, oceniamy na około 40%. Bardziej prawdopodobne jest więc, że choć jedno chybi.
- **Naprawy na zwykłym tekście nie przewidujemy.** W Nanbeige pomyliliśmy się co do niej, a wynik wypadł na samej granicy progu.
- **P7 i P8 opieramy na wszystkich trzech modelach.** Przecięcie dawało 144%, 78% i 68% szkody. Klocki „co było potem” leżały w SmolLM2 około 60% głębokości modelu, w LFM3 60% i 94%, a w Nanbeige 9 z 10 najsilniejszych było między 70% a 75% głębokości jednego przejścia.

## Jak to sprawdzimy

Definicje, miary i progi są takie same jak w kryteriach [pierwszej](KRYTERIA-NANBEIGE.md) i [drugiej](KRYTERIA-NANBEIGE-2.md) rundy Nanbeige. Tu zapisujemy tylko to, co jest inne.

- **Małe zestawy (P1, P7)** sprawdzamy tak jak w pierwszej rundzie, tylko na tekstach roboczych: 20 kandydatów „co było potem”, 16 „co było przede mną”, najwyżej 98 zestawów. Do P1 idzie ten, który zabiera najwięcej zysku. Do P7 idzie ten, który wygrywa według zasad pierwszej rundy.
- **Większy zestaw (P2–P6)** to 44 klocki, które na ciągach roboczych najmocniej patrzą na słowo po wcześniejszym wystąpieniu. To 3,8% głowic, tak jak 80 z 2112 klocków w Nanbeige.
- **Reguła (P3–P6)** ma te same liczby co w Nanbeige: początek 100, zgodne miejsce 10, ważne słowo 1. **Niczego nie dopasowujemy do K2.** Na nowo powstaje tylko lista pospolitych słów, tym samym sposobem, bo zależy od słownika.
- **Losowe zestawy** mają tyle samo głowic w tych samych warstwach, bez pierwszych 88 miejsc z kolejności. Jeśli w warstwie zabraknie wolnych głowic, bierzemy je z najbliższej warstwy, a przy remisie z wcześniejszej.
- **Ciągi:** robocze z ziarna 41 (32 ciągi), końcowe z ziarna 42 (64 ciągi).
- **Zwykły tekst:** roboczy to początki artykułów `train` 1–300. Końcowy to 48 fragmentów po 256 tokenów, każdy z innego artykułu od 301., zaczynając po jego 1280. słowie. Tych miejsc nie użyła żadna wcześniejsza runda. Pomijamy fragmenty, które mają 8 kolejnych słów wspólnych z użytymi wcześniej.

**Do wiadomości** policzymy też, ile zysku zabiera 6, 20, 80 i 160 najsilniejszych klocków, oraz dokąd patrzy każdy z 44 klocków.

## Jak ocenimy przewidywania

| Ocena | Kiedy |
|---|---|
| **Trafione** | Wynik spełnia warunek razem z całym 95-procentowym przedziałem. W P4, P5 i P8 liczą się same wartości. |
| **Chybione** | Wynik nie spełnia warunku. W P1 i P6 cały przedział leży na próg albo powyżej. |
| **Nierozstrzygnięte** | W P1 i P6 próg leży wewnątrz przedziału. |

- Jeśli P2 jest chybione, P3–P6 są nierozstrzygnięte, bo zestaw nie jest ważny.
- Jeśli wyłączenie „co było potem” w małym zestawie szkodzi mniej niż o 0,01 nata, P7 jest nierozstrzygnięte.
- Jeśli model zyskuje na powtórce mniej niż 1 nat, całe przewidywanie jest nierozstrzygnięte. Spodziewamy się 10–14 natów.

**Co wtedy powiemy:**

- **Cztery główne trafione:** obraz z Nanbeige powtórzył się w drugim modelu. Nadal nie znaczy to, że reguła opisuje pojedyncze klocki.
- **P1 chybione:** w K2 wystarcza mały obwód. Sama liczba głowic nie tłumaczy wtedy rozłożenia, a dwa przejścia Nanbeige są mocniejszym podejrzanym.
- **P3 chybione:** wspólny wzór z Nanbeige nie przenosi się do innego modelu bez dopasowania.
- **P5 albo P6 chybione:** reguła jest lepszym opisem, niż sądzimy.

Przewidywań, progów i pewności nie zmieniamy po pobraniu modelu. Po pobraniu wolno tylko dopisać rzeczy techniczne: sumy kontrolne, listę pospolitych słów i wybrane klocki. Trafią do osobnego commitu przed otwarciem tekstów końcowych. Pomiar końcowy robimy raz.

Zanim zaczniemy, nasze obliczenia muszą zgodzić się z kodem autorów na krótkim tekście. Bez tego nie mierzymy. Na końcu sprawdzimy też, czy opis w AIM nie zmienia bitów w warstwach z klockami.

## Czego potrzeba

- **Osobnej zgody na pobranie:** wagi 10,12 GB, słownik i mały plik `configuration_k2_horizon.py` z [rewizji `be17816c`](https://huggingface.co/IFM/K2-Horizon-3.7B/tree/be17816c7c029f94a87ffd45602019cc1dfc750c). Licencja Apache 2.0.
- **Czasu:** orientacyjnie 5–8 godzin obliczeń w chmurze. To szacunek na podstawie Nanbeige, nie pomiar.
