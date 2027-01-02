# Runda 2 raportu bloków: wynik na grafach sprawdzających

2026-12-31. Obowiązywał zamrożony `PROTOKOL-runda2.md` (SHA-256 `11733554…b1c22a`). Przewidywania
zapisałem przed uruchomieniem w `PRZEWIDYWANIA-runda2.md` (SHA-256 `49d195ff…0594b5`, szyna #2300).
Narzędzie to commit df4ffdf. Bez PR i bez zmian w main.

## Wynik: nie przechodzi
| graf | rodzina | narzędzie (ścisła) | precyzja raportu | rozbity (dodatkowo) | okna (odniesienie) | przewidywałem |
|---|---|---|---|---|---|---|
| Gemma-3 270M | nowa | 0/4 | brak propozycji | — | 3/4 | 2/4 |
| Granite-4.0-H 350M | nowa | 0/6 (błąd konwersji) | — | — | 3/6 | 4/6 |
| Llama-3.2 1B | bliźniak SmolLM2 | 2/3 | 0,354 | 3/3 | 3/3 | 2/3 |
| LFM2 350M | bliźniak LFM2.5 | 0/6 | brak propozycji | — | 5/6 | 6/6 |
| **razem** | | **2/19 (11%)** | | | 14/19 | 14/19 |

Nie jest spełniony żaden z trzech warunków:
- łącznie 11% (próg 80%);
- najsłabszy graf 0% (próg 60%);
- najniższa precyzja raportu 0 (próg 0,15).

Nowe architektury dały 0/10, a bliźniaki 2/9. Zgodnie z protokołem kończę rundy na tym zbiorze,
a raport bloków zostaje pomysłem diagnostycznym.

## Sprawdzenie
Trzech niezależnych recenzentów odtworzyło wynik. Zrobili to bez zmian w zamrożonych plikach.
- Zgadzają się skróty SHA-256 wszystkich czterech grafów, protokołu, oceny, `zbiorczo.py`, `run3.sh`
  i prawdy z nazw, a także wersje bibliotek.
- Narzędzie uruchomione ze świeżego klonu na commicie df4ffdf dało raporty identyczne bajt
  w bajt. Identyczne były też `zbiorczo.json` i ocena każdego grafu.
- Odniesienie 14/19 też się powtarza. Ono również nie spełnia warunków: 74%, granite 50%,
  precyzja najwyżej 0,048. Pokazuje tylko, że w tych grafach rodzaje z nazw naprawdę są powtarzanymi
  ciągami operatorów. Nie świadczy o lepszym wykrywaniu bloków. W Gemma jego „trafienie” uwagi
  bierze się stąd, że ignoruje atrybuty i łączy uwagę z oknem z pełną uwagą.

Uwaga techniczna: paczka `etap1a/bloki-multi-r2.bundle` jest „cienka” i wymaga commitu bazowego
f0d2fce. Sam `git clone` paczki się nie uda: trzeba ją pobrać do repozytorium, które ma f0d2fce.

## Dlaczego tak wyszło (diagnoza, nie poprawka)
**Gemma i LFM2: boczna droga od głównego wejścia.**
- W tych grafach (eksporter „huggingface”) `input_ids` trafia nie tylko do osadzeń (Gather), ale
  też do `Shape` (`/model/shared_dims/root_input/Shape`). Stamtąd maska i bias uwagi
  (`attn_mask_…/Cast`, `gqa_attention_bias/Expand`) docierają do każdej warstwy uwagi.
  W LFM2 dochodzą do tego wartości `shared_conv/…`, które trafiają do każdej warstwy konwolucji.
- Narzędzie dzieli pień w węzłach, przez które przechodzi każda droga od głównego wejścia do wyniku.
  Przez tę boczną drogę żaden węzeł warstwy takim punktem nie jest.
- W efekcie pień ma tylko 4 cięcia w Gemma i 5 w LFM2, wszystkie na końcu ostatniej warstwy.
  Wszystkie warstwy lądują w jednym odcinku (400 i 344 węzłów), więc nic się nie powtarza.
  Narzędzie zgłasza wtedy tylko rodzaje z jednym operatorem.
- W grafach strojących i w Llamie `input_ids` trafia tylko do osadzeń, a maska pochodzi
  z `attention_mask`. Dlatego tam to działało (Llama: 34 cięcia).
- LFM2 to ta sama architektura co strojący LFM2.5. Zawiódł więc inny eksporter, nie architektura.

**Granite: konwersja `--multi` nie obsługuje podgrafów.**
- Każda z 28 warstw mamba ma węzeł If z podgrafami. Istniejący tłumacz `--multi` odrzuca atrybut
  `then_branch` (`aim_lang/net/multi.py:136`), tak samo z `--blocks`, bez niego i na main f0d2fce.
  Sam raport bloków nawet się nie uruchomił.
- Recenzent wywołał zamrożone `find_blocks` bezpośrednio, poza protokołem i tylko informacyjnie.
  Wynik to nadal 0/6, bo ta sama boczna droga od `Shape(input_ids)` występuje i tutaj.
  Błąd konwersji nie ukrył więc sukcesu.

**Llama: zadziałało jak w SmolLM2.**
- `attn` i `mlp` są znalezione dokładnie (pokrycie i precyzja 1,0).
- Rodzaju warstwy brakuje, bo warstwa 0 ma zwykłą normę zamiast Skip…Norm. Po rozbiciu wynik to 3/3.
- To jeden graf z rodziny strojącej, więc nie wolno tego uogólniać.

## Moje przewidywania a wynik
- Llama: trafione dokładnie.
- Granite: dobrze przewidziałem brak `residual_mul` (dwa niepołączone mnożenia). Nie przewidziałem,
  że konwersja odrzuci węzły If.
- Gemma i LFM2: przewidywałem, że zachowanie z grafów strojących przeniesie się na nie. Nie
  przewidziałem bocznej drogi od `input_ids`, której w grafach strojących nie było.

## Słabość samego protokołu (nauka na przyszłość)
- Wynik „przechodzi” był z góry niemożliwy. W Gemma prawda z nazw łączy 15 warstw z uwagą z oknem
  i 3 z pełną uwagą. Narzędzie, które szanuje atrybuty, mogło więc dostać najwyżej 2/4 = 50%,
  poniżej progu 60%. Przewidziałem to w `PRZEWIDYWANIA-runda2.md`, ale nie usunąłem tego grafu
  z protokołu.
- Przyszły protokół nie powinien zawierać grafu, którego prawdy nie spełni żadne narzędzie
  szanujące atrybuty. Sama decyzja niesie więc mało informacji; ważniejsze są wielkości i przyczyny.
- Nie twierdzę, że reguła wariantów uwagi albo warstwa 0 spowodowały porażkę. Ograniczały Gemmę
  do 2/4, a wynik to 0/4.

## Czego ten wynik NIE mówi
- Nie mówi, że narzędzie działa na nowych architekturach (0/10). Nie działa nawet na tej samej
  architekturze z innego eksportera (LFM2 0/6).
- Nie mówi, że jakaś poprawka by pomogła. Recenzent sprawdził na wyrzucanej kopii jedną możliwą
  zmianę: rdzeń pnia budowany od jednego odbiorcy głównego wejścia, wybranego po najdłuższym łańcuchu.
  Na tych samych grafach dało to Gemma 2/4, LFM2 6/6, Llama bez zmian. Ale to są te same grafy,
  które już widziałem. Taka zmiana nie zmienia wyniku rundy 2. Oceniłaby ją dopiero nowa runda na
  nowych grafach, a ta wymaga osobnej decyzji użytkownika.
- Nie mówi, że odniesienie z oknami jest lepszym wykrywaczem.

## Pliki
- `etap1a/prawda-runda2.json` i `etap1a/przed_r2.py`: prawda z nazw zapisana przed uruchomieniem.
- Wyniki: `etap1a/wyniki-runda2/` (raporty narzędzia, oceny, `zbiorczo.json`).
- Sprawdzenia recenzentów leżą w moim folderze roboczym (`runda2-weryfikacja/`, poza repozytorium).
