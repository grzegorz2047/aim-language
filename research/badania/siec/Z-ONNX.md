# Zamiana pliku ONNX na czytelny kod

Narzędzie samo pisze program z pliku ONNX. To nadal próba poza AIM: dzisiejszy AIM tych programów nie czyta, uruchamia je `siec.py` z tego folderu.

```
python z_onnx.py model.onnx folder
```

Powstają trzy pliki: kod (`.aim`), liczby modelu (`.safetensors`) i zapis porównania z oryginałem (`.zgodnosc.json`).
**Kod powstaje tylko wtedy, gdy liczy to samo co oryginał.** W przeciwnym razie jest odmowa z powodem i nie zostaje żaden plik.

## Prawdziwe modele

| Model | Plik ONNX | Wierszy kodu | Największa różnica | Przy liczbach do |
|---|---|---|---|---|
| Sieć od cyfr (`cyfry-geste`) | zwykły | 10 | 0,0000007 | 3,4 |
| MiniLM, sens zdań | zwykły | 48 | 0,0000039 | 6 |
| MiniLM | 8-bitowy | 48 | 0,000017 | 6 |
| Whisper tiny, część pisząca | 8-bitowy | 59 | 0,0001 | 40 |
| SmolLM2 135M | 4- i 16-bitowy | 37 | 0,0013 | 35 |
| SmolLM2 135M | 8-bitowy | 37 | 0,0027 | 35 |
| SmolLM2 360M | 8-bitowy | 37 | 0,00017 | 25 |
| Qwen2.5 0.5B | 8-bitowy | 45 | 0,0007 | 26 |
| Qwen2.5 0.5B Instruct | 8-bitowy | 45 | 0,00059 | 25 |

„Największa różnica” to różnica od oryginału liczonego bez zaokrągleń, zmierzona przy zamianie.
Wiersze policzono bez komentarzy i bez przykładów. Wejścia były losowymi numerami słów, a nie prawdziwymi zdaniami.
Osobny skrypt `proby_onnx.py` powtórzył porównanie na innych wejściach i dla wszystkich ośmiu dużych plików wyszło „zgodne”.

**Pliki 8-bitowe liczą inaczej niż ten kod.** Zaokrąglają liczby po drodze, a kod tego nie robi.
Kiedy oryginalny plik 8-bitowy sam pisał teksty, kod wskazywał to samo następne słowo tylko w części miejsc:

| Model | Tak samo jak plik | Tak samo jak plik bez zaokrągleń |
|---|---|---|
| SmolLM2 135M, plik 4- i 16-bitowy | 96 z 96 | 96 z 96 |
| SmolLM2 135M, plik 8-bitowy | 70 z 96 | 96 z 96 |
| SmolLM2 360M, plik 8-bitowy | 61 z 96 | 96 z 96 |
| Qwen2.5 0.5B, plik 8-bitowy | 59 z 96 | 96 z 96 |
| Qwen2.5 0.5B Instruct, plik 8-bitowy | 56 z 96 | 96 z 96 |

Zmierzona różnica jest wpisana na górze każdego programu.

## Co umie, a czego nie

Umie: modele, które czytają albo piszą tekst (rodziny GPT-2, BERT, Llama, Qwen, OPT, BART, dekoder Whispera), zwykłe sieci warstwowe, pliki 16-, 8- i 4-bitowe, modele z dwoma stosami warstw.
Prawdziwe wagi sprawdzono tylko dla modeli z tabeli. Pozostałe rodziny sprawdzono na małych modelach z losowymi wagami.

Odmawia, z podaniem powodu:

- obrazu i dźwięku ze splotami (MobileNet, YOLOS, Silero, słuchająca część Whispera) oraz sieci rekurencyjnych,
- sklejania tablic, częściowego i przeplatanego kodowania miejsc (Phi, GPT-NeoX, GPT-J, Cohere), okien (Gemma 3), T5,
- sieci, która zmienia sposób liczenia zależnie od długości wejścia,
- tablic o szerokości 1, na przykład sieci z jedną liczbą na wejściu.

Ograniczenia gotowych programów:

- Jeden przykład naraz i jeden wynik. Nie ma pamięci poprzednich słów, więc pisanie długiego tekstu jest wolne.
- Długości wejścia sprawdzono najwyżej do 600. Dokładna lista jest na górze programu.
- Liczby są zapisane w pełnych 32 bitach, więc plik 8-bitowy rośnie około czterech razy.
- Gdy warstwy łączą się nietypowo (na przykład wynik jest sumą wszystkich warstw), kod jest poprawny, ale rozpisany bez pętli.

## Jak sprawdzano

- **95 przygotowanych modeli**: 71 zamienionych, 24 odmowy.
- **Czterech niezależnych agentów** próbowało narzędzie zepsuć. Znaleźli między innymi ciche różnice, fałszywe opisy i możliwość skasowania cudzego pliku. Usterki poprawiono i powtórzono na nich próby. Zostało kilka zbędnych, ale jasnych odmów.
- **678 nowych losowych modeli** na ostatecznej wersji: 648 zamienionych, 30 odmów. W 2 zamienionych wynik różni się od oryginału, gdy dane na wejściu są sto razy większe niż zwykle. Oryginał ma w nich słabą maskę (−10000), a kod pełną, o czym mówi nagłówek programu. W 1 modelu z samymi malutkimi liczbami obcięcie do zakresu 0–6 zgubiło 0,0000001, czyli więcej, niż pozwala próg. Pozostałe są zgodne.
- Wcześniejsza seria losowa znalazła usterkę w poprawce z tego samego dnia: zwykła maska została uznana za odwróconą i program liczył same zera. Poprawiono to. Teraz jest też odmowa, gdy oryginał daje zawsze ten sam wynik.
- **143 uszkodzone lub dziwne pliki**: zawsze gotowy kod albo odmowa, bez zawieszenia i bez pozostawionych plików.
- **127 programów zepsutych celowo** (na przykład bez maski albo ze złą krzywą): `proby_onnx.py` wykrył wszystkie, a 216 dobrych uznał za zgodne.
- **Recenzje Codexa, Antigravity i niezależnego krytyka** (#1159, #1160, #1163, #1166) znalazły dalsze błędy w samym sprawdzaniu, w tym zaliczanie samych `NaN` jako zgodnych. Są poprawione, a `proby_recenzji.py` pilnuje, żeby nie wróciły.

## Różnice większe niż zwykle

Czasem oryginał jest w jakimś miejscu chwiejny: zmiana ostatniego bitu w trakcie liczenia wyraźnie zmienia wynik.
Takie miejsce rozstrzyga `rozjemca.py`. Wzorcem jest wtedy oryginał policzony w 64 bitach, a kod musi spełnić dwa warunki:

- policzony w 64 bitach daje to samo co wzorzec,
- w zwykłej postaci myli się najwyżej 8 razy bardziej niż sam oryginał w zwykłej postaci.

Gdy nie da się tego policzyć, wynik to „NIEZGODNE”.

Miarą każdej kolumny wyniku jest rozrzut jej wartości w próbach. Błąd mniejszy niż 0,2% tego rozrzutu może zostać niezauważony.

## Czego porównanie nie mówi

Wejścia są losowe. Zgodność na nich nie dowodzi zgodności na prawdziwych danych.
Kod cyfr, w którym celowo obcięto jasność pikseli, przeszedł próby losowe, a na prawdziwych cyfrach wybrał inną klasę 257 razy na 1797.
Dla sieci o stałym rozmiarze wejścia opcja `--dane przyklady.npy` sprawdza własne przykłady. Taki błąd wtedy wychodzi.

## Pliki

| Plik | Co robi |
|---|---|
| `z_onnx.py` | polecenie, porównanie z oryginałem, zapis |
| `graf_onnx.py`, `tlumacz.py` | czyta plik ONNX i rozpoznaje działania |
| `uklad_kodu.py` | układa warstwy, funkcje i nazwy |
| `proby_onnx.py` | `python proby_onnx.py model.onnx folder/nazwa.aim`: powtarza porównanie. Z `--dane` sprawdza własne przykłady, a z `--tekst` następne słowa |
| `rozjemca.py` | rozstrzyga sporne miejsca, z oryginałem w 64 bitach jako wzorcem |
| `proby_recenzji.py` | błędy znalezione przez recenzentów |
| `przyklady-z-onnx/` | gotowe programy. Liczby są tylko przy cyfrach, reszta zajmuje do 2 GB |

Potrzebne są Python, `numpy`, `onnx` i `onnxruntime`. Model 0,5 mld liczb zamienia się w około dwie minuty i wymaga 2 GB miejsca na dysku.
