# Czat o wyjazdach • od pytania do sprawdzonej odpowiedzi

Otwórz [Pracownię w przeglądarce](https://grzegorz2047.pl/aim-language/pracownia.html#czat) albo uruchom `aim chat` w terminalu. W katalogu repozytorium program uruchomisz też przez `python aim.py chat`. Przykładowy [plan podróży](../examples/roadmap10/wyjazdy.tsv) jest fikcyjny. Na telefonie rozmowa znajduje się nad formularzem. Wybranie pliku lub zamknięcie karty usuwa zmiany rozmowy w tej karcie. Przeglądarka przetwarza plan lokalnie.

## 11.0.2 • Godzina czy czas trwania?

```sh
aim chat --ask "Kiedy jedziemy do Torunia?" --ask "Ile jedziemy do Torunia?"
```

Pierwsza odpowiedź podaje **3 lipca o 07:40**. Drugie pytanie wymaga godziny przyjazdu. Nie ma jej w planie, więc czat wstrzymuje odpowiedź. W 11.0.1 obie prośby prowadziły do tego samego pola.

| Co wpisujesz | Jak czat rozpoznaje prośbę |
|---|---|
| Kiedy wyjazd do Gdańska? | Odczytuje termin wyjazdu. |
| A skąd? | Zachowuje temat i pokazuje peron 3. |
| Toruń, jaki hotel? | Podaje nazwę Hostel Nad Wisłą. |
| Jaka cena hotelu w Toruniu? | Informuje o braku ceny. |
| Za ile odjazd do Gdańska? | Wskazuje brak bieżącej daty i godziny. |
| Gdzie i kiedy zbiórka w Krakowie? | Prosi o rozdzielenie pytań. |

Czat rozumie kontrolowany zestaw polskich sformułowań. Zadaj jedno pytanie do 300 znaków. Po odmowie najlepiej podać nazwę miasta ponownie. Alternatywy, zaprzeczenia, nieobsługiwane cechy oraz niejasny kierunek podróży wymagają wyjaśnienia. Te zasady działają również po nauczeniu własnego zwrotu.

## 11.1 • Skąd to wiadomo?

W przeglądarce rozwiń **Dlaczego ten wynik?**. W rozmowie tekstowej wpisz `/dlaczego` po pytaniu, a po uzyskaniu odpowiedzi również `/zrodlo`.

- Pytanie ma określony rodzaj, np. czas, miejsce lub nazwa. Każde słowo ma przypisaną rolę. Widzisz osobno fragment pytania odpowiedzialny za wybór i oryginalną treść z planu.
- Wskazanie w pliku obejmuje wersję źródła, nazwę pola i zakres bajtów UTF-8. Pierwszy bajt ma numer zero. Prawy koniec zakresu nie należy do cytatu. Działa to również dla pliku z BOM i końcami wierszy CRLF. Wersja dotyczy oryginalnych bajtów, więc edycja planu w czasie pracy CLI wymaga jego ponownego otwarcia. W przeglądarce pracujesz na kopii z momentu wczytania.
- Brak danych oznacza się w TSV znakiem `-`. Przykładem jest nocleg w Krakowie. Na pytanie o nieobsługiwane pole czat nie dostarcza cytatu.

W Pythonie formularz i rozmowa korzystają z tego samego odczytu. Formularz nie pobiera zgody na naukę i nie rozpoczyna porównania.

```python
from aim_lang.chat.session import Chat

chat = Chat()
print(chat.form("Toruń", "nocleg"))
print(chat.evidence.export())
chat.ask("Ile jedziemy do Torunia?")
assert chat.evidence is None
print(chat.reading.requested_kind)
print(chat.reading.explain())
```

## 11.2 • Naucz dokładnej frazy

Wpisz **Kiedy zwijamy obóz w Toruniu?**. Program wyróżni „zwijamy obóz” i zapyta, czy chodzi o powrót. W Pracowni wybierz działanie w rozwijanej liście, a następnie znaczenie **powrót**. W terminalu użyj jednej z poniższych ścieżek. Każdą zacznij od ponownego zadania pytania.

| Cel | Kolejne polecenia w `aim chat` | Wynik |
|---|---|---|
| Tylko tym razem | `/tylko powrot` | 6 lipca o 18:05. Brak zapisu lekcji. |
| Zapamiętaj zwrot | `/ucz powrot`, następnie `/przyjmij` | Przejrzyj zmienione wybory, zakres i ważność. Po potwierdzeniu jedno dokładne skojarzenie obejmuje wszystkie wyjazdy. |
| Sprawdź w kopii | `/przyklad powrot`, następnie `/zgoda` i `/kandydat` | Powstaje oddzielny model N+1. Poprzedni model N udziela odpowiedzi. |

W terminalu podczas rozmowy interaktywnej potwierdzaj polecenia kodem wyświetlonym przez AIM. W trybie skryptowym powtarzaj opcję `--send` wyłącznie dla własnych decyzji. Dane z plików lub innych źródeł kieruj do `--ask`, wejścia standardowego albo `Chat.ask()`. Te wejścia nie wykonują poleceń i nie przygotowują lekcji.

Po zaakceptowaniu dokładnej lekcji powtórz pytanie. Potem wpisz **To samo, ale o Gdańsk**. Otrzymasz **15 czerwca o 17:20** i źródło z odpowiedniego wiersza. Pytanie **Kiedy zwiniemy obóz w Toruniu?** wymaga nowego wyboru. **Kiedy zwijamy obóz cena?** jest niejednoznaczne. Same dodatkowe słowa „cena”, „telefon” i „adres” wystarczą, by zatrzymać odczyt.

Zwrot to jeden spójny fragment od jednego do trzech słów, po 2–32 litery po normalizacji. Stosuj pojedyncze odstępy. Wielkość liter i znaki diakrytyczne nie zmieniają znaczenia. Nie używaj nazw miast, słów pomocniczych, zastrzeżonych poleceń ani pól słownika wewnątrz nowej frazy. Jedna lekcja zajmuje jedną z 35 wolnych kolumn. Podgląd pokazuje do trzech przykładowych zmian.

```sh
aim chat --engine onnx --send "Kiedy zwijamy obóz w Toruniu?" --send "/ucz powrot" --send "/przyjmij" --send "Kiedy zwijamy obóz w Toruniu?" --send "To samo, ale o Gdańsk"
```

Domyślnie lekcje znikają na końcu sesji. Aby zachować je w pliku, dodaj w każdym wywołaniu `--profile lato.json --project lato`. Profil zawiera jawne znormalizowane zwroty, etykiety, terminy i zgody. Sprawdź je przez `/pamiec`. Wycofaj konkretną lekcję przez `/zapomnij zwijamy obóz` albo ostatnią przez `/cofnij`. Więcej o [profilach i wygasaniu](pamiec-10.1.md) oraz [eksporcie](wersje-11.md). Przy prywatnym eksporcie wielowyrazowych zwrotów użyj czytnika z obsługą `exact-phrase/1`. Zwykły eksport pozostawia jedynie bazę.

### Jak powstaje podpowiedź

[Odrębny adapter](../aim_lang/chat/reader.py) porównuje trójki znaków z publicznymi przykładami. Tylko cechy przypisane jednej klasie oddają głos. Przy mniej niż trzech głosach zwycięzcy brak wskazania. Remis, sprzeczny typ lub kierunek podróży wykluczają podpowiedź. Widzisz dwa pola, różnicę punktów i numer pierwszej cechy o największym dodatnim wkładzie. Gdy położenie jest jednoznaczne, CLI wskazuje bajty tej cechy. Różnica punktów nie jest prawdopodobieństwem.

Przy `--engine safetensors` i `--engine onnx` działa skompilowany program AIM z `adapter` i `probe`. Kontrola sprawdza jego pięć bajtów względem obliczeń całkowitych. Domyślne `dictionary` używa bezpośrednio obliczeń całkowitych. Pracownia liczy podpowiedź tym samym algorytmem w JavaScript. Dokładne pole na stronie wybiera ONNX w WebAssembly. Podpowiedź nigdy sama nie otwiera pola. Lekcja nie uogólnia się na odmiany słowa.

## 12.0 • Porównaj z kandydatem

Zacznij nową sesję bez wcześniejszej lekcji. Wpisz kolejno w terminalu

```text
Kiedy zwijamy obóz w Toruniu?
/przyklad powrot
/zgoda
/kandydat
/porownaj 3
Kiedy zwijamy obóz w Toruniu?
/ocen powrot
/porownaj
/porownaj stop
```

Przy pierwszym porównaniu N dopyta, N+1 wskaże powrót. Zobaczysz jedynie różnicę pól. Wersja próbna nie podaje daty i nie wykonuje drugiego odczytu źródła w tle. Dla tej dobrowolnej oceny przybędzie jedno trafienie N+1. Ocena na przykładzie użytym w nauce nie mówi jeszcze, jak model poradzi sobie z nowym pytaniem.

W Pracowni wybierz **Wypróbuj w osobnej kopii**, następnie **powrót** i **Zgoda na próbę**. Kopia powstaje od razu. Dopiero przycisk **Porównaj z kandydatem** włącza analizę kolejnych pytań. Przeglądarka utrzymuje jedną taką próbę. Przygotowanie nowej zastępuje starą. **Usuń kopię** usuwa próbę, a wiadomości pozostają widoczne w rozmowie. Na telefonie kontrolki próby są pod rozmową.

- Ustaw limit od 0 do 20 dodatkowych pytań o ocenę. Zero pozwala zobaczyć różnice bez prośby o ocenę. Przy dodatnim limicie jedno pytanie jest początkowo zarezerwowane na losową kontrolę przy zgodnych wyborach. Szansa wynosi 1 na 10 dla każdego zgodnego wyniku, dopóki dostępny jest budżet. Rozbieżności korzystają z pozostałego limitu.
- Możesz wybrać pole, `/ocen brak` albo `/pomin`. Każde zadane pytanie zużywa jeden punkt budżetu. Niezależnie od limitu nadal obowiązują wszystkie odmowy i prośby o niezbędne wyjaśnienia. Ocenianie nie modyfikuje wag.
- W CLI porównanie obejmuje bezpośrednie pytania operatora. Wyłączone są `--ask`, `Chat.ask()`, formularz, polecenia, pytania zablokowane i przypadki bez ustalonego wyjazdu. `/porownaj stop` usuwa liczniki. `/nowa` kończy porównywanie i usuwa temat. Wycofanie zgody przez `/wycofaj ID` unieważnia kandydata.
- Porównanie trwa tylko w bieżącej sesji. W profilu nie zapisuje się pytań kontrolnych ani ocen. Dostęp do pliku profilu oraz ekran i historię swojego terminala warto chronić. Automatyczny awans ogólny pozostaje wyłączony. [Wyniki na fikcyjnych danych](proba-fraz-12.md) nie zastępują [badania z ludźmi](proba-11.md).

## Jak sprawdzić

```sh
python -m unittest tests.test_chat12 tests.test_memory101 tests.test_memory102 tests.test_memory110 tests.test_memory_forget tests.test_hard_cases tests.test_roadmap12_probe
```

[Testy](../tests/test_chat12.py) obejmują 8 typów próśb × 29 słów × 2 warianty tematu × 3 wykonawców, wszystkie 24 wymagane odmowy, pełną zgodność wyjaśnień, błędne zgody, pliki po zmianie, przywrócenie zwrotu i limity kontroli. [Testy strony](../site/check-pracownia.mjs) sprawdzają oba silniki przeglądarek, także po odłączeniu sieci. Po zbudowaniu strony uruchom `npm run test:pracownia` w katalogu `site`.
