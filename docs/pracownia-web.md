# Pracownia AIM w przeglądarce

[**Pauza** · montaż WAV](https://grzegorz2047.pl/aim-language/pracownia.html#pauza) · [**Dublety** · porównanie zdjęć](https://grzegorz2047.pl/aim-language/pracownia.html#dublety) · [**Czat** · pytania o wyjazd](https://grzegorz2047.pl/aim-language/pracownia.html#czat)

Każde narzędzie od razu pokazuje działający przykład. Przy pierwszym otwarciu widoku strona pobiera jego model, przykład i potrzebne składniki z tej samej witryny. Pracuje w karcie przez ONNX Runtime Web i WebAssembly. Możesz otworzyć trzy zakładki narzędzi, a następnie odłączyć sieć i dalej pracować w tej karcie. Aby ponownie otworzyć aplikacje bez sieci, wybierz wcześniej **Pobierz offline** w [katalogu programów](katalog.md).

Zdjęcia, WAV, plan i rozmowa pozostają na urządzeniu. Strona nie przesyła ich do serwera i nie zapisuje ich w pamięci trwałej witryny. Po zmianie narzędzia możesz wrócić do pracy. Przed zamknięciem lub odświeżeniem karty pobierz potrzebne wyniki. Pobrane kopie pozostaną na dysku. Łącze obok nazwy narzędzia udostępnia oryginalny plik ONNX.

## Pauza

1. Na przykładzie słychać syntetyczny szum zamiast głosu. Przy domyślnych ustawieniach dwie pauzy skracają się do pół sekundy każda. Nagranie trwa po montażu 7,32 s zamiast 10 s. Odznacz pierwsze cięcie, aby uzyskać 9 s.
2. Wybierz **Otwórz WAV…** i wskaż klasyczny WAV PCM 16-bitowy, mono lub stereo, 8 000–65 535 Hz, do 60 s i 16 MiB. Przy pliku 24-bitowym wyeksportuj w edytorze dźwięku osobną kopię WAV PCM 16-bitową i wczytaj ją tutaj. **Minimum** określa, od jakiej długości wolno skracać. **Zostaw** określa łączny zachowany czas przerwy. Ustaw też zakres, na przykład tylko środek.
3. Po zmianie ustawień kliknij **Przelicz cięcia**. Analiza ponownie zaznaczy wszystkie propozycje. Złote odcinki na wykresie odpowiadają fragmentom do wycięcia. Porównaj oryginał z wynikiem w obu odtwarzaczach.
4. Jeśli przez szum lista jest pusta, spróbuj progu bliżej zera, np. −42 zamiast −48 dBFS. Sprawdź ciche głoski przed zapisaniem. Wskazówka jest warunkowa, a program nie zmienia progu automatycznie.
5. **Pobierz WAV** zapisuje kopię po cięciach. **Etykiety Audacity** zapisują w TXT obszary do usunięcia na osi czasu oryginału. W Audacity wczytaj oryginał i zaimportuj etykiety. Używamy [standardowego formatu regionów](https://manual.audacityteam.org/man/importing_and_exporting_labels.html).

JavaScript wyznacza ciągłe fragmenty poniżej progu z uwzględnieniem obu kanałów. [Program AIM](../examples/lab9/gap.aim) decyduje o skróceniu i zwraca liczbę pozostawionych ramek PCM po obu stronach. Pozostałe próbki są kopiowane bez zmiany amplitudy. Wynik ma nowy nagłówek WAV bez metadanych. Szum ponad progiem może podzielić przerwę. Narzędzie nie rozpoznaje mowy ani nie synchronizuje napisów i obrazu. Do dłuższych nagrań służy [Pauza na komputerze](laboratorium-9.md).

## Dublety

1. W przykładzie poszukaj małego znaku w prawym górnym rogu zdjęcia B. Kliknij go, aby trzykrotnie powiększyć ten sam punkt w obu kadrach. Następne kliknięcie obrazu przywraca pełny widok. Klikanie pustych marginesów nie zmienia powiększenia. Możesz też wybrać **Mapa różnic ×4**. Przy różnych proporcjach zdjęć mapa ostrzega, że dopasowanie kadru A do rozmiaru B może uwydatnić różnice.
2. Przyciskami **Otwórz A…** i **Otwórz B…** wczytaj dwa pliki PNG lub JPEG. Każdy może mieć do 16 MiB, 16 megapikseli i 16 384 pikseli na bok. Po każdej zmianie zdjęcia wynik aktualizuje się i zeruje poprzednią ocenę.
3. Sprawdź różnice, wybierz własną ocenę i kliknij **Pobierz raport**. Plik JSON zawiera nazwy, rozmiary obrazów w pikselach, ocenę modelu, miary różnic i Twój wybór. Nie zawiera zdjęć. Wczytywanie raportów nie jest dostępne w tym widoku.

[Model AIM](../examples/lab8/pairs.aim) porównuje 128 cech z miniatur 8 × 8. Dodatkowa kontrola na siatce 32 × 32 mierzy rozbieżności po uwzględnieniu stałej zmiany koloru. Mapa rozjaśnia bezwzględne różnice kolorów czterokrotnie. Zgodne miniatury nie dowodzą identyczności oryginałów. Przeglądarka dekoduje zdjęcia, podkłada biel pod przezroczystość i ogranicza dłuższy bok do 2200 px. Dekodowanie, zmiana rozmiaru i profile barw mogą wpływać na wynik. Więcej niż dwa zdjęcia porównasz w [desktopowych Dubletach](laboratorium-8.md).

## Czat o wyjazdach

Zapytaj **Kiedy wyjazd do Gdańska?** Otrzymasz odpowiedź z planu, wraz z nazwą pliku, numerem wiersza i polem. Kolejne **A skąd?** korzysta z ostatniego tematu. Wersja przeglądarkowa rozpoznaje też **Czy jest nocleg w Toruniu?** oraz **Kiedy wracamy do domu z Gdańska?** Początkowe „czy” wprowadza pytanie. Alternatywy z „czy” lub „albo”, zaprzeczenia i kilka miejsc naraz wymagają doprecyzowania.

1. Wpisz **Kiedy zawijamy?** przy wybranym wyjeździe.
2. Wybierz **powrót** lub wpisz `/ucz powrot`. Model przygotuje wersję próbną. Zwykłe pytanie przed zatwierdzeniem odrzuci propozycję.
3. Kliknij **Przyjmij zmianę** lub wpisz `/przyjmij`. Teraz pytanie **Kiedy zawijamy z Torunia?** zwróci termin powrotu do domu. Słowo działa dla wszystkich wyjazdów.
4. `/cofnij` przywraca poprzednią wersję. `/zapomnij zawijamy` usuwa to jedno skojarzenie i zachowuje pozostałe. Wiadomości pozostają widoczne. **Nowy temat** usuwa bieżący temat i oczekującą propozycję. `/stan` pokazuje aktywne słowa, a `/pomoc` polecenia.

Do własnej rozmowy pobierz i uzupełnij [wzór TSV](../examples/roadmap10/wyjazdy.tsv). Zachowaj nagłówek i sześć kolumn oddzielonych tabulatorami. Zapisz plik w UTF-8. Podaj 1–32 wyjazdy, do 64 KiB. Każda nazwa i odmiana to pojedyncze unikalne słowo. Odmiany oddzielaj znakiem `|`, braki oznaczaj `-`. Wybierz **Otwórz plan TSV…**. Poprawnie wczytany nowy plan zeruje rozmowę i naukę.

Podstawą jest [pytanie.aim](../examples/roadmap10/pytanie.aim) i kolejność cech z [roadmap10](../examples/roadmap10/learner.py). JavaScript normalizuje słowa, prowadzi temat i odczytuje odpowiedni wiersz. Graf klasyfikuje pytanie do jednej z czterech kategorii lub odmawia. Dla nowego słowa przeglądarka kopiuje ONNX, zajmuje jedną z 35 wolnych kolumn i wykonuje aktualizację perceptronu. Waga klasy odmowy spada o jeden, wybranej klasy rośnie o jeden. Poprzednie kolumny pozostają bez zmian. Każda wersja przechodzi 64 próby pojedynczych cech i 5 prób odmowy. W przeglądarce weryfikowany jest ONNX. Wersja desktopowa sprawdza dodatkowo SafeTensors. Zmiany dotyczą tylko bieżącej sesji i nie trafiają do pliku pobieranego z nagłówka.

## Sprawdzenie techniczne

Po instalacji zależności projektu i przeglądarek Playwright oraz zbudowaniu Pages oba testy uruchom z katalogu `site`.

```sh
node check-pracownia.mjs
node check-pracownia.mjs --firefox
```

Test korzysta z plików `dist/site` przez przechwytywanie żądań w Playwright. Nie uruchamia serwera HTTP. Po wczytaniu trzech narzędzi blokuje dalsze pobieranie zasobów. Sprawdza własne WAV, PNG i TSV, pobrane kopie, błędne wejścia, układ mobilny, zgodność cech obrazu z Pythonem, scenariusz czatu z wersji desktopowej, aktywację, cofanie, zapominanie i reset po ponownym otwarciu. Porównuje bajty PCM bez odtwarzania dźwięku na głośnikach. W trakcie pracy nad źródłami można dodać `--source`, aby użyć plików `site/pracownia*` przy niezmienionych modelach i bibliotekach z katalogu wynikowego.
