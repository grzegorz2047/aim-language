# Plan historyczny AIM 9.0 • Lokalny model językowy do poprawiania tekstu

[Plan 8.0](plan-8.0.md) · [Działający Ogonek](laboratorium-7.md) · [Próba 2000 zdań](proba-ogonka.md)

**Cel użytkownika** — wklej notatkę bez polskich znaków. Model proponuje, co zmienić, zaznacza miejsce w oryginale i pokazuje alternatywy. Ty decydujesz. Po zatwierdzeniu tekstu możesz wyodrębnić listę zadań, zachować zdania źródłowe i wyeksportować Markdown. Osobno możesz zezwolić na dopasowanie modelu do wskazanych przykładów. Otwórz poprzedni model, jeżeli nowy działa gorzej.

[AIM 9.0](aim-9.0.md) udostępnia stabilne CLI, eksperymentalny edytor i eksperymentalną sieć. [Próba z udziałem użytkowników](proba-uzytkownikow.md) wymaga jeszcze wyników. Poniższe założenia spisano przed realizacją. Antigravity zaproponował lokalne douczanie, przetwarzanie wielu wierszy i kontrolę zmian wag. Claude zalecił zamrożenie niezależnej próby, mocne porównanie ze słownikiem i oddzielenie poprawności reguł od jakości językowej. Proponujemy zacząć od wyboru pisowni na podstawie sąsiednich wyrazów. To zadanie można sprawdzić słowo po słowie.

## Dlaczego potrzebny jest kontekst

Wpisz kolejno w [Ogonku](../examples/lab7/ogonek.py) dwa zdania.

```text
Za domem rosnie sad jabloniowy.
W tej sprawie orzekl sad okregowy.
```

W pierwszym zdaniu oczekujemy **sad**, w drugim **sąd**. Obecny model dostaje w obu przypadkach te same znaki i granice słowa. Żadna zmiana jego wag nie pozwoli odróżnić tych dwóch wystąpień. W [12 parach diagnostycznych](../examples/roadmap/kontekst.py) mamy także „lek / lęk”, „paczki / pączki”, „zadanie / żądanie” i „część / cześć”.

```sh
python examples/roadmap/kontekst.py
python examples/lab7/ogonek.py examples/lab7/list.txt --stdout
python -m unittest tests.test_roadmap_89
```

Sama sieć trafiła 11 z 24 słów. Edytor z wyjątkami trafił 12 z 24. Oba rozwiązania mają **0 z 12 całych par**. Skrypt usuwa nawiasy oznaczające słowo przed uruchomieniem programu. Pary są jawne i służą do wykrywania błędów. Nie użyjemy ich do szacowania skuteczności rynkowej.

W [niezależnej próbie 2000 zdań](proba-ogonka.md) edytor odzyskał 64,04% wyrazów z brakami, lecz zmienił 12,76% wyrazów, które nie wymagały poprawki. Dla słownika te odsetki wyniosły 27,23% oraz 0,58%. W pierwszej kolejności ograniczamy szkodliwe poprawki. Potem zwiększamy pokrycie.

## Najpierw sprawdź, czy jest z czego wybierać

Claude zaproponował rozdzielenie dwóch problemów. Czy poprawna forma w ogóle trafia na listę kandydatów? Jeśli tak, czy model umie ją wybrać? W [drugiej próbie](proba-ogonka.md) powiększony słownik zwrócił trafną formę w 2842 przypadkach. Miał poprawny wariant dla 2937 z 4548 wyrazów z brakami. Nawet doskonały wybór spośród tych form dałby najwyżej 95 dodatkowych trafień, czyli 2,09 pp. Dlatego osobno mierzymy poszerzenie słownika, propozycje dla słów spoza słownika i wybór kontekstowy przy ustalonej liście.

## Co będzie robił model

1. **Znajdź miejsce.** Profil tekstowy z etapu 8.1 przygotuje ograniczone okno wyrazów, długość i zakres bajtów w oryginalnym UTF-8. Zachowaj oryginalną wersję poza znormalizowanym widokiem. Wyłącz adresy, fragmenty kodu i już wpisane polskie znaki z automatycznych zmian.
2. **Przygotuj warianty.** Zawsze dołącz oryginał. Dodaj dozwolone warianty słownika oraz podpowiedzi modelu znakowego Lab 07. Osobno policz, kiedy poprawnej formy zabrakło już na liście propozycji.
3. **Oceń otoczenie.** Zacznij od modelu n-gramowego ze słowami po obu stronach. Porównaj z małą siecią z uczonymi reprezentacjami słów lub fragmentów oraz warstwą łączącą ich kontekst. Mierz wartość dodaną względem identycznej listy kandydatów. Większy model eksperymentalny dopuść dopiero po porównaniu jakości, opóźnienia i pamięci.
4. **Sprawdź każdą zmianę.** Niezmienna reguła może tylko dodać dozwolony znak w obrębie wskazanego słowa. Sprawdza też wielkość liter, granice UTF-8 i brak nakładania się poprawek. Wynik to KEEP, SUGGEST albo REVIEW. Przy remisie, niepewności lub braku poprawnego wariantu oryginał zostaje na miejscu.
5. **Pokaż, co się stało.** Edytor pokazuje zaznaczony fragment, proponowany zamiennik, inne warianty i powód odmowy. Lista zadań może korzystać wyłącznie z zaakceptowanego tekstu. Kliknięcie zadania ma otwierać zdanie, z którego pochodzi.

Przykład oczekiwanego zachowania na granicy języka i aplikacji, w roboczej notacji. Tej składni nie przyjmuje kompilator 7.0.

```text
window context = words(left=2, focus=1, right=2)
propose spelling from candidates(original, dictionary, marks) limit 8
rank by language(context, spelling)
check same_letters(original, spelling) && editable(span)
when uncertain => review(original, alternatives)
return edit(span, original, spelling)
```

Dla `W tej sprawie orzekl sad okregowy.` słowo `sad` zajmuje bajty od 21 do 23 włącznie, czyli zakres `[21,24)`. Po wcześniejszej zmianie `orzekl` na `orzekł` zakres w zmienionym tekście byłby inny. Wszystkie poprawki odnoszą się do jednego, niezmienionego oryginału. Po ręcznej edycji trzeba ponownie sprawdzić zgodność tego fragmentu. Wynik `SUGGEST` daje podpowiedź do zatwierdzenia.

## Etapy, instrukcje i testy

Każdy etap zawiera krótki samouczek z danymi wejściowymi, spodziewaną odpowiedzią i przykładem odmowy. Test regresji musi działać na syntetycznych lub dołączonych danych bez wysyłania tekstu do usługi.

| Etap | Co udostępnimy | Próba odbiorowa |
|---|---|---|
| 8.1 | Wspólny profil polskiego tekstu, przeniesienie 16 cech notatek i podział danych | Na ręcznie opisanych przykładach sprawdź alfabet, granice cyfr i odstępy. Milion prób porównawczych Python, JS i kodu natywnego w wydaniu, krótka seria na każdy commit. Zero różnic w zadeklarowanym profilu. Zamrożenie sposobu liczenia, progów i rozłącznych grup przed treningiem. Usunięcie powtórzeń i bliskich wariantów. Trzy osobne profile obejmą czysty tekst, częściowe braki (30–50%) i brak wszystkich znaków diakrytycznych. Test powtórnego użycia tekstu z kontroli w uczeniu ma zatrzymać trening. |
| 8.2 | Okna wyrazów, indeksy słownika i pozycje w oryginalnym tekście | Sprawdzenie obu krańców zdania, nieznanych słów, emoji, znaków łączonych, pustki i przejścia przez granicę partii. Brak przenoszenia kontekstu między dokumentami. |
| 8.3 | Duży słownik form na otwartej licencji, raport pokrycia, potem ranking n-gramowy | Oryginał zawsze dostępny, najwyżej 8 różnych propozycji, stabilna kolejność przy remisie. Pokaż brakujące hasła, brak poprawnego wariantu i błędy wyboru. Raportuj szkody osobno dla wyrazów nieznanych, widzianych raz i częstszych. |
| 8.4 | Mały model językowy z otwartymi wagami, uczeniem i eksportem | Porównanie ze słownikiem, n-gramami, Ogonkiem i wersją bez sąsiednich słów. Jawne pary oraz osobna, nieznana próba. Zgodność całkowitych rankingów i decyzji ONNX, SafeTensors i WWW. |
| 8.5 | Zmiany do zatwierdzenia, próg i jawna odmowa | Testy losowych, zerowych i skrajnych wag. Każdy wariant naruszający chroniony zakres jest odrzucany. Przy KEEP i REVIEW aplikacja zachowuje oryginalne bajty. Odrzuć nakładające się i nieaktualne zmiany. |
| 8.6 | Lokalne poprawianie modelu z osobnym przyciskiem „Użyj do nauki” | Zmiana tekstu nie włącza treningu. Użytkownik może obejrzeć i wycofać przykłady. 10–30 poprawek wystarcza do demonstracji procedury. Przy braku niezależnej walidacji nie proponuj podmiany modelu. |
| 8.7 | Raport przed i po, lista dozwolonych zmian wag i cofanie wersji | Kontrola kształtów i zakresów, stała wersja reguł, podmiana słownika lub niezgodny graf blokują eksport. Wstrzyknięty unikalny tekst testowy nie pojawia się jawnie w wagach, metadanych i raporcie domyślnym. Przywrócenie poprzedniej wersji odtwarza jej wyniki. |
| 8.8 | Obsługa wielu notatek lokalnie i kolejka „Do sprawdzenia” | 10 000 wierszy TXT/CSV, postęp, anulowanie, wznowienie bez zgubionych i podwójnych wierszy. Sprawdzenie, że kolejność dokumentów nie zmienia sugestii. Pomiar ograniczenia pamięci i p95. |
| 8.9 | Aplikacja od wklejenia tekstu po listę zadań i porównanie z dotychczasową metodą | Badanie na nowych zadaniach z udziałem użytkowników, zrównoważona kolejność. Liczymy czas do zaakceptowanej listy, cofnięte poprawki, przeoczone zadania i fałszywe obietnice przy przeczeniach. Oddzielny pomiar bez dostępu do sieci. |
| 9.0 | Wydanie, przykładowy model, generator raportu i poradnik migracji | Trening lub import zaakceptowanego zestawu → audyt → eksport → uruchomienie na czystym urządzeniu → powrót do poprzedniego modelu. Odtworzenie testów od 5.0 do 8.0 oraz niezależny przegląd. |

## Jak zdecydujemy, co włączyć domyślnie

Proponowane kryteria ustalamy przed następnym pomiarem. Wyniki dzisiejszego Ogonka służą do zaplanowania prób.

- **Jakość.** Końcowa próba nie będzie pochodzić z użytego już `pl_lfg-ud-train.conllu`. Obok małego słownika treningowego porównamy duży, jawnie wskazany słownik polszczyzny z opisem pochodzenia i wersji. Odkładamy co najmniej 2000 zdań spoza materiału autorów, w tym przynajmniej 500 z docelowego zastosowania. Przed strojeniem zapisujemy identyfikatory podziału, hipotezy i reguły decyzji. Na danych pilotażowych oszacujemy wymaganą liczebność przy mocy 80% i poziomie istotności 5%. W razie potrzeby powiększymy próbę przed jej otwarciem. W obu profilach z brakami porównujemy odsetek poprawnie odtworzonych słów z najlepszą prostszą metodą spełniającą limit szkód, wybraną na walidacji. Dla całej próby dolna granica 95-procentowego przedziału różnicy z losowaniem dokumentów musi przekraczać zero. W podgrupie docelowej wymagamy co najmniej takiego samego wyniku punktowego jak u konkurenta. Jeżeli dolna granica w podgrupie jest niższa niż −2 pp, nie ogłaszamy rozstrzygnięcia. Porównujemy pierwszy proponowany wariant przed poprawkami człowieka. Odmowa przy brakującym znaku liczy się jako nieodzyskane słowo.
- **Szkodliwe zmiany.** Dla SUGGEST odsetek niepotrzebnych podpowiedzi na poprawnych słowach nie może przekroczyć wyniku wybranego wcześniej słownika odniesienia ani 1% w żadnym z trzech profili. Liczymy także szkodliwe warianty umieszczone w kolejce REVIEW i obciążenie człowieka jej przeglądem. Automatycznych podmian bez zgody ma być zero. W obu próbach z brakami liczba całkowicie poprawnych zdań nie może spaść względem słownika. [Próba 40%](proba-ogonka.md) pokazała, że lepszy wynik dla pojedynczych słów może oznaczać gorszy tekst.
- **Znaczenie kontekstu.** Zmianę o co najmniej 5 pp mierzymy wyłącznie na odłożonych wystąpieniach wieloznacznych z poprawną formą wśród kandydatów, względem najlepszej metody bez kontekstu i przy tej samej liście. Wymagamy także dodatniej dolnej granicy przedziału dla tej różnicy. Wstępny cel 10 z 12 publicznych par to test regresji. Do decyzji o wydaniu używamy wyłącznie nowych przykładów. Jeśli n-gramy wystarczą, bardziej rozbudowana sieć pozostanie opcją laboratoryjną.
- **Personalizacja.** Porównujemy wersje na niezależnych dokumentach. Nie włączamy aktualizacji, gdy pogarsza globalną jakość, łamie reguły lub obniża trafność którejkolwiek mierzonej kategorii o ponad 5 pp. Przy mniej niż 100 niezależnych przykładach danej kategorii lub niewystarczającej mocy pokazujemy liczby i brak rozstrzygnięcia dla tej kategorii. Wyboru dokonuje użytkownik. Końcowy zestaw pozostaje zamknięty do oceny wydania. Nie stroimy na nim kolejnych wersji.
- **Prywatność.** Lokalne uczenie jest opcjonalne. Raport przenośny zawiera liczby i wersje. Cytaty i dane treningowe są oddzielnym, świadomym eksportem. Test niewystępowania jawnych fragmentów nie daje gwarancji anonimowości wyuczonych wag.
- **Wydajność.** Zachowujemy [porównanie z C](laboratorium-7-pomiar.md) na tych samych wejściach i przy tych samych możliwościach przygotowania tablic. Osobno sprawdzamy pełny czas od tekstu do gotowych propozycji. Eksperymentalne łączenie odczytu wektorów, sumowania i klasyfikacji wymaga identycznych wyników i lepszego p95 po uwzględnieniu pamięci. Przenośny wariant pozostaje dostępny.

Jeśli model nie spełni warunków, domyślny będzie prostszy sprawdzony wariant. Surowe wyniki i przykłady pomyłek pozostaną dostępne w Lab. Nie uznamy samej skuteczności na zbiorze autora za wynik wdrożeniowy.
