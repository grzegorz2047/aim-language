# Trzy próby samodoskonalenia

[AIM 15.0](../../docs/aim-15.md) · [Przegląd wszystkich decyzji offline](https://grzegorz2047.pl/aim-language/lekcje15.html) · [Trwały profil magazynu](../../docs/ewolucja.md)

Z katalogu repozytorium wykonaj

```sh
python demos/lekcje/pracownia.py
python demos/lekcje/ocena.py --details
python -m unittest tests.test_exercises15
```

## 14.1 • Po użyciu pilota

W [dyskusji Home Assistant](https://community.home-assistant.io/t/adaptive-cover-pro/981620) użytkownicy opisali problemy z rozpoznaniem ręcznego sterowania. Uruchom pierwsze polecenie i obserwuj pozycję rolety. Automat wysyła 80, pilot ustawia 30. Stare potwierdzenie i próba automatu nie zmieniają 30. Dopiero po jawnym wznowieniu automat ustawia 95. To symulator w Pythonie, bez połączenia z roletami.

W projekcie AIM analogiczny test wykonasz przez `aim evolve pause Sklep` i `aim evolve resume Sklep --confirm`. Pojedyncza korekta `correct` nie dopisuje niczego do zbioru uczącego. `propose` wymaga osobnego potwierdzenia.

## 14.2 • Kto wystawił dokument?

W [dyskusji Paperless-ngx](https://github.com/paperless-ngx/paperless-ngx/discussions/12348) pojawił się przypadek wspólnego fragmentu nazwy. W próbie dwie fikcyjne firmy mają słowo GmbH. N0 zna pełne nazwy firm. Słownik dodaje pełne, znormalizowane notatki z 20 [przykładów](train.jsonl). [Kandydat](../../aim_lang/learn/notes.py) szuka par słów pojawiających się przynajmniej trzy razy u jednej firmy i nigdy u drugiej. Pytanie jest poprawnym zachowaniem, gdy kontekst jest niejasny. Ocenę tego, czy pytanie było potrzebne, zapisano przed testem.

Antigravity przygotował [36 prób](antigravity.jsonl), Claude [59 prób](claude.jsonl). To przykłady modeli, bez danych klientów. Oznaczenia i pliki zablokowaliśmy przed poznaniem wyniku. Skrypt sprawdza skróty plików po ujednoliceniu końców wierszy i usuwa powtórki szablonów liczbowych w kolejności nauka, Antigravity, Claude. W tym zestawie nie usunięto żadnej. Zbadaliśmy wszystkie 29 zmian i 66 odpowiedzi wspólnych, bez dobierania korzystnej próbki.

| Wariant | Trafny wybór | Błędny wybór | Pytanie |
|---|---:|---:|---:|
| N0 | 0 | 0 | 95 |
| Słownik 20 wpisów | 0 | 0 | 95 |
| Obserwacja po 20 korektach | 19 | 10 | 66 |

W 56 sytuacjach należało dopytać. Kandydat zadał 46 z tych pytań i 20 zbędnych. Zmniejszył liczbę odmów o 30,5%, ale dodał 10 błędów. **Nie uzyskał zgody na aktywację.** U Claude’a w obu notatkach z jawnym sprostowaniem program dopytał zgodnie z oczekiwaniem. Cztery niezwiązane zaprzeczenia wywołały zbędne pytania. W trzech z czterech notatek z inną rolą firmy wskazał niewłaściwego wystawcę.

W widoku przeglądarkowym wybierz „Błędne propozycje”. Podświetlony cytat pokazuje przesłankę, którą wykorzystała reguła. Ustaw „Wszystkie notatki”, by zobaczyć również odmowy. Gdy kontrahent występuje w kilku rolach, lepiej zapisać osobne pole wystawcy. Nie używaj tych 95 zdań jako świeżego testu kolejnej poprawki. Dwa źródła i celowo trudne przykłady nie dają miarodajnej częstości błędów w codziennej pracy.

Porównanie używa reguły w Pythonie w trybie obserwacji. Nie trenuje Qwena i nie wydaje poleceń. Test 10 000 cytatów sprawdza granice bajtowe UTF-8 w Pythonie i JavaScripcie. Nie dowodzi rozumienia negacji ani związku czasu z zadaniem. Wykonanie czynności z dowolnej notatki pozostaje niedostępne. Użyj [formularza i jednorazowego zatwierdzenia](../../docs/schemat.md).

## 15.0 • Słownik i odwołanie

[Zgłoszenie Handy](https://github.com/cjpais/Handy/issues/2436) opisuje mylenie zwykłych słów z nazwą. Druga połowa `pracownia.py` używa zamkniętego zestawu dwóch par i tymczasowego pliku SQLite. Testuje dopasowanie całego pola. W N1 „mail chimp” daje „Mailchimp”. N2 dodaje „open office”. Zwroty „quand tu”, „qui ont” i tekst w cudzysłowie pozostają takie same. Cofnięcie pierwszej zgody usuwa również drugą podpowiedź. Ponowne otwarcie starej sesji odczytuje aktualne uprawnienia. Skrypt nie łączy się z dyktowaniem.

To ćwiczenia zasad zgody i kontroli jakości. Aby zbudować dwa samodzielne modele, wykonać pełny test i sprawdzić cofnięcie w prawdziwym projekcie AIM, przejdź do [ćwiczenia z paczkami](../../docs/ewolucja.md).
