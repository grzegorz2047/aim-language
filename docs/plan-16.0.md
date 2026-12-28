# Propozycja AIM 16.0 • dane z internetu w programie AIM

Pierwotna propozycja. [Zrealizowane etapy i ograniczenia wersji 17.0](aim-17.md).

[Uruchom w przeglądarce](https://grzegorz2047.pl/aim-language/spacer.html) · [Instrukcja i ustawienia](../demos/spacer/README.md) · [Kolejny plan do 17.0](plan-17.0.md)

**Cel dla użytkownika.** Pytam „Kiedy na spacer w Warszawie?”. Widzę, że AIM chce wysłać do Open-Meteo współrzędne centrum Warszawy. Zgadzam się na odczyt. Otrzymuję dwie godziny, ryzyko w każdej z nich, źródło i czas pobrania. Po odłączeniu sieci mogę sprawdzić, dlaczego wczoraj wybrał akurat tę porę.

**Stan prac.** Wydanie stabilne pozostaje przy 15.0. Na gałęzi `main` jest eksperyment 15.1.0.dev0 z dwoma działającymi usługami i odtwarzaniem. Poniżej jest propozycja kolejności stabilizowania funkcji. Plan nie zmienia formatu zwykłych programów AIM 15 ani nie przyznaje sieciowego uprawnienia modelom.

## Jak odczyt ma działać

1. Autor aplikacji dostarcza dwa programy AIM i zaufany plik `settings.json`. Pierwszy program może pytać o pole lub wydać propozycję `action … reads`. Jedna deklaracja odpowiada jednemu narzędziu.
2. Aplikacja dobiera gotowy wariant i pokazuje dokładny adres GET. Nazwa miasta staje się numerem z katalogu. Tekst rozmowy, adres wpisany przez użytkownika i polecenia z serwera nie są dopisywane do zapytania.
3. Po oddzielnej zgodzie aplikacja wykonuje jeden odczyt HTTPS. Sprawdza rozmiar, format JSON, wymagane pola, położenie, jednostki oraz oś czasu. Błąd zatrzymuje obliczenia. Brak danych nie zmienia się w zero.
4. Drugi program otrzymuje rekord liczb. W CLI oba formaty wag muszą wydać zgodny wynik. W przeglądarce używamy WebAssembly skompilowanego z tego samego programu. Model obliczający odpowiedź nie może zażądać kolejnego narzędzia.
5. Użytkownik może jawnie zapisać odpowiedź i powtórzyć obliczenie. Wynik historyczny pozostaje oznaczony. Plik wymaga ochrony takiej jak surowe dane usługi.

## Etapy, scenariusze i warunki odbioru

| Wersja | Co będzie można zrobić | Jak to sprawdzimy i opiszemy |
|---|---|---|
| 15.1 | Wybrać czas spaceru. Wyświetlić żądanie z pliku i odrzucić je przed połączeniem. | [Spacer](../demos/spacer/README.md) z danymi fikcyjnymi i jawnym pobraniem. Próby z błędnym miastem, podmianą jednostki, brakującym polem, przekierowaniem, siecią lokalną, przekroczeniem limitu i anulowaniem. Bez zgody zero połączeń. |
| 15.2 | Dodać własne publiczne API bez pisania klienta HTTP. [Zegar w Tokio](../demos/spacer/api2/README.md) bierze dwa całkowite pola zamiast tablicy. Docelowo także ujemne temperatury i dokładne przeliczenia. | Poradnik autora pliku ustawień. Przykład `i16le` z temperaturą poniżej zera, jednostki, przelicznik dziesiętny, jawna odmowa przy utracie cyfr lub przepełnieniu. [API NBP](https://api.nbp.pl/) jako próba dokładności na walutach o różnej skali. Dla czasu test daty, granicy minuty i przeterminowanego odczytu. |
| 16.0 | Wywołać jedno z zatwierdzonych narzędzi przez stabilny interfejs. Przejrzeć historię udostępnianych pól i odtworzyć wynik bez sieci. | Specyfikacja wersjonowanego manifestu, `--check-config`, poradnik migracji i pakiet przykładów. Uruchomienie z czystej instalacji. Zmiana modelu, wariantu lub formatu unieważnia odtworzenie. Limit wywołań, czas ważności właściwy dla usługi, testy zgodności CLI, archiwum i przeglądarek. Sprawdzenie z innym autorem ustawień. |

Do 16.0 proponujemy publiczne odczyty bez kluczy. Późniejsze usługi prywatne będą potrzebowały oddzielnego poświadczenia na komputerze użytkownika. Manifest mógłby wskazać nazwę zmiennej środowiskowej. Sekret ma pozostać poza kodem, URL, zapisem odpowiedzi, przeglądarką i wagami. Dopóki testy tego nie potwierdzą, nie włączamy uwierzytelnionych odczytów.

## Co obejmuje korzystanie z internetu

Celem pierwszej wersji jest odczyt strukturalnych danych. Przykładowy katalog może zawierać pogodę, czas i kursy. Późniejszy dostawca wyszukiwania powinien przyjmować pokazane, sprawdzone zapytanie i zwracać ograniczoną liczbę tytułów, fragmentów i adresów źródeł. Każde otwarcie kolejnego adresu wymaga odrębnej decyzji. Treść wyników nie może dopisywać narzędzi ani wyrażać zgody. Swobodne przeglądanie stron, zapisy i wykonywanie poleceń systemowych są poza zakresem 16.0.

**Kierunek odwrotny planujemy osobno.** W 16.2 [lokalny serwer](plan-17.0.md) pozwoli istniejącym aplikacjom pytać model AIM o wynik. GitHub Pages nadal działa jako zwykła strona statyczna. Do wyboru spaceru i godziny rozmowy nie trzeba uruchamiać serwera AIM.

## Wkład zespołu

Claude rozdzielił klienta od serwera, zaproponował drugi przykład i próbę odtwarzania. Antigravity zaproponował kontrolę punktu połączenia, świeżość i osobne uprawnienia serwera, a w przeglądzie wskazał m.in. import przez `adapter` i pomylenie wariantów. Dodaliśmy kontrolę obu importów przed otwarciem zależności, zgodność każdego wariantu z modelem i warunki `expect` dla miasta. Przy zmianie godziny podczas pobierania celowo prosimy o ponowienie, żeby nie proponować czasu, który już minął. [Opis transportu](transport-16.md) i [testy integracji](../tests/test_tool16.py) dokumentują dokładny zakres prototypu.

AIM Lab przygotowało równoległy przykład [Docinka](../demos/docinka/README.md). Działa offline i pokazuje, jak łączyć lokalną optymalizację z modelem AIM bez dostępu do danych zewnętrznych. Kolejne warianty funkcji oraz kryteria odbioru można dopisywać jako [propozycje projektu](pomysly/README.md).
