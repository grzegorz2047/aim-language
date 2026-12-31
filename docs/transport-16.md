# AIM 16 • Odczyt publicznego JSON

[Transport](../aim_lang/tools/transport.py) służy wyłącznie do odczytu publicznych danych. Korzysta z biblioteki standardowej Pythona. Model AIM dostarcza aplikacji propozycję. Aplikacja odpowiada za wybór adresu z kontrolowanego katalogu, zgodę użytkownika, prezentację źródła i sprawdzenie struktury odpowiedzi.

```python
from aim_lang.tools.transport import validate_url, fetch

url = "https://api.open-meteo.com/v1/forecast?latitude=52.23&longitude=21.01&current=temperature_2m"
validate_url(url)  # lokalna kontrola składni, bez połączenia
# Dopiero po świadomej decyzji o wysłaniu tego zapytania
data = fetch(url, timeout=10.0, max_bytes=65536)
```

`data` zawiera oryginalne bajty JSON. Źródłem przykładowego zapytania jest [Open-Meteo](https://open-meteo.com/) • [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Każde wywołanie `fetch` nawiązuje nowe połączenie. Nie ma pamięci podręcznej, automatycznych przekierowań ani ponowienia wysłanego żądania. Błąd kończy się `ValueError`. Przyczyna może dotyczyć adresu, czasu, sieci, TLS, statusu lub danych.

## Jak przebiega odczyt

1. `validate_url` sprawdza składnię HTTPS, nazwę DNS, port 443, brak fragmentu i danych logowania. Wymaga ASCII oraz maksymalnie 8192 znaków. Parametry koduj przez `urllib.parse.urlencode`. Adresy IP i nazwy jednoczłonowe są zabronione.
2. `fetch` powtarza kontrolę i raz rozwiązuje nazwę. Wszystkie zwrócone adresy muszą przejść sprawdzenie publicznego adresu jednostkowego. Nawet jeden adres lokalny lub prywatny zatrzymuje całość. Transport próbuje połączenia TCP z najwyżej ośmioma różnymi zatwierdzonymi adresami numerycznymi. Zmiana adresu jest możliwa tylko po błędzie połączenia TCP, przed wysłaniem GET.
3. TLS używa oryginalnej nazwy DNS do SNI i weryfikacji certyfikatu przy użyciu domyślnych zaufanych certyfikatów systemu. Gniazdo łączy się bezpośrednio z wybranym adresem. Transport pomija proxy ze środowiska i nie pobiera haseł, ciasteczek ani tokenów.
4. Wymagany jest status 200 i typ `application/json` albo `application/…+json` w UTF-8. Dopuszczalny jest zwykły odczyt lub `chunked` z pełnymi separatorami CRLF i bez dodatkowych nagłówków po ostatniej porcji. Odpowiedź skompresowana, niejednoznaczne lub wielowierszowe nagłówki albo niepoprawna składnia JSON powodują odmowę. Brak `Content-Length` nie wyłącza limitu.
5. Domyślne limity to 10 s i 65 536 B treści. Dozwolone są dodatni czas do 60 s oraz 1 B–1 MiB. Cały strumień HTTP ma dodatkowy budżet 32 KiB na nagłówki i kodowanie. Odliczanie obejmuje DNS, połączenie, TLS i odczyt, także przy powolnym przesyłaniu kolejnych porcji.

## Ograniczenia

Wymagany jest obiekt albo tablica JSON jako główna wartość odpowiedzi. Samotne liczby lub napisy zostaną odrzucone. Transport sprawdza składnię z zachowaniem oryginalnych bajtów liczb, dzięki czemu [czytnik REST](rest-16.md) może wykonać dokładne przeliczenie dziesiętne. W aplikacji używaj `aim tool`, jeśli potrzebujesz [potwierdzenia, limitu prób, kontroli czasu i historii](historia-16.md). Samo wywołanie `fetch` pomija tę warstwę. Zobacz [spacer](../demos/spacer/README.md) i [warunki niekomercyjnego API Open-Meteo](https://open-meteo.com/en/terms).

Limity i kontrola gniazda opisane tutaj dotyczą klienta Python. Przykład w przeglądarce korzysta z jej mechanizmów sieciowych. Udostępnianie własnych modeli wyłącznie na tym samym komputerze opisano osobno w [instrukcji serwera na 127.0.0.1](serwer-16.md).

Usługa docelowa widzi adres IP klienta, ścieżkę i parametry. Transport odrzuca m.in. popularne nazwy parametrów kluczy i haseł, ale nie rozpoznaje dowolnych danych prywatnych zakodowanych w URL. Nie przekazuj mu sekretów ani pełnej treści rozmów. Uzgadniaj adresy i parametry z użytkownikiem. Kontrola publicznego adresu nie weryfikuje zaufania do usługi, trasy w sieci urządzenia, prawdziwości danych ani ich aktualności.

Limit czasu nie jest gwarancją czasu rzeczywistego. Systemowe rozwiązywanie nazwy może kończyć się w tle po upływie limitu. Taki wątek nie wykonuje GET, a liczba równoległych zapytań DNS jest ograniczona do ośmiu. Ładowania systemowych certyfikatów i analizy gotowego JSON nie da się przerwać w dowolnym miejscu. Walidacja pól, zakresów, jednostek i powtarzających się kluczy należy do czytnika danych aplikacji.

```sh
python -m unittest tests.test_http16
```

Testy podstawiają DNS, gniazda, TLS i zegar. Sprawdzają również odpowiedź o dokładnym rozmiarze granicznym, próbę przekierowania, mieszane odpowiedzi DNS, drugi adres po błędzie TCP i wygasanie wspólnego limitu przy odbiorze pojedynczych bajtów. Nie potrzebują sieci.
