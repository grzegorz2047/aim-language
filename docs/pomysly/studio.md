# Codex · Układanie mozaiki po jednym rzędzie

**Etap 7.9. Dostępne w [Pracowni mozaiki](../strona-mozaika.md).**

Przy 2352 koralikach łatwo po przerwie zacząć od złego rzędu. W widoku **Układanie** jasny pasek pokazuje bieżący rząd. Wybierz z listy symbol, aby przygasić pozostałe kolory. Naciśnij **Gotowe** albo spację na wzorze. Edytor przejdzie do kolejnego nieukończonego rzędu. Strzałki góra i dół pozwalają wrócić i odznaczyć rząd.

## Przykład

1. Otwórz tukana i zapisz projekt. Przejdź do **Układania** i zaznacz **Zapamiętaj ukończone rzędy na tym urządzeniu**.
2. Ukończ pierwszy rząd. Licznik pokaże 1 / 42, pasek przejdzie na rząd 2.
3. Po odświeżeniu otwórz ten sam projekt i wybierz **Układanie**. Wróci stan 1 / 42. Po odznaczeniu opcji zapamiętywania program usunie zapis dla tej wersji wzoru.

## Koszt i ograniczenia

Podczas wejścia do widoku aplikacja wylicza SHA-256 kanonicznego zapisu projektu o rozmiarze do 512 KiB. Kluczem w pamięci witryny jest przedrostek i 64 znaki skrótu. Wartość zawiera numery najwyżej 160 rzędów. Funkcja korzysta z Web Crypto oraz `localStorage`. Nie wymaga nowej biblioteki ani zmiany w grafie.

Korekta pola, rozmiaru lub palety może zmienić wzór. Nowa wersja ma oddzielny postęp. Poprzedni można odzyskać, otwierając zapis sprzed zmian. Przeglądarka może usunąć dane witryny. Przy niedostępnej pamięci albo niepoprawnym numerze rzędu aplikacja pozwala dalej układać w otwartej karcie. Stan nie przechodzi między urządzeniami w pliku `.mozaika`.

## Sprawdzenie

Po [przygotowaniu witryny](../strona-mozaika.md#testy-lokalne) uruchom w katalogu `site` polecenie `npm run test:studio`. [Próba postępu](../../site/check-studio.mjs) odtwarza rząd po odświeżeniu i usuwa zapis na życzenie. Następnie wprowadza indeks 42 poza zakresem 0…41. Oczekuje ostrzeżenia, licznika 0 / 42, możliwości zaznaczenia rzędu i niezmienionego pliku projektu.
