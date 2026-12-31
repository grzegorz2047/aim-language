# Kandydat N+1 • 10.2

**Czy drugi wariant rozpozna nowe słowo, a dotychczasowe pytania nadal obsłuży poprawnie?** Polecenie `/kandydat` sprawdza to lokalnie na kopii wag. N nadal obsługuje zwykłe pytania. W tej wersji eksperyment dotyczy rozpoznawania jednego słowa oznaczającego rodzaj pytania. Nie ma nauki swobodnego języka ani automatycznego awansu.

## Zobacz zmianę na jednym słowie

Uruchom `aim chat`. Wpisuj osobno kolejne wiersze z poniższego przykładu. Gdy terminal poprosi o kod, przepisz kod wyświetlony w tej sesji.

```text
Kima w Gdańsku?
/przyklad nocleg
/zgoda
/kandydat
/proba Kima w Toruniu?
/źródło
Kima w Toruniu?
/raport
```

1. Czat pokaże nieznane słowo. `/przyklad nocleg` wyświetli przed zgodą cały wybrany fragment po normalizacji, czyli **kima**, oczekiwane pole **nocleg**, wersję źródłową, zakres i czas ważności. Sprawdź znaczenie i pisownię. Inne pytanie anuluje propozycję.
2. `/zgoda` pozwala użyć tylko tej pary do lokalnej próby N+1. Pozostałe słowa pytania i informacje o noclegu nie są danymi treningowymi. `/przyjmij` dotyczy oddzielnej [lekcji lub ustawienia](pamiec-10.1.md). Odpowiedź „OK”, poprawienie bieżącego pola i sam brak skargi niczego nie zatwierdzają.
3. `/kandydat` uruchamia jedną rundę. Polecenie kończy się raportem. W czasie pracy terminal czeka na wynik. Nie ma usługi działającej po zamknięciu programu.
4. `/proba` używa N+1 bez zmiany tematu aktywnej rozmowy. W próbie zobaczysz **Hostel Nad Wisłą**. `/źródło` wskaże wiersz 3 i pole `nocleg` z oznaczeniem **Próba N+1**. W Pythonie `chat.evidence_is_trial` przyjmie wartość `True`. Jeśli kandydat odmówi, zobaczysz brak cytatu z próby. Kolejne zwykłe pytanie wraca do tematu operatora. Zwykłe pytanie nadal wywoła w N prośbę o wyjaśnienie słowa „kima”.
5. `/raport` pokazuje poprzedni wynik bez kolejnego treningu. `/awans` pozostaje zablokowany.

Ten sam eksperyment można odtworzyć z fikcyjnymi danymi w jednej zaufanej komendzie. Nie używaj `--send` do treści z dokumentu ani zewnętrznego modelu.

```sh
aim chat --send "Kima w Gdańsku?" --send "/przyklad nocleg" --send "/zgoda" --send "/kandydat" --send "/proba Kima w Toruniu?" --send "Kima w Toruniu?"
```

## Jak czytać raport

Na wbudowanym planie i bazowych wagach odtworzono następujący wynik dla powyższego przykładu.

| Zakres | Prób | Naprawione | Zepsute | Odmowy N → N+1 |
|---|---:|---:|---:|---:|
| Powtórka nauki | 1 | 1 | 0 | 1 → 0 |
| Kontrole słownika | 87 | 0 | 0 | 58 → 58 |

**Naprawione** to przejścia od błędnej etykiety do oczekiwanej. **Zepsute** oznaczają zmianę w przeciwnym kierunku. **Odmowa** to etykieta 0. Jest poprawna przy braku tematu albo sprzecznych cechach. Na 29 znanych słów przypada 29 poprawnych pytań, 29 prób bez tematu, 28 par z pierwszym słowem i jedna pusta prośba. Właśnie dlatego 58 odmów w kontrolach jest wynikiem oczekiwanym.

Próby sprawdzają wybór etykiety po przygotowaniu słów. Ta sama cecha „kima” w pytaniach o Gdańsk i Toruń należy do tej samej grupy. Ponowne użycie słowa w innym zdaniu lub mieście **nie jest dowodem uogólnienia**. Program odrzuca zbieżność znormalizowanego słowa między nauką a kontrolą. Nie wykrywa dowolnych parafraz o odmiennym słownictwie. Kontrole są deterministyczne i nie liczą się jako rozmowy uczestników.

- **Ładunki** to liczba bajtów klasyfikatora, dwóch modeli i opisu dodanych cech. Dla tej próby odczytano 7456 → 7469 B. Wartość z buforami obejmuje obie wersje, przyjęte przykłady, dwie macierze kontrolne i trzy macierze wag. Zużycie całego procesu jest większe, m.in. o alokacje bibliotek.
- **p95** mierzy czas wyboru pola po przygotowaniu słów. Każda metoda wykonuje dwukrotnie zestaw kontroli. Wynik to odczyt o pozycji ⌈0,95 × liczba pomiarów⌉ w uporządkowanych czasach. Nie obejmuje otwierania planu, budowy modeli ani cytowania komórki. To krótka diagnostyka zależna od obciążenia komputera. Dla pojedynczego jawnego skojarzenia słownik może być znacznie szybszy.
- **Trzy wykonania** muszą zgodzić się co do etykiet. `--engine dictionary` jest domyślny przy wyborze pola. Do wykonania bezpośrednio na wagach użyj `--engine safetensors` lub `--engine onnx`. Każdy model sprawdzany jest też na wszystkich 64 pojedynczych kolumnach i pięciu przypadkach wymagających odmowy.

## Zgody, limity i przerwanie

Użyj `aim chat --profile urlop.json --project lato`, aby zachować dziennik po zamknięciu. `/pamiec` pokazuje aktywne wpisy, `/zgody` także wycofania i wygaśnięcia. Każdy wpis ma losowy identyfikator, źródło operatora, datę, wersję modelu i termin ważności. Projekt i wersja planu dotyczą całego profilu. Po ponownym otwarciu możesz odtworzyć kandydata z ważnych zgód. Wersja próbna i jej czasy są tylko w pamięci bieżącej sesji.

`/wycofaj ID` usuwa wybrany przykład i unieważnia kandydata oraz raport. `/zapomnij kima` usuwa wpis po słowie. `/cofnij` dotyczy wyłącznie przyjętych lekcji aktywnego modelu. Po zmianie N starsze zgody z innym identyfikatorem wersji nie służą do treningu na nowych wagach. Wycofaj nieaktualne wpisy i ponownie sprawdź każdy fragment przed udzieleniem zgody. Jeżeli po usunięciu lekcji pojawi się „wersja źródłowa usunięta”, stara zgoda pozostaje nieważna nawet po ponownym nauczeniu tego samego słowa.

Jedna próba wykorzystuje maksymalnie 35 wpisów i wolne kolumny. Zmienia tylko wskazane kolumny kopii macierzy. Stałe reguły, słownik bazowy, przesunięcia klas i pozostałe kolumny przechodzą osobną kontrolę. Puste, sprzeczne, nieaktualne lub pochodzące z dokumentu dane nie uruchamiają treningu. Aktywny model pozostaje bez zmian również po przerwaniu próby.

W Pythonie można ustawić mniejsze limity. Czas domyślny to 5 sekund, dopuszczalny maksymalnie 10. Program sprawdza go pomiędzy etapami i podczas pomiarów. Trwające pojedyncze wywołanie biblioteki może zakończyć się później. Limit 1 MiB dotyczy liczonych ładunków i buforów. Nie ogranicza pamięci całego interpretera.

```python
from aim_lang.chat.session import Chat
from aim_lang.chat.candidate import Limits

chat = Chat()
for text in ("Kima w Gdańsku?", "/przyklad nocleg", "/zgoda"):
    print(chat.send(text))
report = chat.build_candidate(Limits(examples=1, seconds=5, payload_bytes=65536))
assert not report["promotion"]
assert chat.model.key == report["parent"]
print(chat.send("/raport"))
```

## Co daje podstawę do awansu

Ten raport zawiera **zero rozmów uczestników**. Rozróżnienie nowych pytań, skuteczności korekt i ryzyka pogorszenia wymaga osobnego badania z uprzednio ustalonym podziałem danych i kryteriami. Nawet bezbłędna powtórka wszystkich wpisów nie spełnia tych wymagań. W tej wersji można samodzielnie wycofać przykład, a potem przyjąć jednostkową lekcję przez `/ucz` i `/przyjmij`.

```sh
python -m unittest tests.test_memory102
```

[Plan oceny ogólnej](plan-11.0.md) · [Przenoszenie aktywnej wersji](wersje-11.md)
