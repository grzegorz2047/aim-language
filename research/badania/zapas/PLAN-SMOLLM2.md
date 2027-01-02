# Szukanie zapasu w SmolLM2: plan, wersja 1

Zapisany 1.01.2027, przed wynikiem próby 15→17. Zgoda właściciela: „Tak, po próbie”.

## Kiedy
Dopiero gdy próba 15→17 jest zamknięta: wynik obu oceniaczy zapisany albo STOP opisany. Wcześniej nie uruchamiamy, żeby nie wpłynąć na jej ocenę.

## Co
- Kod: gałąź `claude/debugger-zapas`, commit b23036c. Bez zmian progów po zobaczeniu wyniku.
- Model: SmolLM2-135M-Instruct z dysku, rewizja 12fd25f7. Bez pobierania, na CPU tego komputera.
- Wejście: losowe ciągi z powtórką, `--ciagi 64 --ziarno 31001`. Nie potrzeba żadnych tekstów, więc nic nie zużywamy. Pomiar: powtórka. Połowa do szukania, połowa do sprawdzenia.
- Wyłączanie zerem. Średnia na sieciach próbnych nie budziła zapasu czynnego.

## Przebiegi
1. Szukanie ogólne, bez wskazywania części.
2. Szukanie od L15.H6, L15.H7, L15.H8 i L17.H0, na tych samych ciągach.

Każdy jeden raz. Powtórka tylko po awarii programu, na tych samych ustawieniach.

## Jak czytać
- Podajemy wszystkie zestawy, także niepotwierdzone, oraz liczbę pominiętych części.
- „Nie znaleziono” nie znaczy, że zapasu nie ma. Program nie widzi zapasu, który nie pisze wprost do odpowiedzi, ani takiego, który pokrywa mniej niż połowę straty.
- Wynik dotyczy kopiowania w losowych ciągach, a nie zwykłego tekstu. Werdyktu próby 15→17 nie zmienia.
- Wyłączanie zerem to silna zmiana, której model nie zna. Zestaw opisujemy jako „zachowuje się jak zapas przy wyłączeniu zerem”.

## Koszt
Na sieci losowej tej samej wielkości jedno wyłączenie na 16 ciągach po 64 tokeny trwa od 0,2 do 6 s, a szczyt pamięci to 0,9 GB. Dla 64 ciągów i około 300 części wychodzi szacunkowo 30–60 minut na przebieg pierwszy. Limit: 2 godziny i 2 GB na oba razem. Przekroczenie kończy pracę i opisujemy to, co jest.

## Zmiana 1.1, 1.01.2027, przed zobaczeniem jakiegokolwiek wyniku
- Oba biegi na komputerze zatrzymał limit 2 GB, zero przebiegów (`bieg-2gb/`). Pamięć była zmierzona dla 16 ciągów, a potrzeba około 2,5 GB dla 64.
- Decyzja właściciela: „To zwiększ limit i najlepiej test w chmurze”. Sesja w chmurze, 6 GB i 3 godziny na bieg, każdy bieg raz.
- Bez zmian: model, ziarno, 64 ciągi, wyłączanie zerem, progi.
- Kod: 6f23b2c z GitHuba i `backups.py` z b23036c (SHA 6149a863…). Na dwóch sieciach próbnych wynik identyczny co do bitu z b23036c.
