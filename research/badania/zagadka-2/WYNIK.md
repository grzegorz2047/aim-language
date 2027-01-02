# Zagadka 2: wynik

Jeden bieg w chmurze, 1.01.2027, zgodnie z zamrożonym `PLAN.md` (plan 2). SmolLM2-135M-Instruct `12fd25f7`, debugger `6f23b2c`, `zagadka2.py` `772d26df…`, ziarna 31005 i 31006, 64 teksty, 279 warunków, 1720 s. Wszystkie kontrole rachunku przeszły. Bez powtórki. Sesja `session_015JReFUSBDa3WY9rY5J9CNn`; `zagadka2.json` `a103a7dd…` i dane surowe istnieją tylko tam. Dziennik: `wynik/zapis-sesji.txt`. Liczby to zmiana log odds właściwego słowa, plus oznacza lepsze kopiowanie.

## Werdykt: częściowo

| Sprawdzian | Wynik | Najważniejsze liczby |
|---|---|---|
| Czy poprawa wróciła? | tak, 11 z 11 części | od +1,5 do +3,7 |
| 1. Którędy idzie | **TAK**, przez dalsze słowa | 11 z 11 |
| 2. Czy przez L2.H3 i L2.H8 | **częściowo** | po ich utrzymaniu znika 35% [33; 37], próg 50%. Sam ich zapis przenosi 74% [72; 76] |
| 3. Czy czytają początek | **L2.H3 częściowo, L2.H8 NIE** | odjęcie początku daje 90% i 11% skutku wyłączenia głowicy |
| 4. Czy szkodzi treść z tokenu 0 | **TAK** | ulga +3,40, szkoda w drugą stronę −1,23, kontrola −0,15 |
| 5. Czy ślad zostawiają wczesne części | **TAK** | 74% [68; 80] ulgi |

Z hipotezy utrzymały się punkty 1 i 3: wczesne części zostawiają na początku ślad tokenu 0, a dopisek z niego pochodzący szkodzi kopiowaniu. Nie utrzymał się punkt 2 w zapisanej postaci: dwie głowice to nie cała droga, a L2.H8 bierze swój dopisek z dalszych słów, nie z początku.

## Co z tego widać (opis, bez werdyktu w planie)

**Szkoda działa jak próg, a nie jak suma.** Skutek wielkości dopisku obu głowic:

| Ile dopisku | 0 | 0,25 | 0,5 | 0,75 | 1 (zwykły przebieg) | 1,5 | 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zmiana kopiowania | +3,26 | +3,21 | +2,94 | +2,10 | 0 | −6,41 | −9,44 |

Do połowy dopisek prawie nie szkodzi, potem szkoda szybko rośnie. Wyłączenie samej L2.H3 (+2,94), samej L2.H8 (+2,97) i obu (+3,26) daje prawie to samo. Może to tłumaczyć, czemu tak wiele różnych części wygląda na „hamulce”: wystarczy osłabić dopisek z którejkolwiek strony.

**Dopisek jest jednym stałym wektorem.** Zastąpienie go średnią z innych tekstów nic nie zmienia (+0,01 [−0,24; +0,26]), a jego wielkość w czterech częściach tekstu to 0,92–1,02.

**Token 0 ma dwa przeciwne skutki.** Logarytm szans właściwego słowa, policzony z sum w dzienniku:

| Początek tekstu | Dopisek po tokenie 0 | Dopisek po zwykłym słowie |
|---|---:|---:|
| token 0 | −2,78 | +0,62 |
| zwykłe słowo | −3,51 | −2,28 |

Najlepiej kopiuje układ sztuczny: tekst z tokenem 0, ale bez jego dopisku. Token 0 jakoś więc też pomaga, a dopisek tę pomoc zasłania. Nie wiemy, jak pomaga.

**Te same głowice bywają potrzebne.** W tekście ze zwykłym początkiem ich wyłączenie pogarsza kopiowanie (−0,66 [−0,79; −0,53]). Nie są więc po prostu zbędne.

**Przeoczona L2.H0.** Jej utrzymanie zabiera 34% [30; 38] poprawy, tyle co obie badane głowice razem. Pozostałe sześć ma małe udziały, a wszystkie dziewięć razem 85% [82; 88].

## Co się nie udało wyjaśnić
- Sama wielkość dopisku słabo przewiduje skutek innych zmian: średni błąd 1,04 dla części i 0,76 dla losowych zmian, korelacja 0,61. Przy L1.H2 dopisek prawie się nie zmienia (0,97), a poprawa wynosi +1,79. Coś jeszcze niesie skutek, być może L2.H0.
- Skąd L2.H8 bierze dopisek. Domysł: ślad tokenu 0 trafia wcześniej do dalszych słów, a L2.H8 zbiera go stamtąd. Sprawdzian 4 badał obie głowice razem, więc nie wiemy nawet, czy jej własny dopisek zależy od tokenu 0.
- Czemu dopisek przeszkadza głowicom kopiującym.

## Zastrzeżenia
- Losowe słowa w jednym małym modelu, nie zwykły tekst.
- Przenoszenie zapisów między tekstami tworzy stany, które normalnie nie występują. Dotyczy to też najlepszego pola w tabeli.
- Części i głowice wybrano po wyniku pierwszej próby. Nowe są tylko teksty.
- Hipotezy o L2.H0, L2.H8 i progu powstały po wyniku. Wymagają nowej próby na nowych tekstach i osobnej zgody.
