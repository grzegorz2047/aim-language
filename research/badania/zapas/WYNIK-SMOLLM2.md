# Szukanie zapasu w SmolLM2: wynik, 1.01.2027

Plan: PLAN-SMOLLM2.md (zmiana 1.1). Sesja w chmurze session_015JReFVBiMHzGRNNH3RuX9F. Każdy bieg raz, bez limitu i awarii.
Dane: 64 losowe ciągi z powtórzeniem, ziarno 31001, 32 do szukania i 32 do sprawdzenia, wyłączanie zerem. To kopiowanie, nie zwykły tekst.

| | bieg 1, ogólny | bieg 2, od L15.H6–H8 i L17.H0 |
|---|---|---|
| przebiegi, czas | 507, 2511 s | 301, 1498 s |
| szczyt pamięci | 3,06 GB | 2,48 GB |
| zestawy | 2 potwierdzone, 0 niepotwierdzonych | 0 |
| SHA-256 JSON | 4ff951abda83ad55337195f1645d3a3f068717a720a390f85337c04faef20b18 | d36fa4aab0b9c0baf59a2d79ff34e22e77359d1e27ff1e2c99167c3350b6db0b |

Pominięte: bieg 1 zaczął od 12 z 44 początków (32 pominięte), w obu biegach 9 cichych części niesprawdzonych.

## Zestawy, liczby z tekstów sprawdzających (strata przewagi)
| Zestaw | część | sama | gdy brak reszty | pokrycie | zapis zwykle | zapis bez reszty |
|---|---|---|---|---|---|---|
| 1, razem 11,353 | L23.MLP | 1,078 | 2,539 | 0,575 | 0,329 | 0,329 |
| | L27.MLP | 0,583 | 3,274 | 0,822 | 0,364 | 0,405 |
| | L28.MLP | 1,166 | 6,109 | 0,809 | 0,765 | 1,020 |
| | L29.MLP | 3,112 | 7,441 | 0,582 | 2,761 | 5,844 |
| 2, razem 13,200 | L11.MLP | 2,585 | 6,807 | 0,620 | -0,049 | -0,049 |
| | L23.H0 | 0,034 | 0,422 | 0,920 | 0,122 | 0,385 |
| | L28.MLP | 1,166 | 5,131 | 0,773 | 0,765 | 0,950 |
| | L29.H2 | 0,089 | 1,209 | 0,927 | 0,251 | 0,514 |
| | L29.MLP | 3,112 | 9,656 | 0,678 | 2,761 | 7,530 |

## Cztery głowice (teksty do szukania)
Strata po wyłączeniu: H6 0,232, H7 0,807, H8 -0,166, L17.H0 0,846. Zapis wprost od -0,014 do 0,011. Żadna inna część nie wzrosła o 0,2.
H8 ma przeciwny znak niż H6 i H7, zgodnie z tropem z próby 15->17. Opis, bez błędu po tekstach i bez werdyktu.

## Co z tego wynika, a co nie
- Pewne dla tych ciągów: części obu zestawów pokrywają ponad połowę straty po sobie nawzajem. Liczone z prawdziwego wyniku sieci.
- **Niepewne: nazwa „czynny”.** `usual`, `without` i `rise` liczę ze skalą wejścia zamrożoną z czystego przebiegu. Gdy wyłączenie zwiększa stan, zamrożona skala sztucznie pompuje dalszy blok MLP. Wzrosty L28.MLP 704 (po L2.MLP) i 84 (po L0.H5) wobec zwykłego 0,72 na to wskazują. Przyczyna niesprawdzona. Zapis ze zwykłą skalą (`wrote`) program liczy, ale nie pokazuje.
- Ta sama wada mogła źle wybrać początki łańcuchów, bo wybiera je `rise`.
- Dla czterech głowic „nie znaleziono” mówi mało: prawie nie piszą wprost do odpowiedzi, a program widzi tylko taki zapas.
- Nie było testu blokady reakcji, więc nie wiadomo, czy wzrost pomaga.

Plików JSON nie pobrano, są tylko w kontenerze sesji.
