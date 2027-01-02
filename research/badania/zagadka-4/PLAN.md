# Zagadka 4: czy szkoda z dopisku wymaga warstwy 11 albo warstwy 2. Plan 3, 2.01.2027

**Program jest gotowy. Krok 0 i bieg wymagają osobnych zgód.** Plan 2 powstał po dwóch niezależnych kontrolach planu 1, a plan 3 po kontroli programu, przed jakimkolwiek biegiem na modelu. Zmiany są na końcu.

## Skąd pytanie
Dopisek głowic L2.H3 i L2.H8 szkodzi kopiowaniu dopiero, gdy jest duży. Dwie części reagują na niego w sposób, który może to tłumaczyć:

- **L11.MLP** prawie nie reaguje na połowę dopisku (2,7% pełnej zmiany), a na cały reaguje mocno. Zauważyłem to po wyniku trzeciej próby.
- **L2.MLP** stoi zaraz za tymi głowicami. Codex znalazł w niej dwa neurony, 90 i 430, które w zwykłych tekstach stawiają „znacznik” na początku i przy niektórych słowach. 31 głowic warstw 3–9 patrzy głównie tam.

**Hipoteza:** duży dopisek zmienia to, gdzie stoją znaczniki, a źle postawiony znacznik odciąga uwagę i psuje kopiowanie. Jeden znacznik na wczesnym słowie może zaszkodzić całemu tekstowi.

**Czego nie wiemy:** trzecia próba mierzyła warstwy tylko przy 31 słowach powtórki. Pierwszych 32 słów, z których głowice kopiują, nie zmierzyła wcale.

## Krok 0. Stare dane, bez modelu (opis)
Surowy plik trzeciej próby (SHA-256 `884f62ae…`) jest tylko w sesji w chmurze. Policzylibyśmy, w ilu tekstach żadne słowo powtórki nie mogło dostać znacznika L11, i szkodę w tych tekstach. Duża szkoda w nich wyklucza tylko znaczniki **przy słowach powtórki**. Krok 0 nie zamyka tropu i można go pominąć.

## Próba
Teksty jak poprzednio: token 0, 32 różne losowe słowa i te same słowa jeszcze raz. 64 nowe ciągi, ziarno 31009. Miara: log odds właściwego słowa przy słowach 2–32 powtórki. Przedziały 95% z losowania całych ciągów.

**Szkoda** to różnica kopiowania między biegiem bez dopisku i z pełnym dopiskiem. Warunek wstępny: co najmniej 1,0, poza zerem. Inaczej nie ma werdyktów.

### A. Gdzie stoją znaczniki? (opis, bez werdyktu)
Dla L2.MLP i L11.MLP rzutujemy zapis przy każdym słowie na zapis tej samej części w pierwszym miejscu. Znacznik: co najmniej 0,25 tego zapisu, obok liczby dla 0,1 i 0,5. Podajemy:
- liczbę znaczników przy dopisku 0; 0,5; 1 i 1,5, osobno w pierwszych słowach i w powtórce
- ile tekstów ma choć jeden znacznik, ile znaczników dopisek dodaje, a ile usuwa
- szkodę w tekstach, w których żaden znacznik nie przekracza progu 0,25 w żadną stronę, i największą zmianę znacznika w nich
- szkodę w tekstach, w których żaden znacznik nie zmienia się nawet o 0,1
- jaką część znaczników L2 piszą neurony 90 i 430, osobno dla wszystkich i dla dodanych przez dopisek

Przeciw hipotezie przemawia tylko duża szkoda w tekstach ze zmianami poniżej 0,1. Znacznik może bowiem urosnąć kilka razy, nie przekraczając progu.

### B. Czy szkoda wymaga reakcji tej części?
W biegu z pełnym dopiskiem jednej części wstawiamy przy wszystkich słowach poza pierwszym miejscem jej zapis z biegu bez dopisku. Dopisek zostaje, ale ta część na niego nie reaguje. Udział to ta część szkody, która znika.

Dwa werdykty, osobno dla **L2.MLP** i **L11.MLP**:
- **potrzebna**: cały przedział od 0,5
- **niepotrzebna**: cały przedział do 0,15
- **po części**: cały przedział między 0,15 a 0,5
- inaczej **nierozstrzygnięte**

Jeśli cały przedział leży poniżej −0,15, dopisujemy: zatrzymanie pogarsza kopiowanie, więc o własnej szkodzie tej części nic nie wiadomo.

„Potrzebna” nie znaczy „przenosi połowę szkody”. Krzywa jest stroma: osłabienie dopisku o 18% usuwa połowę szkody, a o 5% usuwa 15%. Obok udziału podajemy więc, jakiemu osłabieniu dopisku odpowiada. Kilka warstw naraz może wyjść „potrzebnych”.

**Opis obok:**
- to samo dla MLP każdej warstwy 2–29. Gdy L11 jest „potrzebna” lub „po części”, porównujemy ją z sąsiednimi 10 i 12. **Większa niż obie**: oba przedziały różnic od 0,15. **Jak sąsiednie**: oba w granicach od −0,15 do 0,15. Inaczej nierozstrzygnięte. Warstwy 19–29 są za głowicami kopiującymi, więc mogą zmieniać tylko końcowy odczyt
- MLP warstw 2–15 zatrzymane razem. Jeśli i to mało daje, szkoda idzie prosto do głowic kopiujących albo przez inne głowice
- w L2.MLP zatrzymane tylko neurony 90 i 430. Jeśli wychodzi prawie tyle co cała część, liczą się właśnie te dwa neurony
- punkty głowic kopiujących minus punkty początku. Dla L16.H0 liczymy poprzednie słowo, a dla L17.H3, L18.H6 i L18.H7 miejsce do skopiowania. Obok podajemy pełną zmianę tych punktów bez dopisku

### Kontrola znaczenia
Mierzymy ją zawsze, a czytamy tylko, gdy udział L2 albo L11 przekracza 0,15. W biegu z pełnym dopiskiem dodajemy do zapisu tej części zmianę o tej samej długości przy każdym słowie, ale w losowym kierunku. „Pomaga tyle samo”, gdy przedział różnicy obejmuje zero. Ta kontrola wyklucza tylko jedno: że pomaga dowolne zaburzenie tej wielkości.

## Co będziemy wiedzieć
| Wynik | Wniosek |
|---|---|
| L11 niepotrzebna | szkoda obywa się bez reakcji L11. Nie wyklucza to zapasu (warstwy 2–15 razem dają dużo) ani tego, że L11 naraz szkodzi i chroni |
| L11 potrzebna i większa niż 10 i 12 | warstwa 11 jest na drodze szkody, A mówi, czy przez znaczniki |
| L11 potrzebna jak sąsiednie | nie jest wyjątkowa, działa wiele warstw |
| L2 potrzebna, same neurony 90 i 430 dają prawie tyle samo | szkoda idzie przez te dwa neurony, A mówi, czy przez znaczniki |
| obie niepotrzebne | patrzymy na opis warstw 2–15 razem |
| coś nierozstrzygnięte | piszemy to wprost i nie powtarzamy biegu |

## Kontrole rachunku
- zapis pierwszego miejsca jest taki sam we wszystkich tekstach i przy każdym dopisku
- wstawienie własnego zapisu części niczego nie zmienia, a dopisek 1 równa się zwykłemu biegowi
- wstawienie wszystkich MLP i głowic od warstwy 2 naraz odtwarza bieg bez dopisku
- dopisek 0; 0,5 i 1,5 naprawdę ma tę wielkość, słowo po słowie
- neurony 90 i 430 razem z resztą dają cały zapis L2, z dopiskiem i bez niego
- losowa zmiana ma przy każdym słowie tę samą długość co prawdziwa
- nie ma liczb nieskończonych

Punkt drugi sprawdza samo wstawianie, a nie wielkość dopisku.

Zapisy MLP kopiujemy wprost, a nie przez odejmowanie stanów. Przy błędzie nie ma wyniku. Przed biegiem potrzebne są sztuczne sieci ze znaną odpowiedzią: szkoda przez znacznik na wczesnym słowie, szkoda przez małą zmianę bez znacznika, znacznik bez szkody, kilka warstw działających razem, znaczniki, które tylko rosną, oraz dwa neurony szkodzące bez znaczników.

## Koszt
42 warunki, czyli około 5 minut według tempa trzeciej próby. Limit 20 minut i 6 GB. Limitu pamięci pilnuje tylko Linux, więc bieg jest dla sesji w chmurze, nie dla tego komputera. Jeden bieg, bez powtórki po zobaczeniu wyniku. Program odmawia startu, gdy plik wyniku już istnieje.

## Ograniczenia
- Losowe słowa w jednym małym modelu, z tokenem 0 na początku. Codex bada zwykłe teksty bez tego tokenu, więc wynik nie przenosi się na nie wprost.
- Wstawianie zapisów tworzy stany, które normalnie nie występują.
- Oba tropy powstały po obejrzeniu wyników. Nowe są tylko teksty.

## Co zmieniły kontrole planu 1
- **Krok 0 mógł błędnie zamknąć trop.** Stare dane nie obejmują pierwszych 32 słów. W sztucznym przykładzie, w którym szkodziły właśnie znaczniki na nich, reguła zamykała trop za każdym razem.
- **A miało werdykt znany z góry.** Przy słowach powtórki znacznik L11 mógł się pojawić najwyżej w około 33 z 1984 miejsc. Został opis.
- **„Przenosi szkodę” mówiło za dużo.** Pięć równych warstw dostałoby ten werdykt naraz. Nowe nazwy i nowy werdykt „po części”.
- **Kontrole mogły porównywać zero z zerem**, bo nie było powiedziane, w którym biegu.
- **Wypadły:** wstawianie w drugą stronę, L28 i 32 osobne teksty.
- **Doszła L2.MLP** z neuronami 90 i 430, po odkryciu Codexa.

## Co zmieniła kontrola programu (plan 3)
Progi werdyktów B się nie zmieniły. Program nie widział jeszcze modelu.
- **Porównanie L11 z 10 i 12 nie miało progu.** Różnica 0,005 dawała odpowiedź „wyróżnia się”. Teraz potrzeba 0,15.
- **„Niepotrzebna” mówiło za dużo**, że trop odpada. Zapas albo ochrona dałyby ten sam werdykt.
- **Rosnące znaczniki uchodziły za niezmienione.** Doszedł próg 0,1.
- **Dwa neurony mogą szkodzić bez znaczników**, co pokazała sztuczna sieć. Wniosek z B już tego nie myli.
- **Doszły dwie kontrole rachunku**: wielkość dopisku i suma neuronów słowo po słowie.
