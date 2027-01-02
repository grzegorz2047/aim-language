"""Proste wzory zdań do nauki. Powstały bez zaglądania do sprawdzianów."""
import json, random
from pathlib import Path
r = random.Random(3); out = {}
prod = "mleko chleb masło jajka ser szynkę cukier mąkę ryż makaron kawę herbatę jabłka banany cebulę czosnek marchew pietruszkę ziemniaki pomidory ogórki paprykę sałatę jogurt śmietanę twaróg oliwę olej ocet sól pieprz musztardę ketchup dżem miód czekoladę ciastka wodę sok piwo wino mydło szampon proszek płyn worki baterie żarówkę papier gąbki pastę kurczaka łososia tuńczyka fasolę groszek kukurydzę pieczarki cytryny pomarańcze winogrona drożdże budyń kisiel".split()
ile = ["", "", "", "dwa kilo ", "karton ", "pół kilo ", "trzy ", "paczkę ", "10 "]
listy = ["do listy", "na listę", "do listy zakupów", "na listę zakupów", "do zakupów", "na liście"]
cz = "dodaj dopisz wpisz zapisz dorzuć wrzuć dołącz umieść dodać dopisać wpisać dorzucić zanotuj".split()
pre = ["", "", "", "proszę ", "hej, ", "czy możesz ", "możesz ", "mógłbyś ", "weź "]
suf = ["", "", "", " proszę", ", dzięki"]
def dod(t, k, a=None): out[t.strip()] = dict(text=t.strip(), tool=k, arg=a)
for p in prod:
    q = r.choice(ile) + p
    for w in r.sample([f"{r.choice(cz)} {q} {r.choice(listy)}", f"{r.choice(cz)} {r.choice(listy)} {q}", f"{r.choice(cz)} {q}", f"{q} {r.choice(listy)}",
                       f"kup {q}", f"trzeba kupić {q}", f"skończyło się {p}, {r.choice(cz)} {r.choice(listy)}", f"na listę: {q}", f"brakuje nam {p}", f"potrzebuję {q}"], 3):
        dod(r.choice(pre) + w + r.choice(suf), "lista", q)
num = "5 7 10 12 15 20 25 30 40 45 50 90 pięć osiem dziesięć piętnaście dwadzieścia trzydzieści".split()
czas = [f"{n} minut" for n in num] + ["kwadrans", "pół godziny", "godzinę", "półtorej godziny", "3 minuty", "dwie minuty", "2 godziny", "minutę", "10 min"]
rzecz = ["minutnik", "timer", "stoper", "budzik kuchenny", "odliczanie", "alarm"]
for t in czas * 4:
    x = r.choice(rzecz)
    dod(r.choice(pre) + r.choice([f"{r.choice(['ustaw', 'nastaw', 'włącz', 'uruchom', 'ustawić', 'nastawić', 'odpal', 'puść'])} {x} na {t}", f"{x} na {t}", f"{x} {t}", f"odlicz {t}",
        f"odmierz {t}", f"zmierz {t}", f"daj znać za {t}", f"przypomnij za {t}", f"zadzwoń za {t}", f"obudź mnie za {t}", f"za {t} daj sygnał", f"gotuję makaron, {x} na {t}", f"potrzebuję {x} na {t}"]) + r.choice(suf), "minutnik")
for t in ["ustaw minutnik", "włącz timer", "minutnik", "nastaw minutnik proszę", "potrzebny mi minutnik", "chcę ustawić minutnik", "uruchom odliczanie", "timer poproszę"]: dod(t, "minutnik")
dni = [f"{n} dni" for n in "3 4 5 6 8 9 10 12 14 20 30 45 60 90 100 200 trzy pięć dziesięć".split()] + ["tydzień", "dwa tygodnie", "3 tygodnie", "miesiąc"]
for t in dni * 4 + ["J", "P"] * 6:
    kiedy = {"J": "jutro", "P": "pojutrze"}.get(t, "za " + t)
    if t == "miesiąc": continue
    dod(r.choice(["", "", "", "powiedz mi ", "sprawdź ", "podaj ", "hej, "]) + r.choice([f"jaki dzień będzie {kiedy}", f"jaka data będzie {kiedy}", f"jaki dzień tygodnia wypada {kiedy}", f"którego będzie {kiedy}",
        f"{kiedy} to jaki dzień", f"co będzie za dzień {kiedy}", f"jaka to data {kiedy}", f"data {kiedy}", f"jaki będzie dzień {kiedy}", f"{kiedy} to który", f"policz datę {kiedy}", f"kiedy wypada {kiedy}", f"czy {kiedy} jest sobota", f"czy {kiedy} wypada poniedziałek"]) + r.choice(["", "?", " proszę"]), "dzien")
brak = """jaka jest pogoda|czy jutro spadnie deszcz|ile stopni będzie jutro|jaka pogoda za 5 dni|czy za 3 dni będzie słońce|opowiedz mi coś|kto wygrał mecz|jak ugotować ryż|ile gotować makaron|ile minut gotować jajka|jak długo gotować ziemniaki|ile piec ciasto|przepis na naleśniki|ile kalorii ma chleb|czy ser jest zdrowy|czy mleko jest świeże|gdzie kupić tani ser|ile kosztuje masło|jaki ser polecasz|lubię jabłka|mleko się rozlało|ile to 5 razy 6|dodaj 2 do 3|dodaj 10 i 15|ile to 20 plus 30|policz 12 razy 12|ile minut ma godzina|ile dni ma rok|ile dni ma marzec|ile tygodni ma rok|która godzina|jaki dziś dzień|jaki dzień był wczoraj|kiedy są święta|kiedy jest wielkanoc|ile dni do wakacji|ile zostało do piątku|za 5 minut wychodzę|za godzinę mam spotkanie|za tydzień mam urodziny|za 3 dni jadę do Krakowa|jutro idę do lekarza|pojutrze mam wolne|spotkanie trwa 30 minut|film trwa dwie godziny|jadę pociągiem 40 minut|jak działa minutnik|jak ustawić minutnik|co robi minutnik|do czego jest lista|jak dodać produkt|po co jest ta lista|co potrafisz|co umiesz|kim jesteś|jak masz na imię|pokaż listę|co jest na liście|ile rzeczy mam na liście|ile zostało na minutniku|lista gości na wesele|lista obecności|dodaj zdjęcie|dodaj kontakt|dodaj Anię do znajomych|dodaj komentarz|zapisz plik|zapisz dokument|zapisz mnie do lekarza|zapisz numer telefonu|wpisz hasło|wrzuć zdjęcie na stronę|włącz muzykę|włącz światło|włącz telewizor|włącz radio na 30 minut|włącz piekarnik na 180 stopni|ustaw głośność|ustaw jasność|ustaw temperaturę na 20 stopni|ustaw budzik na 7 rano|ustaw tapetę|nastaw pralkę|nastaw piekarnik na 200|zadzwoń do mamy|zadzwoń po taksówkę|obudź mnie o 6|przypomnij mi o lekach|wyślij wiadomość do Tomka|napisz list|napisz wiersz|przetłumacz to|zarezerwuj stolik|zamów pizzę|zamów taksówkę za 10 minut|kup bilet na pociąg|kup mi akcje|kup mieszkanie|znajdź restaurację|otwórz okno|otwórz kalendarz|dodaj spotkanie do kalendarza|zaplanuj wyjazd za tydzień|kalendarz na jutro|jaki film obejrzeć|dziękuję|dzięki|super|ok|tak|dobra|cześć|dzień dobry|do widzenia|dobranoc|do jutra|hej|halo|test|asdf|co nowego|jestem głodny|jestem zmęczony|boli mnie głowa|zgubiłem klucze|gdzie są moje okulary|ile mam lat|ile waży słoń|stolica Francji|kto napisał Lalkę|jak daleko do Gdańska|ile kilometrów do Warszawy|jaki jest kurs euro|numer do urzędu|data bitwy pod Grunwaldem|data ważności mleka|w jakim dniu się urodziłem|jaki dzień tygodnia lubisz|minutnik jest głośny|minutnik kosztuje 30 zł|zegar się spóźnia|czas szybko leci|mam mało czasu|lista jest długa|lubię listy|dostałem list|zakupy były drogie|idę na zakupy|zakupy zrobię jutro|w lodówce jest ser""".split("|")
for t in brak: dod(t, "brak"); 
for p in prod + ["płatki", "krewetki", "awokado", "słonecznik", "mop", "śledzie", "tortille", "hummus"]:
    q = r.choice(ile) + p
    for w in r.sample([f"dodaj {q}", f"dopisz {q}", f"dorzuć {q}", f"zapisz na liście {q}", f"lista zakupów: dodaj {q}", f"chcę mieć na liście {q}", f"umieść na liście {q}", f"trzeba kupić {p}, wpisz na listę", f"brakuje {p}, dodaj do listy"], 3): dod(w, "lista", q)
# Najprostsza prośba, każdy produkt z każdym częstym czasownikiem.
for p in prod:
    for c in ["dodaj", "dopisz", "dorzuć", "kup"]: dod(f"{c} {p}", "lista", p)
for t in czas: dod(r.choice([f"niech za {t} coś zadzwoni", f"niech zadzwoni za {t}", f"daj znać jak minie {t}", f"powiedz kiedy minie {t}"]), "minutnik")
for t in r.sample(brak, 60): dod(t + "?", "brak")
T = ["jutro", "pojutrze", "za tydzień", "za 3 dni", "za dwa tygodnie", "za 10 dni"]; M = ["10 minut", "pół godziny", "godzinę", "kwadrans", "5 minut"]
for a in ["jaka będzie pogoda", "czy będzie padać", "czy spadnie śnieg", "czy będzie ciepło", "jaka temperatura będzie", "czy będzie burza", "ile stopni będzie", "czy będzie wiało"]:
    for t in r.sample(T, 3): dod(r.choice([f"{a} {t}", f"{t} {a}"]) + r.choice(["", "?"]), "brak")
for a in ["mam egzamin", "jadę nad morze", "wyjeżdżam", "mam wizytę u dentysty", "zaczynam pracę", "przyjeżdża babcia", "wracam do domu", "oddaję projekt", "kończy się promocja"]:
    for t in r.sample(T, 3): dod(f"{t} {a}", "brak")
for a in ["mam autobus", "zaczyna się film", "wychodzę", "przyjdą goście", "kończę pracę", "będzie obiad", "mam telekonferencję"]:
    for t in r.sample(M, 3): dod(f"za {t} {a}", "brak")
for a in ["skąd wiesz", "dlaczego pytasz", "jak sprawdzasz", "jak liczysz"]:
    for b in ["jaki dzień będzie za tydzień", "jaka jest data", "ile minut minęło", "co jest na liście"]: dod(f"{a}, {b}?", "brak")
for a in ["włącz", "ustaw", "nastaw", "uruchom", "odpal", "puść", "ustawić", "nastawić", "potrzebuję", "poproszę"]:
    for b in ["minutnik", "timer", "odliczanie", "stoper"]: dod(r.choice(["", "", "możesz ", "chcę ", "chciałbym "]) + f"{a} {b}", "minutnik")
for a in ["dopisz coś do listy", "dodaj produkt", "chcę coś dodać do listy", "dopisz do listy", "wpisz na listę zakupów", "dodaj nową pozycję", "wrzuć coś na listę", "możesz coś dopisać?"]: dod(a, "lista")
for a in ["jaki dzień będzie za jakiś czas", "jaka data będzie za kilka dni", "sprawdź datę", "policz datę", "podaj datę", "jaki to będzie dzień", "oblicz datę", "chcę sprawdzić datę"]: dod(a, "dzien")
Path(__file__).with_name("zdania").joinpath("wzory.json").write_text(json.dumps(list(out.values()), ensure_ascii=False), "utf-8"); print(len(out))
