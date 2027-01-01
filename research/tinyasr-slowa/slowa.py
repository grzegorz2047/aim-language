"""Listy słów i zdań. Uruchomiony sam zapisuje podział na zestaw roboczy i końcowy w slowa.json.

Przykłady z polecenia (kot/kos, kot/kod…) są zawsze w zestawie końcowym. Resztę dzieli los z ustalonym ziarnem.
"""
import json
from pathlib import Path

import numpy as np

RAMKA = ("Teraz usłyszysz słowo", "i to już wszystko")

# Pary różniące się jedną głoską. Miejsce różnicy sprawdza generator mowy, patrz podziel().
POCZATEK = """bak/pak rak/mak kura/góra mata/data rata/wata kawa/ława noga/toga róża/burza kula/bula rama/dama pole/role sala/hala
beczka/teczka mąka/łąka ręka/męka dół/wół dzień/cień most/post kość/gość ryba/szyba żyto/myto cena/wena zupa/lupa palec/walec
wanna/panna bułka/półka puszka/muszka lampa/rampa tort/port kanał/banał miska/liska pora/nora pył/był żaba/baba czapka/łapka godny/modny
kapać/łapać""".split()
SRODEK = """prosię/proszę kat/kit byk/bok mama/mapa laska/lalka nuta/nuda lada/lata kubek/kurek domek/dołek sarna/sauna barka/bajka
maska/marka karta/kasta jama/jawa pług/próg płot/plot głos/gros kwas/klas tata/tara osa/oda oko/oto ucho/udo kołek/korek
powód/pochód dochód/dowód wykaz/wyraz rura/ruda bura/buda łapa/łata wiara/wiata sito/silo fala/fara gama/gaza bal/ból bat/but
brat/blat kran/klan""".split()
KONIEC = """kot/kos kok/koc nos/noc lek/len lep/lew kraj/kras plac/plan czas/czar szal/szał stal/stan stół/stóp stok/stos miech/miecz
mech/mecz proch/prom klub/klucz klon/kloc klin/klif ryk/ryż krem/krew drut/druk gaz/gaj raj/raz koral/koran zapas/zapach naród/narów
zawód/zawór okap/okaz kino/kina okno/okna szkoła/szkoły cud/cug sam/sad balon/balot tran/trap ster/step pies/pień""".split()
Z_POLECENIA = "kot/kos bak/pak rak/mak kura/góra prosię/proszę kot/kod lód/lut Bóg/buk morze/może".split()
ROBOCZYCH_PAR = 10                      # z każdego miejsca różnicy, pozostałe 27 idzie do zestawu końcowego
ROBOCZYCH_BRZMIACYCH_TAK_SAMO = 8       # pozostałe 24 idą do zestawu końcowego

# Słowa brzmiące tak samo. „Przed”: wskazówka przed słowem, po słowie tylko wspólny koniec (lub nic).
# „Po”: wspólny początek, a wskazówka dopiero po słowie. Po dwa zdania na każde słowo.
TAK_SAMO = {
 "kot/kod": dict(przed=[["W nocy na dachu głośno miauczał", "Mysz w piwnicy złapał czarny"],
                        ["Żeby otworzyć drzwi, wpisz tajny", "Programista poprawił w komputerze błędny"]],
                 wspolny="Myślę, że to jest", po=[["który miauczy i pije mleko", "który łapie myszy w piwnicy"],
                                         ["do domofonu i alarmu", "programu, który napisał informatyk"]]),
 "lód/lut": dict(przed=[["Zimą na jeziorze był gruby", "Do zimnego napoju wrzuć"],
                        ["Elektronik stopił lutownicą cynowy", "Przewody na płytce łączy cynowy"]],
                 wspolny="Myślę, że to jest", po=[["który topnieje w słońcu", "na zamarzniętym jeziorze"],
                                         ["cynowy z lutownicy", "który łączy przewody w układzie"]]),
 "Bóg/buk": dict(przed=[["Ksiądz mówił w kościele, że świat stworzył", "Wierni się modlą, bo wysłucha ich"],
                        ["W lesie obok sosny rośnie stary", "Leśnik ściął piłą wysoki"]],
                 wspolny="Myślę, że to jest", po=[["do którego modlą się wierni w kościele", "który według Biblii stworzył świat"],
                                     ["który rośnie w lesie obok dębu", "z grubym pniem i zielonymi liśćmi"]]),
 "morze/może": dict(przed=[["Statek wypłynął z portu na wzburzone", "Latem pojechaliśmy na plażę nad polskie"],
                           ["Nie wiem, czy ktoś przyjdzie, ale być", "Każdy pomaga tak, jak tylko"]],
                    wspolny="Myślę, że", po=[["jest dziś spokojne i ciepłe", "ma wysokie fale i słoną wodę"],
                                              ["przyjdę jutro po pracy", "kupimy nowy samochód"]]),
 "każe/karze": dict(przed=[["Pracownik robi to, co mu szef", "Dziecko nie sprząta, choć mama mu"],
                           ["Sąd złodziei i oszustów surowo", "Sędzia za kradzież więzieniem"]],
                    wspolny="Moja sąsiadka", po=[["mu codziennie sprzątać pokój", "nam czekać na korytarzu"],
                                        ["przestępców więzieniem i grzywną", "surowo złodziei i oszustów"]]),
 "miedź/mieć": dict(przed=[["Czerwonawy metal na przewody to", "Na skupie złomu sprzedasz mosiądz i"],
                           ["Nie można wszystkiego naraz", "Każdy chciałby dużo pieniędzy"]],
                    wspolny="Od dawna chcę", po=[["sprzedać na skupie złomu", "ze starych kabli i rur"],
                                         ["dużo czasu dla rodziny", "własny dom z ogrodem"]]),
 "chodź/choć": dict(przed=[["Wstań wreszcie z kanapy i", "Nie siedź sama w domu, tylko"],
                           ["Zjedz obiad, bardzo proszę,", "Pomóż mi dzisiaj sprzątać,"]], koniec="trochę",
                    wspolny="Posłuchaj mnie, no dobrze,", po=[["do mnie, pokażę ci ogród", "ze mną na spacer do lasu"],
                                               ["wcale nie mam na to ochoty", "to będzie bardzo trudne"]]),
 "stuk/stóg": dict(przed=[["W silniku słychać metaliczny", "W nocy obudził nas głośny"],
                          ["Rolnik ułożył z siana wysoki", "Na łące po sianokosach stoi"]],
                   wspolny="Myślę, że to był", po=[["do drzwi i ktoś wszedł", "młotka o metalową rurę"],
                                          ["siana na środku łąki", "słomy, który ułożył rolnik"]]),
 "rat/rad": dict(przed=[["Bank rozłożył kredyt na dwanaście", "Do spłaty pożyczki zostało jeszcze pięć"],
                        ["Babcia udzieliła wnukom kilku mądrych", "Psycholog dał rodzicom pięć dobrych"]],
                 wspolny="Od dawna mam kilka", po=[["kredytu do spłacenia w banku", "pożyczki za nowe mieszkanie"],
                                           ["dla młodych rodziców", "jak zdać trudny egzamin"]]),
 "smok/smog": dict(przed=[["W jamie pod Wawelem mieszkał groźny", "Na rycerza ział ogniem zielony"],
                          ["Zimą nad miastem unosi się trujący", "Z dymu i spalin powstaje gęsty"]],
                   wspolny="Myślę, że to jest", po=[["który zieje ogniem na rycerza", "z bajki, ma skrzydła i ogon"],
                                           ["z kominów i rur samochodów", "który truje powietrze w mieście"]]),
 "mak/mag": dict(przed=[["W zbożu kwitnie czerwony", "Do ciasta babcia zmieliła niebieski"],
                        ["Zaklęcie rzucił potężny", "W wieży z różdżką mieszka stary"]],
                 wspolny="Myślę, że to jest", po=[["do ciasta i na bułki", "który kwitnie czerwono w zbożu"],
                                         ["który rzuca zaklęcia", "z różdżką i magiczną księgą"]]),
 "półki/pułki": dict(przed=[["Stolarz przybił do ściany dwie", "Książki ustawiono na drewniane"],
                            ["Generał wysłał na front wszystkie", "Do bitwy ruszyły dwa pancerne"]],
                     wspolny="Myślę, że to są", po=[["na książki w salonie", "z drewna, które zrobił stolarz"],
                                           ["wojska, które jadą na front", "piechoty pod dowództwem generała"]]),
 "żuć/rzuć": dict(przed=[["Mięso było twarde i trudno było je", "Na lekcji nie wolno gumy"],
                         ["Złap piłkę i szybko do mnie ją", "Zadbaj o zdrowie i palenie"]],
                  wspolny="Posłuchaj mnie, teraz", po=[["gumę wolno tylko na przerwie", "twarde mięso trzeba bardzo powoli"],
                                        ["mi szybko tę piłkę", "kostką i przesuń pionek"]]),
 "wiec/wiedz": dict(przed=[["Studenci zwołali na rynku wielki", "Przed wyborami partia zorganizowała"],
                           ["Zanim podejmiesz decyzję, jedno", "Jeśli kiedyś we mnie zwątpisz, to"]],
                    wspolny="Nie martw się, ale", po=[["na rynku zgromadził tłumy", "odbył się mimo deszczu"],
                                        ["że zawsze ci pomogę", "jak bardzo cię kochamy"]]),
 "ważyć/warzyć": dict(przed=[["Na wadze w sklepie trzeba owoce", "Przed wysłaniem na poczcie trzeba paczki"],
                             ["W browarze umieją dobre piwo", "Czarownica zaczęła w kotle eliksir"]],
                      wspolny="Moim zdaniem trzeba", po=[["paczki przed wysłaniem na poczcie", "jabłka na dobrej wadze"],
                                             ["piwo w dużym browarze", "zupę w kotle na ogniu"]]),
 "chart/hart": dict(przed=[["W wyścigu psów wygrał szybki", "Smukły pies do polowania to"],
                           ["Żołnierz w trudnych chwilach pokazał", "Sportowiec musi mieć wielki"]],
                    wspolny="Myślę, że to jest", po=[["który goni zająca po polu", "najszybszy pies wyścigowy"],
                                            ["ducha, który pomaga przetrwać", "ducha prawdziwego żołnierza"]]),
 "hełm/Chełm": dict(przed=[["Żołnierz założył na głowę stalowy", "Strażaka w pożarze chroni twardy"],
                           ["Pociąg z Lublina minął miasto", "Miasto na wschodzie Polski to"]],
                    wspolny="Myślę, że to jest", po=[["strażaka, chroni głowę w pożarze", "żołnierza z czasów wojny"],
                                            ["miasto na wschodzie Polski", "stacja na trasie z Lublina"]]),
 "wieść/wieźć": dict(przed=[["Posłaniec przyniósł królowi radosną", "W gazecie przeczytano smutną"],
                            ["Ciężarówka miała do sklepu meble", "Autobus ma dzieci do szkoły"]],
                     wspolny="Dzisiaj rano mam", po=[["o wygranej w konkursie", "smutną dla całej rodziny"],
                                         ["dzieci autobusem do szkoły", "meble nową ciężarówką"]]),
 "łuk/ług": dict(przed=[["Strzelec naciągnął drewniany", "Do strzał i cięciwy potrzebny jest"],
                        ["Do produkcji mydła potrzebny jest żrący", "Chemik wlał do kadzi sodowy"]],
                 wspolny="Myślę, że to jest", po=[["i strzały dla strzelca", "z mocno napiętą cięciwą"],
                                         ["sodowy do robienia mydła", "żrący, więc włóż rękawice"]]),
 "brud/bród": dict(przed=[["Pod paznokciami widać czarny", "Ściereczka usuwa z podłogi kurz i"],
                          ["Konie przeszły rzekę przez płytki", "Wędrowcy znaleźli w rzece płytki"]],
                   wspolny="Myślę, że to jest", po=[["na podłodze, trzeba ją umyć", "pod paznokciami dziecka"],
                                           ["w rzece, tędy przejdą konie", "przez który przejdziemy rzekę"]]),
 "masz/marz": dict(przed=[["Pokaż mi, co w ręce", "Powiedz mi, ile lat"],
                          ["Nie przejmuj się niczym i śmiało", "Zamknij oczy, odpoczywaj i"]],
                   wspolny="Moim zdaniem ty", po=[["dwa koty i psa", "dzisiaj wolne popołudnie"],
                                      ["o dalekich podróżach", "odważnie i nie trać nadziei"]]),
 "czad/czat": dict(przed=[["Z zatkanego komina ulatniał się trujący", "W łazience z piecyka zabił ich"],
                          ["W internecie znajomi otworzyli nowy", "Wiadomości do kolegów wysyłam przez"]],
                   wspolny="Myślę, że to jest", po=[["z piecyka, otwórz okno", "trujący gaz z komina"],
                                           ["internetowy dla znajomych", "w komputerze, napisz wiadomość"]]),
 "snop/snob": dict(przed=[["Żniwiarz związał na polu żytni", "Z zebranego zboża powstał duży"],
                          ["Drogim zegarkiem przechwala się zarozumiały", "Zwykłymi ludźmi gardzi bogaty"]],
                   wspolny="Myślę, że to jest", po=[["zboża związany na polu", "słomy zebranej po żniwach"],
                                           ["który przechwala się pieniędzmi", "i gardzi zwykłymi ludźmi"]]),
 "sieć/siedź": dict(przed=[["Rybak zarzucił na ryby dużą", "Pająk utkał w kącie lepką"],
                           ["Nie wstawaj z krzesła, tylko spokojnie", "Poczekaj tu na mnie i cicho"]],
                    wspolny="Posłuchaj mnie, teraz", po=[["rybaka jest pełna ryb", "pająka wisi w kącie"],
                                          ["cicho i słuchaj nauczyciela", "na krześle i czekaj"]]),
 "straż/strasz": dict(przed=[["Do pożaru szybko przyjechała", "Porządku w mieście pilnuje miejska"],
                             ["Dziecko się boi, więc go nie", "Nie krzycz tak głośno i nas nie"]],
                      wspolny="Posłuchaj mnie, teraz", po=[["pożarna gasi ogień", "miejska pilnuje porządku"],
                                            ["ptaki, żeby odleciały", "go duchem i ciemnością"]]),
 "marzę/mażę": dict(przed=[["O wakacjach nad ciepłym morzem od dawna", "O nowym rowerze całymi dniami"],
                           ["Białą kredą po tablicy", "Kolorowymi flamastrami po kartce"]],
                    wspolny="Dzisiaj rano ja", po=[["o podróży dookoła świata", "żeby zostać lekarzem"],
                                       ["kredą po czarnej tablicy", "farbą po białej ścianie"]]),
 "wierzę/wieżę": dict(przed=[["W to, co mówisz, naprawdę", "W jego uczciwość bardzo mocno"],
                             ["Król zbudował przy zamku wysoką", "Dziecko ustawiło z klocków"]],
                      wspolny="Mimo wszystko dziś", po=[["że wszystko będzie dobrze", "w twoje szczere słowa"],
                                           ["zamku odnowią malarze", "kościoła oglądali turyści"]]),
 "szef/szew": dict(przed=[["Podwyżkę przyznał pracownikom nowy", "W firmie wszystkimi rządzi surowy"],
                          ["Krawcowa zrobiła na spodniach równy", "Chirurg założył na ranę"]],
                   wspolny="Myślę, że to jest", po=[["całej firmy, słuchaj go", "kuchni w drogiej restauracji"],
                                           ["na spodniach od krawcowej", "na ranie po operacji"]]),
 "blok/blog": dict(przed=[["Na osiedlu zbudowano wysoki", "Mieszkamy na czwartym piętrze, to nasz"],
                          ["W internecie o gotowaniu prowadzę", "O podróżach codziennie piszę swój"]],
                   wspolny="Myślę, że to jest", po=[["mieszkalny na naszym osiedlu", "z windą i czterema piętrami"],
                                           ["o gotowaniu w internecie", "podróżniczy, piszę go codziennie"]]),
 "wasz/waż": dict(przed=[["Ten samochód nie jest nasz, tylko", "Oddajcie klucze, bo ten dom nie jest"],
                         ["Zanim kupisz jabłka, zawsze je", "Mów ostrożnie i każde słowo"]],
                  wspolny="Posłuchaj mnie, teraz", po=[["pociąg odjeżdża z peronu", "dom jest bardzo ładny"],
                                        ["jabłka na dużej wadze", "ostrożnie każde słowo"]]),
 "nóż/nuż": dict(przed=[["Do krojenia chleba podaj ostry", "Kucharz naostrzył stalowy"],
                        ["Spróbuj jeszcze raz, a", "Kup los na loterii, a"]],
                 wspolny="Posłuchaj mnie, a", po=[["leży obok widelca", "kuchenny jest bardzo ostry"],
                                   ["się uda wygrać", "przyjdzie do nas jutro"]]),
 "grad/grat": dict(przed=[["Podczas burzy z chmury spadł", "Plony na polu zniszczył lodowy"],
                          ["W garażu stoi stary zepsuty", "Ten samochód to zardzewiały"]],
                   wspolny="Myślę, że to jest", po=[["z burzowej chmury", "lodowy, który zniszczył plony"],
                                           ["stary, wyrzuć go na złom", "a nie prawdziwy samochód"]]),
}

# Zdania kontrolne do kroku 0. Zwykłe, bez liczb zapisywanych cyframi.
KONTROLNE = """Dzisiaj od rana pada deszcz i wieje zimny wiatr.
Kupiłam w sklepie chleb, masło i świeże pomidory.
Pociąg do Gdańska odjeżdża z drugiego peronu.
Moja siostra pracuje w szpitalu jako pielęgniarka.
Proszę zamknąć okno, bo robi się chłodno.
W sobotę pojedziemy do babci na obiad.
Ten film był długi i trochę nudny.
Nauczycielka sprawdziła wszystkie zeszyty uczniów.
Na stole leży książka o historii Polski.
Wieczorem lubię słuchać spokojnej muzyki.
Dzieci bawią się na placu przed szkołą.
Zadzwoń do mnie, kiedy wrócisz do domu.
Lekarz powiedział, że trzeba więcej spacerować.
Samolot wylądował z godzinnym opóźnieniem.
Nowy most połączył oba brzegi rzeki.
W ogrodzie zakwitły pierwsze wiosenne kwiaty.
Sąsiad naprawił nam zepsuty rower.
Jutro zaczynamy remont kuchni i łazienki.
Młodzi muzycy zagrali piękny koncert.
Rząd przedstawił projekt nowej ustawy.
Nie pamiętam, gdzie położyłem okulary.
W górach spadło dużo śniegu.
Kelner przyniósł rachunek i dwie kawy.
Ta droga prowadzi prosto do lasu.""".splitlines()


def wyraznie_rozne(pairs, rng):
    """Te same słowa połączone inaczej: tyle samo głosek i na każdym miejscu inna."""
    from mowa import units
    u = {w: units(w + ".") for p in pairs for w in p.split("/")}
    result, free = [], [p.split("/")[1] for p in pairs]
    for i in rng.permutation(len(pairs)):
        a = pairs[i].split("/")[0]
        fit = [b for b in free if len(u[a]) == len(u[b]) and all(x != y for x, y in zip(u[a], u[b]))]
        if fit:
            b = fit[rng.integers(len(fit))]
            free.remove(b)
            result.append(f"{a}/{b}")
    return sorted(result)


def podziel():
    from mowa import phonemes, units
    rng = np.random.default_rng(20261231)

    def losuj(pairs, n):
        free = [p for p in pairs if p not in Z_POLECENIA]
        work = {free[i] for i in rng.permutation(len(free))[:n]}
        return [p for p in pairs if p in work], [p for p in pairs if p not in work]
    result = {"robocze": {"podobne": {}}, "końcowe": {"podobne": {}}}
    for name, pairs in (("początek", POCZATEK), ("środek", SRODEK), ("koniec", KONIEC)):
        for p in pairs:
            a, b = (units(w + ".") for w in p.split("/"))
            d = [i for i in range(len(a)) if a[i] != b[i]]
            place = "początek" if d == [0] else "koniec" if d == [len(a) - 1] else "środek"
            assert len(a) == len(b) and len(d) == 1 and place == name, p
        result["robocze"]["podobne"][name], result["końcowe"]["podobne"][name] = losuj(pairs, ROBOCZYCH_PAR)
    result["robocze"]["tak_samo"], result["końcowe"]["tak_samo"] = losuj(list(TAK_SAMO), ROBOCZYCH_BRZMIACYCH_TAK_SAMO)
    for p in TAK_SAMO:
        a, b = p.split("/")
        assert phonemes(a + ".") == phonemes(b + "."), p
    words = {k: {w.lower() for group in (*v["podobne"].values(), v["tak_samo"]) for p in group for w in p.split("/")} for k, v in result.items()}
    assert not words["robocze"] & words["końcowe"], words["robocze"] & words["końcowe"]
    for v in result.values():
        flat = [w for g in v["podobne"].values() for p in g for w in p.split("/")]
        assert len(flat) == len(set(flat))
        v["rozne"] = wyraznie_rozne([p for g in v["podobne"].values() for p in g], rng)
    return result


if __name__ == "__main__":
    data = podziel()
    Path(__file__).with_name("slowa.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print({k: ({a: len(b) for a, b in v["podobne"].items()}, len(v["rozne"]), len(v["tak_samo"])) for k, v in data.items()})
