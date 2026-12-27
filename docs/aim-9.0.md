# AIM 9.0 • Tekst, otwarte wagi i własne poprawki

**Stabilny interfejs wiersza poleceń** obejmuje przygotowanie danych, analizę i wybór poprawek, obsługę kolejek, budowanie modeli i zarządzanie ich wersjami. **Notatnik i sieć kontekstowa są eksperymentalne.** Korekta wymaga sprawdzenia. W konsoli i oknie domyślnie działa metoda n-gramowa.

## Pierwsze trzy minuty

Po [instalacji](cli.md) otwórz konsolę w głównym katalogu projektu. Użyj poniższych komend albo zastąp `aim` przez `python aim.py`.

```sh
aim text scan examples/text9/notatka.txt
aim build examples/text9/context.aim
aim inspect examples/text9/context.model
aim text scan examples/text9/notatka.txt --model examples/text9/context.model --method network --backend onnx
```

Pierwszy skan czyta gotową, niewielką wersję demonstracyjną. Potem [deklaracja .aim](../examples/text9/context.aim) tworzy nowy katalog obok źródła, ze słownikiem, jawnymi wagami, modelem ONNX i opisem zasobów. Inspektor pokazuje wersję i raport. Przy powtórzeniu budowy wybierz nową nazwę przez `aim text build examples/text9/context.aim -o drugi-model`. Ostatnia komenda uruchamia ranking sieciowy. W zdaniu o sądzie sprawdź sugestię **sąd**. W zdaniu o ogrodzie zostaw **sad**.

Model ONNX otrzymuje indeksy czterech sąsiednich wyrazów i najwyżej ośmiu wariantów. Przygotowanie tekstu, odtwarzanie pozycji, zasady chroniące oryginał oraz zgoda na zmianę pozostają w wykonawcy. Jeśli przenosisz program, skopiuj cały katalog. Przeniesienie samej sieci nie wystarczy do analizy dowolnego pliku TXT.

## Wybierz zadanie

- [Sprawdź własną notatkę, wybierz poprawki lub wznów kolejkę](tekst-edytor.md). Zgoda na poprawkę dotyczy tylko tej zmiany tekstu.
- [Uruchom eksperymentalny Notatnik](notatnik.md) przez `aim text studio`. Wymaga Tk. Do pracy offline wystarczy zainstalowana paczka.
- [Wytrenuj model](tekst-model.md), [sprawdź go w przeglądarce](tekst-web.md) i [naucz go na zaakceptowanych parach](tekst-strojenie.md).
- [Przejdź dwie rundy nauki](pomysly/pokolenia.md) i wróć do poprzednich wag. Każda runda korzysta z osobnych przykładów. Program nie traktuje własnej odpowiedzi jako prawidłowej bez potwierdzenia.

## Wyjaśnienie decyzji

Niezależnie od edytora, w programach `decide` działa nowe [polecenie aim why](dlaczego-nie.md) zaproponowane przez Claude’a. Gdy nie ma wyniku, pozwala wskazać ograniczenie, które zablokowało rozwiązanie. Dla krótkiej listy propozycji zakres wniosku obejmuje tylko tę listę.

## Wynik oceny i granice wydania

Autorski demonstrator przeszedł 12 jawnych par. Na osobnej próbie 3648 publicznych wypowiedzi większy model badawczy nie spełnił kryteriów jakości dla metody domyślnej. Wybraliśmy prostszy wariant. [Pomiar jakości i ograniczenia](ocena-9.md) podaje konkretne błędy i wyniki dla każdej metody.

[Protokół oceny z udziałem użytkowników](proba-uzytkownikow.md) jest gotowy. Nie ma jeszcze wyników sesji ludzi. Nie deklarujemy oszczędności czasu pracy z edytorem. Jakość klasyfikacji zadań i trafność poprawiania tekstu to oddzielne kwestie. [Testy każdego etapu i migracja](../conformance/9.0.md).
