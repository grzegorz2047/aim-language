# AIM Lab · Czy kolejna poprawka pomaga?

Te polecenia działają w katalogu repozytorium z zainstalowanymi zależnościami projektu.

```console
python demos/poprawki22/badanie.py --question "Gdzie odebrać paczkę dla brata?"
python demos/poprawki22/badanie.py --lessons 5 --question "Kiedy odbiór odpadów?"
python demos/poprawki22/badanie.py --details
python -m unittest discover -s tests -p test_poprawki22.py
```

W trybie `--question` każda metoda może zaproponować jeden cel. `null` wśród opcji oznacza „Żaden z tych celów”. Program nie zapisuje pytania ani nie aktualizuje projektu. Korzystaj z fikcyjnych danych, ponieważ powłoka może zachować historię poleceń.

Bez parametrów dostaniesz skrócony raport. `--details` dodaje przewidywania w kolejności [próby syntetycznej](proba.json). Modele i kopia wypożyczalni powstają w katalogu tymczasowym. Skrypt nie potrzebuje sieci.

[Program AIM](podpowiedz.aim) importuje wygenerowane lokalnie wagi. Skrypt przygotowuje 256 cech pytania i sprawdza klasyfikację po eksporcie do obu formatów. [Instrukcja oraz wyniki badania](../../docs/badanie-22.md) wyjaśniają, dlaczego samo zapamiętanie lekcji nie wystarczy do podmiany modelu.
