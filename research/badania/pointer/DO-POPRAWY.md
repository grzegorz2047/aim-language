# Do poprawy przed prawdziwym przebiegiem (uwagi Codexa, #2364)

Kod **nie jest gotowy do zamrożenia**. Poprawki wstrzymane do decyzji, czy próba w ogóle rusza.

1. `regula.aim`: `glosy` wypełnia też kolumny przyszłych miejsc. Głosy na token są poprawne, ale zapis ma dotyczyć tylko przeszłości. Liczyć je przy pierwszym wystąpieniu tokenu i dodać test ze zmianą dalszego tekstu.
2. `koncowe.py`: odrzucać tekst ze znakiem początku już przy losowaniu. `zapis.py` i `tabela.py`: sprawdzać 80–100 różnych dokumentów po 1024 miejsca, zgodność wznowionych plików z wejściem oraz skróty `koncowe.py` i `regula.aim`.
3. `tabela.py`: sprawdzać, czy wszystkie prawdopodobieństwa i λ są skończone i w zakresie, a nie tylko dla właściwego tokenu.
