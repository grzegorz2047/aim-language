# Zegar cofnął się po zapisie

W [relacji na r/DreamlightValley z 26 grudnia 2026](https://www.reddit.com/r/DreamlightValley/comments/1ytupvo/war_is_over/) użytkownik opisuje omyłkowe ustawienie przyszłej daty. Po powrocie do właściwej daty nie mógł m.in. zbierać plonów i robić zakupów. Źródło sprawdzono 28 grudnia 2026 czasu polskiego. To relacja użytkownika. W AIM podobny problem dotyczy ważności wpisu w profilu wyjazdów.

## Spróbuj lokalnie

Uruchom w katalogu repozytorium z zainstalowanymi zależnościami AIM.

```sh
python examples/use11/zegar.py
python examples/use11/zegar.py --akcja wycofaj --engine onnx
```

[Demonstrator](../examples/use11/zegar.py) tworzy profil w katalogu tymczasowym i otwiera go ponownie z kontrolowanym czasem. Zegar urządzenia i Twoje profile pozostają bez zmian. Model pytań `Chat` korzysta domyślnie z SafeTensors. Opcja `--engine onnx` uruchamia te same wagi w ONNX. Za ważność wpisów odpowiada kod profilu.

1. O 12:00 UTC operator zatwierdza Gdańsk jako domyślny wyjazd na dobę. Na pytanie „Wyjazd?” AIM podaje 08:15 z przykładowego planu.
2. Przy 10:00 UTC zapis zgody pochodzi z przyszłości. AIM ostrzega o zegarze. Nadal możesz sprawdzić `/pamiec` i termin ważności.
3. Przy 12:01 UTC odpowiedź 08:15 wraca, jeśli zachowano wpis. Po jego usunięciu AIM pyta, o który wyjazd chodzi.
4. Dokładnie dobę po zapisie nawet zachowany wpis wygasa. Cofnięcie zegara nie daje dodatkowych dwóch godzin.

Opcja `--akcja` określa, co wykonać przy błędnej godzinie.

| Wartość | Działanie |
|---|---|
| `zostaw` | Tylko przegląd wpisu, domyślnie. |
| `zapomnij` | `/zapomnij domyslny` usuwa domyślny wyjazd. |
| `wycofaj` | `/wycofaj ID` usuwa wpis według identyfikatora widocznego w pamięci. |
| `usun` | `/wyczysc` i osobne `/usun profil` usuwają cały profil demonstracyjny. |

W swoim profilu sprawdź najpierw datę i godzinę urządzenia. Usunięcie pojedynczego wpisu pozostawia historię, więc ostrzeżenie może trwać do przywrócenia poprawnego czasu. AIM wykrywa sprzeczność ze znacznikiem w historii, ale samodzielnie nie ustala rzeczywistej godziny.

Testy uruchom poleceniem `python -W error -m unittest tests.test_zegar`.
