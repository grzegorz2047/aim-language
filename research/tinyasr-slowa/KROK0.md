# Krok 0: reguła zapisana przed pierwszym uruchomieniem modelu na mowie

Głosy Pipera `gosia`, `darkman` i `mc_speech`, bez losowości (`noise_scale` i `noise_w` równe 0), przy zwykłym tempie.

**Głos odpada z całego badania**, jeśli w 24 zdaniach kontrolnych (`KONTROLNE` w `slowa.py`) model myli więcej niż 15% słów. Liczba pomyłek to najmniejsza liczba słów zamienionych, dodanych i opuszczonych. Wielkość liter i znaki przestankowe się nie liczą.

**Głos odpada z testu A**, jeśli mniej niż 60% z 60 słów roboczych (`slowa.json`, zestaw `robocze`, dział `podobne`) jest zapisanych poprawnie w ramce zdania. Słowo zapisane inaczej, ale brzmiące tak samo (np. kot i kod), liczy się jako poprawne.

Jeśli zostaną mniej niż dwa głosy, raport zacznie się od tego ograniczenia.

**Wycinanie wyników pośrednich** jest dopuszczalne tylko wtedy, gdy na wszystkich 72 zdaniach kontrolnych:

- niezmieniony `model.onnx` daje ten sam tekst i te same numery kroków przy zwykłych ustawieniach i bez optymalizacji,
- pętla pisania odtworzona w `model.py` na wyciętych ramkach daje dokładnie te same numery kroków co plik.
