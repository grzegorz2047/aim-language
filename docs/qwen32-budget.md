# Qwen2.5-32B-Instruct · plan pamięci

[English](en/qwen32-budget.md)

To narzędzie uzupełnia [przewodnik po Qwen2.5 32B z wagami IQ1_M](qwen2-iq32.md).

[Narzędzie](../tools/qwen4/qwen32_budget.py) liczy rozmiary dla jednego profilu `Qwen2.5-32B-Instruct.i1-IQ1_M.gguf` i jednej sesji. Działa bez pliku wag, sterownika GPU i sieci. W katalogu repozytorium wykonaj w Windows poniższe polecenie.

~~~bat
python tools/qwen4/qwen32_budget.py --windows --context 256 --ubatch 16 --gpu-layers 32 48 56 64
~~~

`--windows` odczytuje dostępną pamięć fizyczną i pozostały limit zadeklarowanej pamięci systemu w danej chwili. Pomiń tę opcję na innych systemach. Raport JSON na wyjściu podaje bajty. `--tensors` pokazuje nazwę, typ, wymiary w kolejności GGUF, oczekiwane przesunięcie, rozmiar i miejsce wykonania dla każdego z 771 tensorów.

Plik zajmuje 7 932 161 440 B, w tym 7 926 181 888 B wag. Dla każdej pozycji KV w FP16 potrzeba 256 KiB. Przy 256 pozycjach otrzymujemy razem 7 999 270 304 B przed buforami roboczymi. `--context` oznacza liczbę przydzielonych pozycji, również dopełnienie. Uwzględnij je zgodnie z zachowaniem wybranego silnika.

* `--gpu-layers 56` umieszcza na GPU warstwy 8–63 i ich KV. Wagi wejściowe zawsze należą do CPU. Domyślne `--head gpu` umieszcza głowicę Q5_K i końcową normalizację na GPU. Dla głowicy na CPU użyj `--head cpu`. Sprawdź rzeczywiste rozmieszczenie w logu silnika.
* Arc współdzieli RAM. Suma `cpu_bytes` i `gpu_bytes` daje `combined_bytes`. Raz dolicz koszty szczytowe hosta (`--host-extra`), buforów przesyłania (`--staging`) oraz sterownika i buforów GPU (`--gpu-extra`). Ustal je osobno dla każdego podziału, pojemności KV i liczby pozycji w mikropaczce (`--ubatch`). Narzędzie nie zgaduje tych kosztów. Przyjmujemy roboczo minimum 10 GiB wolnego RAM przed próbą oraz 1,5 GiB rezerwy po przydziale.
* `--commit-required` to oszacowany dodatkowy szczyt pamięci zadeklarowanej, który trzeba sprawdzić niezależnie od RAM, zwłaszcza przy mapowaniu plików. Wartość mniejsza niż pamięć KV lub bufory przesyłania jest błędem. Ręczne `--ram-available` i `--commit-available` zastępują odczyt Windows.
* Podaj `--wddm-budget` i `--wddm-usage` z jednego odczytu DXGI dla danego procesu, adaptera i segmentu. Nie sumuj limitów segmentów. Sprawdź `--max-allocation` urządzenia i `--largest-allocation` z rzeczywistego planu buforów. Zakładamy niepodzielone tensory. Sama głowica wymaga 535 265 280 B, a silnik może grupować kilka macierzy w jednym przydziale.

`insufficient` wskazuje przekroczone limity. `unknown` oznacza brak pomiarów. Pola `min_*` obejmują tylko znane koszty. `fits_estimate` oznacza, że wprowadzone założenia mieszczą się w limitach. To wstępna ocena. Przed uruchomieniem trzeba niezależnie sprawdzić plik, przydziały i aktualną rezydentność pamięci. Kod zakończenia 0 oznacza poprawne wyliczenie raportu.
