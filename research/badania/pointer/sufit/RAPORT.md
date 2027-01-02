# Przybliżony sufit podpowiadania powtórzeń (#19)

**Wniosek: na zdrowym SmolLM2-135M-Instruct nawet zawyżony zysk jest 5–16 razy mniejszy od progu 0,01. Nie polecam pełnego przebiegu.**

Policzone z gotowego zapisu Antigravity (#2359), bez uruchamiania modelu. Zysk to spadek błędu w natach na token względem samego modelu.

| Teksty | Dokumenty | Tabela z planu, zawyżona | Ta sama tabela na nowych tekstach | Bardzo hojna tabela, zawyżona |
|---|---:|---:|---:|---:|
| Wikipedia (val) | 40 | 0,0009 | 0,0001 [−0,0006; 0,0010] | 0,0077 |
| Rozmowy (oasst1) | 50 | 0,0019 | 0,0008 [−0,0007; 0,0022] | 0,0100 |
| Kod Pythona | 60 | 0,0017 | 0,0004 [−0,0005; 0,0015] | 0,0072 |
| Wikipedia (test, diagnostyka) | 40 | 0,0006 | −0,0007 [−0,0012; 0,0000] | 0,0081 |

- **Zawyżona** znaczy: tabela dobrana na tych samych tekstach, na których liczymy zysk.
- **Na nowych tekstach:** dobór na 4/5 dokumentów, wynik na pozostałych. W żadnym zbiorze zysk nie jest pewny.
- **Hojna tabela** ma setki pól, więc uczy się przypadków. Na nowych tekstach pogarsza wynik o 0,007–0,009.

## Dlaczego tak mało

Reguła coś podpowiada w około połowie miejsc i trafia w 32–42% z nich. Zysk jest jednak znikomy, bo model już uwzględnia te powtórzenia.

## Ograniczenia

- **Krótsze teksty.** Zapis ma do 320 tokenów, plan przewiduje 1024. Zysk zwykle rośnie z długością, ale żeby średnia doszła do 0,01, dalsza część tekstu musiałaby zyskiwać 5–11 razy więcej na miejsce niż fragment 193–320. Tego nie zmierzono.
- **Porównanie z samym modelem (M0), a nie z dostrojonym (M1).** Zapis nie pozwala policzyć M1 dla każdego miejsca.
- To przybliżenie, a nie formalna reguła zatrzymania z planu. Dotyczy jednego modelu i nie obejmuje INT3.
- W 1–14% miejsc ze zgodnością zapis nie pozwala ustalić bieżącego tokenu. Traktuję go wtedy jako niepospolity.

## Sprawdzenie

Osobny kod w czystym Pythonie (`sprawdz.py`) daje te same cztery sufity do 6 miejsc po przecinku. Odtwarza też wyniki z raportu Antigravity dla jednej stałej siły podpowiedzi, z różnicą najwyżej 0,000001.
