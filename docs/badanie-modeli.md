# Z jakich modeli AI korzystają użytkownicy?

**Stan odczytu na 27 grudnia 2026 r.** Według ruchu w serwisach WWW najpopularniejszym produktem konwersacyjnym w Polsce i na świecie był ChatGPT. W tygodniowym rankingu konkretnych modeli na OpenRouter prowadził DeepSeek V4.1 Flash 1214 pod względem przetworzonych tokenów. Ankietowani programiści najczęściej wymieniali dwóch dostawców modeli, Anthropic i OpenAI. Każdy pomiar odpowiada na inne pytanie. Nie ma tu podstaw do wskazania konkretnej wersji modelu, z której korzysta najwięcej osób na wszystkich platformach.

## Gdzie ludzie korzystają z AI?

| Pomiar | Okres | Wynik |
|---|---|---|
| Wizyty na stronach z kategorii chatbotów i narzędzi AI w Polsce | listopad 2026, aktualizacja 1 grudnia | Pierwsze trzy domeny to chatgpt.com, gemini.google.com i claude.ai. [Similarweb dla Polski](https://www.similarweb.com/top-websites/poland/ai-chatbots-and-tools/) |
| Ta sama kategoria na świecie | listopad 2026, aktualizacja 1 grudnia | Te same trzy domeny w tej kolejności. Czwarta to chat.deepseek.com. [Similarweb dla świata](https://www.similarweb.com/top-websites/ai-chatbots-and-tools/) |
| Miesięcznie aktywni użytkownicy aplikacji mobilnych | sierpień 2026, raport z 5 października | W danych Sensor Tower analizowanych przez a16z ChatGPT miał ok. 2,5 razy tylu aktywnych użytkowników co Gemini i 14 razy tylu co Claude. [Raport konsumencki a16z, wydanie 7](https://a16z.com/100-gen-ai-apps-7/) |

Wizyty w przeglądarce obejmują powroty tej samej osoby. Aplikacje mobilne mają odrębny pomiar. Wyników nie sumuję. W jednym produkcie może działać wiele modeli, a użytkownik może wcale nie wybierać konkretnej wersji. Produkty wbudowane w inne usługi również mogą nie pojawić się osobno w takim rankingu.

## Jakie konkretne modele przetwarzają najwięcej danych?

[Ranking OpenRouter](https://openrouter.ai/rankings) pokazywał w odczycie z 27 grudnia dane tygodniowe do **26 grudnia 2026 r.** Pierwsze trzy pozycje miały etykiety DeepSeek V4.1 Flash 1214, DeepSeek V4.1 Flash 1017 i DeepSeek V4.1 Flash. Przetworzyły odpowiednio ok. 110 bln, 29,6 bln i 10,7 bln tokenów. Zostawiam nazwy wersji tak, jak wystąpiły w rankingu. To strona dynamiczna, więc późniejsze odczyty będą inne.

To ruch za pośrednictwem API jednego operatora. Jeden program przetwarzający długie dokumenty może zużyć więcej tokenów niż tysiące krótkich rozmów. Ten pomiar nie pozwala obliczyć liczby osób, udziału we wszystkich aplikacjach ani jakości odpowiedzi.

## Jakich dostawców wskazują programiści?

[Stack Overflow Developer Survey 2026](https://survey.stackoverflow.co/2026/technology/data/llm) pytało o dostawców modeli językowych używanych do pracy w poprzednim roku. Wśród 11 895 odpowiedzi Anthropic wskazało 74,6%, OpenAI 74,3%, Google AI 54,5%, Microsoft 26,4%, DeepSeek 18,9% i Alibaba Qwen 10,1%. Można było wybrać kilka odpowiedzi. Mała różnica między dwoma pierwszymi wynikami nie uzasadnia wniosku o dominacji jednego dostawcy na całym rynku.

Według [metodologii Stack Overflow](https://survey.stackoverflow.co/2026/methodology) ankietę zbierano od 23 czerwca do 5 sierpnia 2026 r. To deklaracje uczestników badania. Nie wynika z nich, ile wywołań wykonali ani z których konkretnych wersji korzystali najczęściej.

## Dlaczego w AIM Lab 06 powstał organizer notatek?

Same rankingi nie mówią, co warto zbudować. Sprawdziłem więc także **rodzaj pracy wykonywanej przez użytkowników**.

- [OpenAI Signals z 6 sierpnia 2026 r.](https://openai.com/index/how-the-world-is-putting-chatgpt-to-work/) wymienia praktyczne porady, pisanie i szukanie informacji wśród głównych zastosowań ChatGPT. W kontekście pracy przygotowanie wyniku, m.in. edycja i analiza, występowało ponad dwukrotnie częściej niż poza pracą. Dane pochodzą z planów indywidualnych ChatGPT.
- W starszym badaniu [How People Use ChatGPT z 15 września 2025 r., str. 3](https://cdn.openai.com/pdf/a253471f-8260-40c6-a2cc-aa93fe9f142e/economic-research-chatgpt-usage-paper.pdf#page=3) około dwóch trzecich próśb z kategorii pisania dotyczyło przetwarzania dostarczonego tekstu. Główna próba obejmowała wiadomości od maja 2024 do czerwca 2025. To historyczny kontekst jednego produktu z automatyczną klasyfikacją wypowiedzi.

Wybrałem częsty rodzaj pracy z tekstem i zawęziłem go do sprawdzalnej czynności. [Po spotkaniu](laboratorium-6.md) porządkuje polskie wypowiedzi, zachowuje ich brzmienie i pozwala poprawić każdą sugestię. Można je porównać z materiałem źródłowym przed skopiowaniem listy. To mój wybór projektowy. Powyższe badania nie mierzyły konkretnie popularności porządkowania polskich notatek. Aplikacja używa własnego małego modelu AIM i działa bez kont u wymienionych dostawców.
