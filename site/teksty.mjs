// Język dokumentacji. Podstawą jest angielski, a każdy inny język ma tu słownik.
// Nowy język wymaga nazwy i słownika tutaj, pliku kurs-xx.json oraz przewodników w docs/xx.
export const languages={en:'English',pl:'Polski'};
const saved='aim-jezyk';

const texts={pl:{
  'Course and documentation · AIM':'Kurs i dokumentacja · AIM',
  'Skip to content':'Przejdź do treści',
  'Contents':'Spis treści',
  'Documentation':'Dokumentacja',
  'Course':'Kurs',
  'Handbook':'Podręcznik',
  'Examples':'Przykłady',
  'Language':'Język',
  'Sections':'Działy',
  'Search the documentation':'Szukaj w dokumentacji',
  'Search for a topic…':'Szukaj tematu…',
  'Lessons and articles':'Lekcje i artykuły',
  'Close the contents':'Zamknij spis treści',
  'AIM course':'Kurs AIM',
  'Loading the lesson…':'Wczytuję lekcję…',
  'Next topics':'Kolejne tematy',
  'Example':'Przykład',
  'Edit code':'Edytuj kod',
  'Copy code':'Kopiuj kod',
  'Edit the AIM code':'Edytuj kod AIM',
  'Input text':'Tekst wejściowy',
  'Input format':'Format danych wejściowych',
  'Fields':'Pola',
  'Text':'Tekst',
  'Bytes':'Bajty',
  '▶  Try the code':'▶  Wypróbuj kod',
  '▶  Run':'▶  Uruchom',
  'Stop':'Przerwij',
  'Reset':'Przywróć',
  'Result':'Wynik',
  'Download the model':'Pobierz model',
  'Run these commands in a terminal, in the project folder.':'Polecenia uruchom w terminalu z katalogu projektu.',
  'How to install AIM':'Jak zainstalować AIM',
  'Filter tests':'Testy filtra',
  'The browser runs the current code in ONNX on ready-made data. Your own input stays unchanged.':'Przeglądarka sprawdzi bieżący kod w ONNX na gotowych danych. Twoje wejście pozostanie bez zmian.',
  'How to write your own tests and check ONNX and SafeTensors in a terminal →':'Jak pisać własne testy i sprawdzać ONNX oraz SafeTensors w terminalu →',
  'How does it work?':'Jak to działa?',
  'Try it yourself':'Spróbuj samodzielnie',
  'Check yourself':'Sprawdź się',
  'Check the answer':'Sprawdź odpowiedź',
  'Read more in the handbook →':'Czytaj więcej w podręczniku →',
  'Navigation after the exercise':'Nawigacja po ćwiczeniu',
  'Your progress':'Twój postęp',
  '{0} of {1} exercises':'{0} z {1} ćwiczeń',
  'No results. Try a shorter word.':'Brak wyników. Spróbuj krótszego hasła.',
  '‹  Previous':'‹  Poprzednia',
  '‹  Home page':'‹  Strona główna',
  'Next  ›':'Następna  ›',
  'Handbook  ›':'Podręcznik  ›',
  'The text contains an incomplete Unicode character.':'Tekst zawiera niepełny znak Unicode.',
  'Enter whole numbers from 0 to 255.':'Podaj liczby całkowite od 0 do 255.',
  'This data is not valid UTF-8 text. The previous format was kept.':'Te dane nie tworzą poprawnego tekstu UTF-8. Zachowano poprzedni zapis.',
  'A text field would change the carriage return characters. The previous format was kept.':'Pole tekstowe zmieniłoby znaki powrotu karetki. Zachowano poprzedni zapis.',
  'Type some text, spaces included':'Wpisz tekst, także ze spacjami',
  'Numbers from 0 to 255':'Liczby od 0 do 255',
  'Input data as bytes':'Dane wejściowe w bajtach',
  'Input data':'Dane wejściowe',
  'Input bytes':'Bajty wejściowe',
  'Type your own text':'Wpisz własny tekst',
  'Interrupted by your change. Run it again.':'Przerwano po zmianie. Uruchom ponownie.',
  'Run · Ctrl + Enter':'Uruchom · Ctrl + Enter',
  'Copied ✓':'Skopiowano ✓',
  'Select and copy':'Zaznacz i skopiuj',
  'No end signal within the step limit.':'Brak sygnału zakończenia w limicie kroków.',
  'Invalid array index.':'Nieprawidłowy indeks tablicy.',
  'The iteration limit of the while loop was exceeded.':'Przekroczono limit iteracji pętli while.',
  'Division by zero in / or %.':'Dzielenie przez zero w działaniu / lub %.',
  'The training label is outside the classes of the model.':'Etykieta uczenia poza zakresem klas modelu.',
  'The adaptive model went outside the float32 range.':'Model adaptacyjny przekroczył zakres float32.',
  'The program stopped.':'Program przerwał działanie.',
  'Checking case {0} of {1} in ONNX…':'Sprawdzam przypadek {0} z {1} w ONNX…',
  'Invalid UTF-8 text. Bytes {0}':'Niepoprawny tekst UTF-8. Bajty {0}',
  '{0} ✓ Match':'{0} ✓ Zgodny',
  '{0} ✗ Difference':'{0} ✗ Różnica',
  'Input':'Wejście',
  'Expected':'Oczekiwano',
  'Received':'Otrzymano',
  '{0}/{1} match':'{0}/{1} zgodnych',
  'Enter at most 4096 bytes from 0 to 255.':'Podaj maksymalnie 4096 bajtów od 0 do 255.',
  'The code limit is 64 KiB.':'Limit kodu wynosi 64 KiB.',
  'Compiling…':'Kompiluję…',
  'Downloading the local WebAssembly compiler…':'Pobieram lokalny kompilator WebAssembly…',
  'Run programs with several inputs in the Playground.':'Programy z wieloma wejściami uruchom w Playground.',
  'Running the ONNX model…':'Uruchamiam model ONNX…',
  'Computed on your device':'Wykonano lokalnie',
  'Filter tests need a sequential program.':'Testy filtra wymagają programu sekwencyjnego.',
  '{0} of {1} cases failed. See the results below.':'Nie powiodło się {0} z {1} prób. Sprawdź wyniki poniżej.',
  'The model stopped with status {0}.':'Model przerwał działanie, status {0}.',
  'No result':'Brak wyniku',
  'Empty text':'Pusty tekst',
  'Interrupted.':'Przerwano.',
  'Choose an answer first.':'Najpierw wybierz odpowiedź.',
  'Correct! {0}':'Dobrze! {0}',
  'Try again. {0}':'Spróbuj jeszcze raz. {0}',
  'Lesson {0} of {1}':'Lekcja {0} z {1}',
  'Check {0} cases':'Sprawdź {0} przypadków',
  'Open the app →':'Otwórz aplikację →',
  'Your changes stay until you reload or close this tab.':'Zmiany pozostaną do odświeżenia lub zamknięcia karty.',
  '‹  List of articles':'‹  Spis artykułów',
  'Source on GitHub':'Źródło na GitHubie',
  'This article has not been translated yet.':'Ten artykuł nie ma jeszcze tłumaczenia.',
  'Search titles and content…':'Wyszukaj w tytułach i treści…',
  'Search the handbook':'Przeszukaj podręcznik',
  'AIM handbook':'Podręcznik AIM',
  '{0} articles. Find a command, an example, a format description or a release plan.':'{0} artykułów. Znajdź polecenie, przykład, opis formatu albo plan wydania.',
  'Results · {0}':'Wyniki · {0}',
  'On this page':'Na tej stronie',
  'Could not download {0}':'Nie udało się pobrać {0}',
  'Could not open the course. Reload the page.':'Nie udało się otworzyć kursu. Odśwież stronę.',
  'Message in Polish: {0}':'{0}',
  'The first run may take more than ten seconds.':'Pierwsze uruchomienie może potrwać kilkanaście sekund.',
  'A project from AIM Lab':'Projekt z AIM Lab',
  'Find sound in a long recording →':'Znajdź dźwięk w długim nagraniu →',
  // Pola liczbowe lekcji.
  'Reading 1':'Pomiar 1','Reading 2':'Pomiar 2','Reading 3':'Pomiar 3','Reading 4':'Pomiar 4',
  'All seats':'Wszystkie miejsca','Taken seats':'Zajęte miejsca',
  'Temperature (°C)':'Temperatura (°C)',
  'Number of items':'Liczba sztuk','Items per pack':'Sztuk w paczce',
  'City number':'Numer miasta','Sound level':'Poziom dźwięku','Detection threshold':'Próg wykrycia',
  'Strip (cm)':'Listwa (cm)','Piece A (cm)':'Odcinek A (cm)','Piece B (cm)':'Odcinek B (cm)',
  '{0}: enter a number.':'{0} — wpisz liczbę.',
  '{0}: enter a whole number.':'{0} — wpisz liczbę całkowitą.',
  '{0}: enter a number with at most one decimal place, for example -2.3.':'{0} — wpisz liczbę z najwyżej jedną cyfrą po przecinku, np. -2,3.',
  '{0}: enter a number from {1} to {2}.':'{0} — wpisz liczbę od {1} do {2}.',
  'This lesson has no number form.':'Ta lekcja nie ma formularza liczbowego.',
  'Wrong number of fields. Expected {0}.':'Nieprawidłowa liczba pól. Oczekiwano {0}.',
  'Wrong number of bytes. Expected {0}.':'Nieprawidłowa liczba bajtów. Oczekiwano {0}.',
  'Every byte must be a whole number from 0 to 255.':'Każdy bajt musi być liczbą całkowitą od 0 do 255.',
  'The data is outside the range of the field {0}.':'Dane poza zakresem pola {0}.',
  // Komunikaty modułów używanych też na polskich stronach.
  'Compilation is taking more than 90 s. Check your connection or shorten the program.':'Kompilacja trwa ponad 90 s. Sprawdź połączenie lub skróć program.',
  'Could not load the compiler.':'Nie udało się załadować środowiska kompilatora.',
  'More than 30 seconds have passed. Try giving less data.':'Przekroczono 30 sekund. Spróbuj podać mniej danych.',
  'Could not start WebAssembly. Check your browser version.':'Nie udało się uruchomić WebAssembly. Sprawdź wersję przeglądarki.',
  'Wait until the previous program ends.':'Poczekaj na zakończenie poprzedniego programu.'
}};

export function translate(lang,key,...values){
  const text=lang==='en'?key:texts[lang]?.[key]??key;
  return text.replace(/\{(\d)\}/g,(_,i)=>String(values[i]));
}
export const known=(lang,key)=>lang==='en'||Object.hasOwn(texts[lang],key);

// Kompilator i silnik strony piszą po polsku. Znane zdania tłumaczymy, resztę podajemy jako cytat.
export function fromPolish(lang,message){
  if(lang==='pl')return message;
  const key=Object.keys(texts.pl).find(k=>k!=='Message in Polish: {0}'&&texts.pl[k]===message);
  return key?translate(lang,key):translate(lang,'Message in Polish: {0}',message);
}

export function choose(preferred){
  for(const tag of preferred||[]){
    const lang=String(tag).toLowerCase().split('-')[0];
    if(Object.hasOwn(languages,lang))return lang;
  }
  return 'en';
}
export function remembered(){
  try{const lang=localStorage.getItem(saved);return Object.hasOwn(languages,lang||'')?lang:null}catch{return null}
}
export function remember(lang){try{localStorage.setItem(saved,lang)}catch{}}
export const detect=()=>remembered()||choose(navigator.languages?.length?navigator.languages:[navigator.language]);
