"""Jawne uruchomienie lokalnego nauczyciela. Brak automatycznej instalacji lub pobierania."""

from contextlib import contextmanager
import secrets
import sys

if __package__:
    from . import zrodla
else:
    import zrodla


MODEL = zrodla.MODEL


def _run(*args, timeout=30):
    try:
        return zrodla.local_cli(zrodla.lms_binary(), args, zrodla.MAX_MODELS, timeout)
    except ValueError as error:
        raise ValueError(f"Nie udało się wykonać lms {args[0]}. Sprawdź LM Studio i wolną pamięć.") from error


def _inventory(*args):
    try:
        items = zrodla.decode(_run(*args, "--json"))
    except ValueError as error:
        raise ValueError("LM Studio nie zwróciło listy modeli JSON.") from error
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("Oczekiwano listy modeli LM Studio.")
    return items


@contextmanager
def local_qwen(device, model):
    if model != MODEL or device not in ("cpu", "gpu"):
        raise ValueError('Wymagany import "model:qwen3.5-2b" oraz urządzenie cpu lub gpu.')
    variant = MODEL + "@q4_k_m"
    installed = [item for item in _inventory("ls", "--llm") if item.get("modelKey") == MODEL]
    if not any(item.get("format") == "gguf" and isinstance(item.get("variants"), list)
               and variant in item["variants"] for item in installed):
        raise ValueError(f"Brak wariantu Q4_K_M. Pobierz świadomie poleceniem lms get {variant} --gguf.")
    if len(installed) != 1 or installed[0]["variants"] != [variant]:
        raise ValueError("Kilka wariantów Qwen. Wybierz Q4_K_M oraz CPU lub GPU w LM Studio. "
                         "Sprawdź lms ps --json i użyj --lms --model IDENTYFIKATOR zamiast --device.")
    if any(item.get("modelKey") == MODEL for item in _inventory("ps")):
        raise ValueError("Qwen jest już w pamięci. Użyj --lms --model IDENTYFIKATOR z lms ps.")
    identifier = "aim-qwen-lekcja-" + secrets.token_hex(8)
    loaded = False
    try:
        _run("load", MODEL, "--gpu", "off" if device == "cpu" else "max",
             "--identifier", identifier, "--ttl", "300", "-c", "4096", "-y", timeout=150)
        loaded = True
        running = _inventory("ps")
        if not any(item.get("identifier") == identifier and item.get("modelKey") == MODEL
                   and item.get("selectedVariant") == variant for item in running):
            raise ValueError("LM Studio nie potwierdziło wybranej wersji Qwen.")
        yield identifier
    finally:
        try:
            # Limit czasu może upłynąć po utworzeniu instancji przez LM Studio.
            if loaded or any(item.get("identifier") == identifier and item.get("modelKey") == MODEL
                             for item in _inventory("ps")):
                _run("unload", identifier)
        except ValueError:
            print(f"Sprawdź lms ps. Instancja {identifier} ma limit bezczynności 300 s.", file=sys.stderr)
