"""Way back to the AIM site for our own published pages. The public exporters stay free of links."""

LINK = ('<a href="https://grzegorz2047.pl/aim-language/" aria-label="AIM, strona główna" '
        'style="display:inline-block;padding:8px 0;color:inherit;font-weight:650;text-decoration:none">← AIM</a>')


def with_home(page, before, after):
    """Put the link in place of {home} in `after`. The exporter's header must match exactly once."""
    if page.count(before) != 1:
        raise ValueError("Zmieniono nagłówek eksportera. Popraw miejsce odnośnika do strony głównej.")
    return page.replace(before, after.replace("{home}", LINK))
