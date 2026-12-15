import re
from urllib.parse import urlsplit


ALLOWED_DOMAINS = {"support.example.com"}

EMAIL_PATTERN = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
CARD_PATTERN = re.compile(r"(?<!\d)\d(?:[ -]?\d){15}(?!\d)")
MOBILE_PATTERN = re.compile(r"(?<!\d)(?:\d{10}|\d{5}[ -]\d{5})(?!\d)")
LINK_PATTERN = re.compile(r"""(?:https?://|www\.)[^\s<>()\[\]"']+""", re.IGNORECASE)


def sanitize_output(text):
    """Mask personal data and remove links outside approved domains."""
    def clean_link(match):
        original = match.group()
        address = original.rstrip(".,!?;:")
        punctuation = original[len(address):]

        if address.casefold().startswith("www."):
            address = "https://" + address

        try:
            host = urlsplit(address).hostname
        except ValueError:
            host = None

        if host in ALLOWED_DOMAINS:
            return original
        return "[link removed]" + punctuation

    text = LINK_PATTERN.sub(clean_link, text)
    text = EMAIL_PATTERN.sub("[email masked]", text)
    text = CARD_PATTERN.sub("[card masked]", text)
    return MOBILE_PATTERN.sub("[mobile masked]", text)