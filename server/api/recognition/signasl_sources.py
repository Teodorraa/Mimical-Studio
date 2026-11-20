from __future__ import annotations

SIGNASL_VIDREFS: dict[str, str] = {
    # Alphabet
    "a": "l93ttye86c",
    "f": "gpogljtucn",
    "k": "vbnj34s7g4",
    "r": "bgjlnba0uz",
    "w": "uzumydfhfg",
    # Greetings
    "hello": "ns3nvo9mpj",
    "goodbye": "1jqvdn4kow",
    "thank_you": "pdmmfefdff",
    "please": "nti5jzikz6",
    "sorry": "thdxo8twup",
    # Yes & No
    "yes": "pqgak01sun",
    "no": "0vycdillx8",
    "maybe": "byblzeix7t",
    # Numbers 1-5
    "one": "mxwf7kphpz",
    "two": "9kxdliygm5",
    "three": "vqnue9bgxe",
    "four": "kxamml6ogh",
    "five": "hf91kna1ai",
    # Numbers 6-10
    "six": "ljij2w0mxs",
    "seven": "ovak0dmbuq",
    "eight": "8zew4o1lrb",
    "nine": "wmywtcyb4j",
    "ten": "jnpdtpmo9l",
    # Family
    "mother": "xhumgambd0",
    "father": "wg99m7o6om",
    "brother": "shmgffyrlm",
    "sister": "cj5wxieev1",
    "friend": "y0copmlysx",
    # Colors
    "red": "vhxdhxljbc",
    "blue": "fxqwepxm7j",
    "green": "k0p9cpqpzy",
    "yellow": "yxvqepltwd",
    "white": "zspnng9zo5",
    "black": "vkokqksf6v",
    # Feelings
    "happy": "upqz5ebm4n",
    "sad": "idzih4ih1g",
    "angry": "0twdyiqkgd",
    "tired": "pjvijjq1zx",
    "love": "tej0m2zew3",
    # Common Questions
    "what": "7ou1bjsait",
    "where": "sibioxossa",
    "who": "oco0msxi7x",
    "when": "awxr8ofuol",
    "how": "8ksemb7sgk",
    # Food & Drink
    "eat": "kpyrqtjqsr",
    "drink": "bhmijdp3cz",
    "water": "zx36azvpcf",
    "more": "qyegtcfc7a",
    "finished": "24ghxkesl4",
    # Asking for Help
    "help": "shpdlzz5rp",
    "stop": "h7gy7mrrjr",
    "wait": "oxrmaeaxsl",
    "understand": "ibnpmkklcq",
}

SIGNASL_WIDGET_URL_TEMPLATE = "https://embed-api.signasl.org/widgethtml/{vidref}?wordhint={wordhint}"
SIGNASL_SIGN_PAGE_URL_TEMPLATE = "https://www.signasl.org/sign/{wordhint}"


def get_signasl_vidref(sign_name: str) -> str | None:
    normalized = (sign_name or "").strip().lower().replace("-", "_").replace(" ", "_")
    return SIGNASL_VIDREFS.get(normalized)


def get_signasl_word_hint(sign_name: str) -> str:
    normalized = (sign_name or "").strip().lower().replace("-", "_").replace(" ", "_")
    return normalized.replace("_", "-")


def get_signasl_widget_url(sign_name: str) -> str | None:
    vidref = get_signasl_vidref(sign_name)
    if not vidref:
        return None
    return SIGNASL_WIDGET_URL_TEMPLATE.format(
        vidref=vidref,
        wordhint=get_signasl_word_hint(sign_name),
    )


def get_signasl_sign_page_url(sign_name: str) -> str:
    return SIGNASL_SIGN_PAGE_URL_TEMPLATE.format(wordhint=get_signasl_word_hint(sign_name))
