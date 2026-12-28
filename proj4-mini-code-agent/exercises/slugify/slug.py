def legacy_slug(s: str) -> str:
    return s.strip().lower().replace(" ", "_")


def slugify(s: str) -> str:
    return s.strip().lower().replace(" ", "-")
