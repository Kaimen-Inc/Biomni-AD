__version__ = "1.0.0"

import argparse
import json
import re
import sys

# Strict ASCII SemVer 2.0.0 release syntax: MAJOR.MINOR.PATCH with optional
# dot-numbered alpha/beta/rc pre-release suffix (e.g. 1.0.0 or 1.1.0-rc.1).
_SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-(alpha|beta|rc)\.(0|[1-9][0-9]*))?$")


def validate_semver(version: str) -> tuple[str, bool]:
    """Validate ``version`` against strict SemVer and return ``(version, is_prerelease)``."""
    if not isinstance(version, str):
        raise ValueError(f"Invalid SemVer version {version!r}; expected a string")
    match = _SEMVER_RE.fullmatch(version)
    if match is None:
        raise ValueError(
            f"Invalid SemVer version {version!r}; expected MAJOR.MINOR.PATCH (optional -alpha.N/-beta.N/-rc.N)"
        )
    return version, match.group(4) is not None


def verify_release_tag(tag: str, expected_version: str = __version__) -> tuple[str, bool]:
    """Verify git tag ``vX.Y.Z`` matches ``expected_version`` and return ``(version, is_prerelease)``."""
    if not isinstance(tag, str) or not tag.startswith("v"):
        raise ValueError(f"Release tag {tag!r} must start with 'v' (expected 'v{expected_version}')")
    tag_version = tag[1:]
    normalized, is_prerelease = validate_semver(tag_version)
    validate_semver(expected_version)
    if normalized != expected_version:
        raise ValueError(
            f"Release tag {tag!r} does not match biomni.version.__version__ ({expected_version!r}). "
            f"Update biomni/version.py to {normalized!r} before tagging."
        )
    return normalized, is_prerelease


def select_previous_release_tag(releases: list[dict[str, object]], current_tag: str) -> str:
    """Return the newest prior published stable ``v*`` release tag, or ``""`` if none exists."""
    for rel in releases:
        if not isinstance(rel, dict):
            continue
        if rel.get("draft") or rel.get("prerelease"):
            continue
        candidate = rel.get("tag_name")
        if not isinstance(candidate, str) or candidate == current_tag or not candidate.startswith("v"):
            continue
        try:
            _, is_pre = validate_semver(candidate[1:])
        except ValueError:
            continue
        if not is_pre:
            return candidate
    return ""


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect or verify Biomni-AD release version metadata.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify-tag", metavar="TAG", help="Verify git tag (e.g. v1.0.0) matches __version__.")
    group.add_argument(
        "--check-prerelease",
        metavar="TAG",
        help="Print 'true' if TAG is a valid SemVer pre-release tag, else 'false'.",
    )
    group.add_argument(
        "--previous-release-tag",
        metavar="CURRENT_TAG",
        help="Read GitHub releases JSON from stdin and print the previous stable v* release tag.",
    )
    args = parser.parse_args(argv)

    try:
        if args.verify_tag is not None:
            version, is_pre = verify_release_tag(args.verify_tag)
            kind = "pre-release" if is_pre else "stable"
            print(f"Verified tag v{version} matches biomni.__version__ == {version} ({kind})")
            return 0
        if args.check_prerelease is not None:
            _, is_pre = verify_release_tag(args.check_prerelease)
            print("true" if is_pre else "false")
            return 0
        if args.previous_release_tag is not None:
            payload = json.load(sys.stdin)
            if not isinstance(payload, list):
                raise ValueError("Expected JSON list of releases on stdin")
            print(select_previous_release_tag(payload, args.previous_release_tag))
            return 0
        validate_semver(__version__)
        print(__version__)
        return 0
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
