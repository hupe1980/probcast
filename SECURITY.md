# Security policy

probcast scores forecasts and observations that may come from other parties. On any input, each of
these is a bug; please report it privately:

- a panic, a hang, or unbounded memory;
- a score that differs from its documented definition for any input, including empty or non-finite values;
- a forecast accepted whose quantiles are not ordered, without an error;
- a score that used history or a forecast version from after the issue time.

## Reporting

Please report vulnerabilities privately through
[GitHub security advisories](https://github.com/hupe1980/probcast/security/advisories/new)
rather than a public issue.

## Supported versions

Until 1.0, only the latest release receives fixes.
